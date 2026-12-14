#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Study 3 on the lab server, step by step. Every step skips itself when its output exists.

  prepare  typed PrimeKG graph (checked against BRACED), BioHopR depth 1+2 (and its "Name all"
           phrasing), the generated 3-hop set, MetaQA when --metaqa-root is given, SFT targets   [CPU]
           MetaQA is a test set only (transfer), unless --joint adds its training questions to
           the planner's SFT data; a joint planner needs its own --out folder.
  train    LoRA SFT of the variable-depth planner                                               [GPU]
  plans    plans of every planner: Study 3 (test, dev, train), BRACED and the prompted backbone
           (test); paraphrased test questions first                                             [GPU]
  eval     executor runs for every planner and baseline, the adaptive-K model, paired
           comparisons and STUDY3_RESULTS.md                                                    [CPU]
  relscore E6: the learned relation scorer (adaptive/relscore.py) fitted on the Study 3 planner's
           train plans, runs with learned relations on train/dev (its own K model) and test, paired
           comparisons with the hand-written cues and with type-only hops; after eval       [CPU]
  fbdata   E7 data: WebQSP and CWQ subgraphs (RoG release, Freebase) downloaded into --fb-src,
           converted into <out>/data/webqsp|cwq with RoG's shortest-path gold, and profiled     [CPU]
  fbpilot  E7 pilot, CPU stage (adaptive/fbqa.py), per --fb-datasets: shortest semantic paths (a CVT
           node folded into one hop), the learned relation scorer on train gold hops, a Naive Bayes
           depth classifier, runs on dev and test (oracle paths; scorer with gold, fixed 1/2 and
           classifier depth) and FB_PILOT_<name>.md; after fbdata, same --out                     [CPU]
  fbplan   E7 pilot, GPU stage: Freebase planner targets (one sub-query per semantic hop), a planner
           trained from E4b's adapter (--fb-base) on them plus a replay sample of E4b's SFT data, its
           plans on dev and test, a relation scorer on sub-queries, runs scorer@plan and
           scorer@plan-sq, then (v3.14) the two scorers combined and conjunction with the other
           topic entities ("+and"); after fbpilot, same --out                             [GPU + CPU]
  grpo     E8: GRPO with an outcome-only reward (adaptive/grpo.py), from the final planner's SFT adapter, in
           the E4b folder after eval and relscore: a CPU check of the reward on the gold targets, training,
           test plans, runs with relation cues (and learned relations), paired comparisons with the SFT
           planner and the template baselines                                             [GPU + CPU]

  python3 adaptive/study3.py --config ~/braced_lab/lab_config.json prepare --metaqa-root ~/data/MetaQA
  python3 adaptive/study3.py --config ~/braced_lab/lab_config.json all --plan     # list the commands
  python3 adaptive/study3.py --config ~/braced_lab/lab_config.json all
Outputs go to <lab folder>/study3 (or --out); logs to <out>/logs.
"""
import argparse
import glob
import json
import os
import shlex
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "lab"))
import labcfg                      # noqa: E402

PY = sys.executable
MIX_BIO = "biohopr:2:3000,biohopr:1:all,biohopr3:3:all,biohopr3:2:800,biohopr3:1:400"
MIX_MQA = "metaqa:1:2500,metaqa:2:2500,metaqa:3:2500"
MIX_PARA = "biohopr_para:1:all,biohopr_para:2:all,biohopr3_para:1:all,biohopr3_para:2:all,biohopr3_para:3:all"
OPS_TYPES = ["conjunction", "bridge", "difference", "union", "superlative", "comparative", "count", "verify"]
MIX_OPS = ",".join("%s:%s:1000" % (ds, q) for ds in ("bio_ops", "metaqa_ops") for q in OPS_TYPES)
MIX_OPS_PARA = ",".join("%s:%s:all" % (ds, q) for ds in ("bio_ops_para", "metaqa_ops_para") for q in OPS_TYPES)


class Step(object):
    def __init__(self, name, cmd, outputs, gpu=False, fresh=None):
        self.name, self.cmd, self.outputs, self.gpu, self.fresh = name, cmd, outputs, gpu, fresh

    def done(self):
        ok = bool(self.outputs) and all(os.path.exists(p) for p in self.outputs)
        return ok and (self.fresh is None or self.fresh())


def paths(a, cfg):
    o = os.path.abspath(os.path.expanduser(a.out)) if a.out else os.path.join(os.path.dirname(cfg["config_path"]),
                                                                               "study3")
    P = dict(out=o, graph=os.path.join(o, "cache", "typed_graph.npz"), mgraph=os.path.join(o, "cache",
                                                                                           "metaqa_graph.npz"),
             data=os.path.join(o, "data"), sft=os.path.join(o, "data", "sft"), planner=os.path.join(o, "planner"),
             plans=os.path.join(o, "plans"), runs=os.path.join(o, "runs"), logs=os.path.join(o, "logs"),
             report=os.path.join(o, "STUDY3_RESULTS.md"))
    P["metaqa"] = os.path.exists(os.path.join(P["data"], "metaqa", "test.jsonl")) or bool(a.metaqa_root)
    return P


def ad(script):
    return [PY, os.path.join(ROOT, "adaptive", script)]


def prepare_steps(a, cfg, P):
    S = [Step("graph", ad("make_graph.py") + ["--config", cfg["config_path"], "--out", P["graph"]], [P["graph"]]),
         Step("data biohopr", ad("datasets.py") + ["biohopr", "--splits", cfg["splits"], "--graph", P["graph"],
                                                   "--out", P["data"]],
              [os.path.join(P["data"], "biohopr", "test.jsonl")]),
         Step("data biohopr (Name all ... phrasing)", ad("datasets.py") + [
             "biohopr", "--splits", cfg["splits"], "--graph", P["graph"], "--out", P["data"], "--phrasing", "multi"],
              [os.path.join(P["data"], "biohopr_multi", "test.jsonl")]),
         Step("data biohopr3", ad("datasets.py") + ["biohopr3", "--graph", P["graph"], "--out", P["data"]],
              [os.path.join(P["data"], "biohopr3", "test.jsonl")])]
    mix = MIX_BIO
    tgt = ad("targets.py") + ["--data", P["data"], "--graph", P["graph"], "--out", P["sft"]]
    if a.para_train:
        # backbone paraphrases of training and dev questions, added to the planner's SFT data
        for split, limit in (("train", 1000), ("dev", None)):
            cmd = ad("paraphrase.py") + ["--data", P["data"], "--datasets", "biohopr,biohopr3", "--split", split,
                                         "--backbone", cfg["backbone"], "--out", P["data"]]
            if limit:
                cmd += ["--limit-per-group", str(limit)]
            S.append(Step("paraphrased %s questions (for the SFT data)" % split, cmd,
                          [os.path.join(P["data"], "biohopr3_para", split + ".jsonl")], gpu=True))
        mix += "," + MIX_PARA
    if a.metaqa_root:
        root = os.path.abspath(os.path.expanduser(a.metaqa_root))
        S.append(Step("data metaqa", ad("datasets.py") + ["metaqa", "--root", root, "--out", P["data"],
                                                          "--graph-out", P["mgraph"]],
                      [os.path.join(P["data"], "metaqa", "test.jsonl"), P["mgraph"]]))
        S.append(Step("data metaqa ntm", ad("datasets.py") + ["metaqa", "--root", root, "--out", P["data"],
                                                              "--kind", "ntm"],
                      [os.path.join(P["data"], "metaqa_ntm", "test.jsonl")]))
    if P["metaqa"] and a.joint:
        mix += "," + MIX_MQA
        tgt += ["--metaqa-graph", P["mgraph"]]
    if a.ops:
        S.append(Step("data bio ops", ad("opsgen.py") + ["--kind", "primekg", "--graph", P["graph"], "--out", P["data"]],
                      [os.path.join(P["data"], "bio_ops", "test.jsonl")]))
        S.append(Step("data metaqa ops", ad("opsgen.py") + ["--kind", "metaqa", "--graph", P["mgraph"], "--out",
                                                            P["data"]],
                      [os.path.join(P["data"], "metaqa_ops", "test.jsonl")]))
        mix += "," + MIX_OPS
        tgt += ["--ops-prompt"]
        if a.para_train:
            for split, limit in (("train", 300), ("dev", 40)):
                S.append(Step("paraphrased ops %s questions (for the SFT data)" % split, ad("paraphrase.py") + [
                    "--data", P["data"], "--datasets", ",".join(OPS_SETS), "--split", split, "--backbone",
                    cfg["backbone"], "--out", P["data"], "--limit-per-group", str(limit)],
                    [os.path.join(P["data"], "metaqa_ops_para", split + ".jsonl")], gpu=True))
            mix += "," + MIX_OPS_PARA
    info = os.path.join(P["sft"], "sft_info.json")

    def same_mix():                      # rebuilt when MetaQA was added after a first prepare
        try:
            with open(info) as f:
                return json.load(f).get("mix") == mix
        except Exception:
            return False
    S.append(Step("SFT targets", tgt + ["--mix", mix], [os.path.join(P["sft"], "sft_train.jsonl"), info],
                  fresh=same_mix))
    return S


def train_steps(a, cfg, P):
    cmd = ad("planner.py") + ["train", "--sft", P["sft"], "--backbone", cfg["backbone"], "--graph", P["graph"],
                              "--out", P["planner"]]
    if P["metaqa"] and a.joint:
        cmd += ["--metaqa-graph", P["mgraph"]]
    if a.max_steps:
        cmd += ["--max-steps", str(a.max_steps)]
    if a.patience is not None:
        cmd += ["--patience", str(a.patience)]
    if a.dev_n is not None:
        cmd += ["--dev-n", str(a.dev_n)]
    if a.seed is not None:
        cmd += ["--seed", str(a.seed)]
    if a.eval_every is not None:
        cmd += ["--eval-every", str(a.eval_every)]
    if a.ops:
        cmd += ["--system", "study3ops"]
    return [Step("planner SFT", cmd, [os.path.join(P["planner"], "best", "adapter_config.json")], gpu=True)]


def gen_sets(P, joint=False, ops=False):
    """(split, datasets, limit per (dataset, depth)) to generate plans for. MetaQA train/dev lists feed
    the K model, so they are used only when the planner was trained on MetaQA too (--joint). The
    generated operation sets (--ops) are planned on test, and on train/dev for the K model."""
    test = ["biohopr", "biohopr_multi", "biohopr3", "biohopr_para", "biohopr3_para"]
    dev, train = ["biohopr", "biohopr3"], ["biohopr", "biohopr3"]
    sets = dict(test=[(test, None)], dev=[(dev, None)], train=[(train, None)])
    if P["metaqa"]:
        sets["test"].append((["metaqa", "metaqa_ntm"], 1000))
        if joint:
            sets["dev"].append((["metaqa"], 300))
            sets["train"].append((["metaqa"], 2000))
    if ops:
        sets["test"].append((OPS_SETS + [d + "_para" for d in OPS_SETS], None))
        sets["dev"].append((OPS_SETS, None))
        sets["train"].append((OPS_SETS, 150))
    return sets


OPS_SETS = ["bio_ops", "metaqa_ops"]


def is_ops(dsets):
    return any("_ops" in d for d in dsets)


def planner_configs(cfg, P, ops=False):
    out = [("s3", os.path.join(P["planner"], "best"), "study3ops" if ops else "study3", 0, ("test", "dev", "train")),
           ("zeroshot", "none", "study3", 3, ("test",))]
    if cfg.get("braced_adapter"):
        out.append(("braced", cfg["braced_adapter"], "braced", 0, ("test",)))
    return out


def plan_file(P, name, split, dsets):
    return os.path.join(P["plans"], "%s_%s_%s.jsonl" % (name, split, "+".join(dsets)))


def plans_steps(a, cfg, P):
    S = [Step("paraphrased test questions", ad("paraphrase.py") + [
        "--data", P["data"], "--datasets", "biohopr,biohopr3", "--split", "test", "--backbone", cfg["backbone"],
        "--out", P["data"]], [os.path.join(P["data"], "biohopr3_para", "test.jsonl")], gpu=True)]
    if a.ops:
        S.append(Step("paraphrased ops test questions", ad("paraphrase.py") + [
            "--data", P["data"], "--datasets", ",".join(OPS_SETS), "--split", "test", "--backbone", cfg["backbone"],
            "--out", P["data"]], [os.path.join(P["data"], "metaqa_ops_para", "test.jsonl")], gpu=True))
    for name, adapter, system, shots, splits in planner_configs(cfg, P, a.ops):
        for split in splits:
            for dsets, limit in gen_sets(P, a.joint, a.ops)[split]:
                sysname = "study3ops" if (is_ops(dsets) and name == "zeroshot") else system
                cmd = ad("planner.py") + ["generate", "--adapter", adapter, "--system", sysname, "--backbone",
                                          cfg["backbone"], "--data", P["data"], "--datasets", ",".join(dsets),
                                          "--split", split, "--sft", P["sft"],
                                          "--out", plan_file(P, name, split, dsets)]
                if shots:
                    cmd += ["--fewshot", str(shots)]
                    if any(d.startswith("metaqa") for d in dsets) or is_ops(dsets):   # worked examples are checked
                        cmd += ["--graph", P["graph"], "--metaqa-graph", P["mgraph"]]
                if is_ops(dsets):
                    cmd += ["--max-sq", "6"]
                if limit:
                    cmd += ["--limit-per-group", str(limit)]
                S.append(Step("plans %s %s %s" % (name, split, "+".join(dsets)), cmd,
                              [plan_file(P, name, split, dsets) + ".info.json"], gpu=True))
    return S


def run_cmd(P, name, split, dsets, planner, limit=None, relations="cue", kmodel=None, extra=()):
    out = os.path.join(P["runs"], name, "+".join(dsets))
    cmd = ad("run_adaptive.py") + ["--data", P["data"], "--datasets", ",".join(dsets), "--split", split, "--graph",
                                   P["graph"], "--planner", planner, "--relations", relations, "--k", "10,25,100",
                                   "--out", out]
    if any(d.startswith("metaqa") for d in dsets) or is_ops(dsets):
        cmd += ["--metaqa-graph", P["mgraph"]]
    if is_ops(dsets):
        cmd += ["--max-sq", "6"]
    if limit:
        cmd += ["--limit-per-group", str(limit)]
    if kmodel:
        cmd += ["--kmodel", kmodel]
    return cmd + list(extra), os.path.join(out, "metrics_%s.json" % split)


def eval_steps(a, cfg, P):
    S = []
    sets = gen_sets(P, a.joint, a.ops)
    kdir = {}
    # 1) the Study 3 planner on train/dev (records for the K model), relations on and off
    for rel in ("cue", "off"):
        for split in ("train", "dev"):
            for dsets, limit in sets[split]:
                cmd, m = run_cmd(P, "s3_%s_%s" % (rel, split), split, dsets,
                                 "plans:" + plan_file(P, "s3", split, dsets), limit, rel)
                S.append(Step("run s3 %s %s %s" % (rel, split, "+".join(dsets)), cmd, [m]))
        tr = sorted(os.path.join(P["runs"], "s3_%s_train" % rel, "+".join(d), "records_train.json")
                    for d, _ in sets["train"])
        dv = sorted(os.path.join(P["runs"], "s3_%s_dev" % rel, "+".join(d), "records_dev.json") for d, _ in sets["dev"])
        kd = os.path.join(P["out"], "kmodel_%s" % rel)
        kdir[rel] = os.path.join(kd, "kmodel.json")
        S.append(Step("K model (%s)" % rel, [PY, os.path.join(ROOT, "adaptive", "study3.py"), "--config",
                                             cfg["config_path"], "--out", P["out"], "_fitk", "--train"] + tr +
                      ["--dev"] + dv + ["--kout", kd], [kdir[rel]]))
    # 1b) adaptive K for BRACED itself, from the ablation queue's BRACED train/dev records
    bt = os.path.join(cfg["eval_root"], "braced_main", "records_train.json")
    bd = os.path.join(cfg["eval_root"], "braced_main", "records_dev.json")
    if os.path.exists(bt) and os.path.exists(bd):
        kd = os.path.join(P["out"], "kmodel_braced")
        kdir["braced"] = os.path.join(kd, "kmodel.json")
        S.append(Step("K model (BRACED's own records)", ad("kselect.py") + ["fit", "--train", bt, "--dev", bd,
                                                                         "--out", kd], [kdir["braced"]]))
    # 2) test runs: every planner, relations on (and off for BRACED and Study 3), oracle and baselines
    for dsets, limit in sets["test"]:
        tag = "+".join(dsets)
        for name, _, _, _, _ in planner_configs(cfg, P, a.ops):
            for rel in (("cue", "off") if name in ("s3", "braced") else ("cue",)):
                km = kdir[rel] if name == "s3" else (kdir.get("braced") if (name, rel) == ("braced", "off") else None)
                cmd, m = run_cmd(P, "%s_%s_test" % (name, rel), "test", dsets,
                                 "plans:" + plan_file(P, name, "test", dsets), limit, rel, km)
                S.append(Step("run %s %s test %s" % (name, rel, tag), cmd, [m]))
        for base in ("oracle", "lookup", "template", "classifier"):
            cmd, m = run_cmd(P, "%s_cue_test" % base, "test", dsets, base, limit, "cue")
            S.append(Step("run %s test %s" % (base, tag), cmd, [m]))
        cmd, m = run_cmd(P, "oracle_off_test", "test", dsets, "oracle", limit, "off", kdir["off"])
        S.append(Step("run oracle (type-only hops) test %s" % tag, cmd, [m]))
    # 2b) BRACED exactly as reported: its plans from the ablation records, its seed matcher, type-only hops
    rt0 = os.path.join(cfg["eval_root"], "braced_main", "records_test.json")
    if os.path.exists(rt0):
        cmd, m = run_cmd(P, "braced_records_off_test", "test", ["biohopr"], "braced:" + rt0, None, "off",
                         kdir.get("braced"), extra=["--braced-seeds", "--keep-seeds", "--depths", "2"])
        S.append(Step("run BRACED as reported (ablation records) test biohopr d2", cmd, [m]))
    # 3) paired comparisons on each test set (the biomedical sets keep their earlier file names)
    rec = lambda run, d: os.path.join(P["runs"], run, d, "records_test.json")
    pairs = [("s3_vs_braced", "s3_cue_test", "adaptive:" + kdir["cue"], "braced_off_test", "K25"),
             ("s3_vs_template", "s3_cue_test", "adaptive:" + kdir["cue"], "template_cue_test", "all"),
             ("s3_vs_lookup", "s3_cue_test", "adaptive:" + kdir["cue"], "lookup_cue_test", "all"),
             ("s3_vs_classifier", "s3_cue_test", "adaptive:" + kdir["cue"], "classifier_cue_test", "all"),
             ("s3_adaptive_vs_all", "s3_cue_test", "adaptive:" + kdir["cue"], "s3_cue_test", "all"),
             ("s3_adaptive_vs_K25", "s3_cue_test", "adaptive:" + kdir["cue"], "s3_cue_test", "K25"),
             ("typeonly_adaptive_vs_K25", "s3_off_test", "adaptive:" + kdir["off"], "s3_off_test", "K25"),
             ("relations_on_vs_off", "s3_cue_test", "all", "s3_off_test", "all"),
             ("s3_vs_zeroshot", "s3_cue_test", "all", "zeroshot_cue_test", "all")]
    have = {n for n, _, _, _, _ in planner_configs(cfg, P, a.ops)}
    for j, (dsets, _) in enumerate(sets["test"]):
        tag = "+".join(dsets)
        prefix = "" if j == 0 else ("ops_" if is_ops(dsets) else "metaqa_" if dsets[0].startswith("metaqa") else
                                    tag + "_")
        for an, a_run, a_cut, b_run, b_cut in pairs:
            if b_run.split("_")[0] in ("braced", "zeroshot") and b_run.split("_")[0] not in have:
                continue
            out = os.path.join(P["out"], "compare", prefix + an + ".json")
            S.append(Step("compare %s%s" % (prefix, an), ad("compare.py") + [
                "--a", rec(a_run, tag), "--cut-a", a_cut, "--b", rec(b_run, tag), "--cut-b", b_cut, "--out", out],
                [out]))
    rt = os.path.join(cfg["eval_root"], "braced_main", "records_test.json")
    if os.path.exists(rt) and cfg.get("braced_adapter"):
        out = os.path.join(P["out"], "compare", "braced_plans_vs_ablation_records.json")
        S.append(Step("check BRACED plans against the ablation records", [
            PY, os.path.join(ROOT, "adaptive", "study3.py"), "--config", cfg["config_path"], "--out", P["out"],
            "_agree", "--train", plan_file(P, "braced", "test", sets["test"][0][0]), "--dev", rt, "--kout", out],
            [out]))
    S.append(Step("report (always rebuilt)", [PY, os.path.join(ROOT, "adaptive", "study3.py"), "--config",
                                              cfg["config_path"], "--out", P["out"], "_report"], []))
    return S


def relscore_steps(a, cfg, P):
    """E6: learned relations instead of the hand-written cue words, on the linear sets (not the operation
    sets). Uses the plans and runs of eval (s3 plans on train/dev/test, kmodel_cue, s3_cue/off test runs)."""
    sets = {k: [(d, lim) for d, lim in v if not is_ops(d)] for k, v in gen_sets(P, a.joint, a.ops).items()}
    rdir = os.path.join(P["out"], "relscore")
    model = os.path.join(rdir, "model.npz")
    trd = sorted({x for d, _ in sets["train"] for x in d})
    dvd = sorted({x for d, _ in sets["dev"] for x in d})
    cmd = ad("relscore.py") + ["fit", "--data", P["data"], "--train-datasets", ",".join(trd), "--dev-datasets",
                               ",".join(dvd), "--graph", P["graph"], "--out", rdir, "--train-plans"] + \
        [plan_file(P, "s3", "train", d) for d, _ in sets["train"]] + ["--dev-plans"] + \
        [plan_file(P, "s3", "dev", d) for d, _ in sets["dev"]]
    if P["metaqa"]:
        cmd += ["--metaqa-graph", P["mgraph"]]
    S = [Step("relation scorer fit (learned relations)", cmd, [model])]
    extra = ["--relscorer", model]
    for split in ("train", "dev"):
        for dsets, limit in sets[split]:
            cmd, m = run_cmd(P, "s3_learned_%s" % split, split, dsets, "plans:" + plan_file(P, "s3", split, dsets),
                             limit, "learned", extra=extra)
            S.append(Step("run s3 learned %s %s" % (split, "+".join(dsets)), cmd, [m]))
    tr = sorted(os.path.join(P["runs"], "s3_learned_train", "+".join(d), "records_train.json") for d, _ in sets["train"])
    dv = sorted(os.path.join(P["runs"], "s3_learned_dev", "+".join(d), "records_dev.json") for d, _ in sets["dev"])
    kd = os.path.join(P["out"], "kmodel_learned")
    km = os.path.join(kd, "kmodel.json")
    S.append(Step("K model (learned)", [PY, os.path.join(ROOT, "adaptive", "study3.py"), "--config", cfg["config_path"],
                                        "--out", P["out"], "_fitk", "--train"] + tr + ["--dev"] + dv + ["--kout", kd],
                  [km]))
    for dsets, limit in sets["test"]:
        cmd, m = run_cmd(P, "s3_learned_test", "test", dsets, "plans:" + plan_file(P, "s3", "test", dsets), limit,
                         "learned", km, extra=extra)
        S.append(Step("run s3 learned test %s" % "+".join(dsets), cmd, [m]))
    rec = lambda run, d: os.path.join(P["runs"], run, d, "records_test.json")
    kcue = os.path.join(P["out"], "kmodel_cue", "kmodel.json")
    pairs = [("learned_vs_cue", "s3_learned_test", "adaptive:" + km, "s3_cue_test", "adaptive:" + kcue),
             ("learned_vs_cue_all", "s3_learned_test", "all", "s3_cue_test", "all"),
             ("learned_vs_off_all", "s3_learned_test", "all", "s3_off_test", "all")]
    for j, (dsets, _) in enumerate(sets["test"]):
        tag = "+".join(dsets)
        prefix = "" if j == 0 else ("metaqa_" if dsets[0].startswith("metaqa") else tag + "_")
        for an, a_run, a_cut, b_run, b_cut in pairs:
            out = os.path.join(P["out"], "compare", prefix + an + ".json")
            S.append(Step("compare %s%s" % (prefix, an), ad("compare.py") + [
                "--a", rec(a_run, tag), "--cut-a", a_cut, "--b", rec(b_run, tag), "--cut-b", b_cut, "--out", out],
                [out]))
    S.append(Step("report (always rebuilt)", [PY, os.path.join(ROOT, "adaptive", "study3.py"), "--config",
                                              cfg["config_path"], "--out", P["out"], "_report"], []))
    return S


def fbdata_steps(a, cfg, P):
    """E7 data: WebQSP and CWQ from the RoG release (per-question Freebase subgraphs)."""
    src = os.path.abspath(os.path.expanduser(a.fb_src))
    S = [Step("download WebQSP and CWQ subgraphs (RoG release)", ad("fbdata.py") + ["download", "--out", src],
              [os.path.join(src, "RoG-webqsp", "DOWNLOAD_OK"), os.path.join(src, "RoG-cwq", "DOWNLOAD_OK")])]
    for name, repo in (("webqsp", "RoG-webqsp"), ("cwq", "RoG-cwq")):
        S.append(Step("data %s" % name, ad("fbdata.py") + ["convert", "--name", name, "--src", os.path.join(src, repo),
                                                            "--out", P["data"]],
                      [os.path.join(P["data"], name, "test.jsonl"), os.path.join(P["data"], name, "build_info.json")]))
        S.append(Step("profile %s" % name, ad("fbdata.py") + ["stats", "--data", P["data"], "--name", name],
                      [os.path.join(P["data"], name, "stats.json")]))
    return S


def fbpilot_steps(a, cfg, P):
    """E7 pilot, CPU stage: semantic gold, relation scorer, depth classifier, runs and report per dataset."""
    S = []
    for name in [d.strip() for d in a.fb_datasets.split(",") if d.strip()]:
        dd, rd = os.path.join(P["data"], name), os.path.join(P["runs"], "fb_" + name)
        if not os.path.exists(os.path.join(dd, "test.jsonl")):
            raise SystemExit("!!! %s has no converted data: run 'study3.py ... fbdata' with the same --out first" % dd)
        fb = ad("fbqa.py")
        common = ["--data", P["data"], "--name", name]
        model = os.path.join(rd, "relscore", "model.npz")
        S.append(Step("fb gold %s" % name, fb + ["gold"] + common,
                      [os.path.join(dd, "semgold_test.jsonl"), os.path.join(dd, "semgold_info.json")]))
        S.append(Step("fb relation scorer %s" % name, fb + ["fit"] + common + ["--out", os.path.join(rd, "relscore")],
                      [model, os.path.join(rd, "relscore", "fit_info.json")]))
        S.append(Step("fb depth classifier %s" % name, fb + ["depth"] + common + ["--out", os.path.join(rd, "depth")],
                      [os.path.join(rd, "depth", "depth_test.json")]))
        for split in ("dev", "test"):
            S.append(Step("fb runs %s %s" % (name, split), fb + ["run"] + common + [
                "--split", split, "--runs-dir", rd, "--scorer", model,
                "--depth-file", os.path.join(rd, "depth", "depth_%s.json" % split)],
                [os.path.join(rd, "metrics_%s.json" % split)]))
        S.append(Step("fb report %s (always rebuilt)" % name, fb + ["report"] + common + ["--runs-dir", rd], []))
    return S


def fbplan_steps(a, cfg, P):
    """E7 pilot, GPU stage: Freebase planner targets, a planner trained from E4b's adapter on them plus a
    replay sample of E4b's SFT data, its plans on dev and test, the sub-query relation scorer and the runs."""
    base = os.path.abspath(os.path.expanduser(a.fb_base))
    names = [d.strip() for d in a.fb_datasets.split(",") if d.strip()]
    for need in (os.path.join(base, "planner", "best", "adapter_config.json"), os.path.join(base, "data", "sft",
                                                                                            "sft_train.jsonl")):
        if not os.path.exists(need):
            raise SystemExit("!!! %s is missing: --fb-base must be the E4b folder (study3_joint2)" % need)
    fb, sftdir, pdir = ad("fbqa.py"), os.path.join(P["data"], "sft_fb"), os.path.join(P["out"], "planner_fb")
    S = []
    for name in names:
        if not os.path.exists(os.path.join(P["data"], name, "semgold_dev.jsonl")):
            raise SystemExit("!!! run 'study3.py ... fbpilot' with the same --out first (no semantic gold for %s)" % name)
        S.append(Step("fb planner targets %s" % name, fb + ["targets", "--data", P["data"], "--name", name],
                      [os.path.join(P["data"], name, "sft_fb_dev.jsonl")]))
    S.append(Step("fb planner data (Freebase + E4b replay)", fb + ["mix", "--data", P["data"], "--datasets"] + names +
                  ["--base-sft", os.path.join(base, "data", "sft"), "--out", sftdir],
                  [os.path.join(sftdir, "sft_train.jsonl"), os.path.join(sftdir, "sft_dev.jsonl")]))
    cmd = ad("planner.py") + ["train", "--sft", sftdir, "--backbone", cfg["backbone"],
                              "--graph", os.path.join(base, "cache", "typed_graph.npz"),
                              "--metaqa-graph", os.path.join(base, "cache", "metaqa_graph.npz"),
                              "--init-adapter", os.path.join(base, "planner", "best"), "--out", pdir]
    for flag, v in (("--max-steps", a.max_steps), ("--patience", a.patience), ("--dev-n", a.dev_n),
                    ("--seed", a.seed), ("--eval-every", a.eval_every)):
        if v is not None:
            cmd += [flag, str(v)]
    S.append(Step("fb planner SFT (from E4b)", cmd, [os.path.join(pdir, "best", "adapter_config.json")], gpu=True))
    for name in names:
        for split in ("dev", "test"):
            out = os.path.join(P["plans"], "fb_%s_%s.jsonl" % (name, split))
            S.append(Step("fb plans %s %s" % (name, split), ad("planner.py") + [
                "generate", "--adapter", os.path.join(pdir, "best"), "--backbone", cfg["backbone"], "--data", P["data"],
                "--datasets", name, "--split", split, "--sft", sftdir, "--out", out], [out + ".info.json"], gpu=True))
    for name in names:
        rd = os.path.join(P["runs"], "fb_" + name)
        common = ["--data", P["data"], "--name", name]
        S.append(Step("fb relation scorer (sub-queries) %s" % name, fb + ["fit"] + common + [
            "--text", "subquery", "--out", os.path.join(rd, "relscore_sq")], [os.path.join(rd, "relscore_sq", "model.npz")]))
        for split in ("dev", "test"):
            S.append(Step("fb runs %s %s with plans" % (name, split), fb + ["run"] + common + [
                "--split", split, "--runs-dir", rd, "--scorer", os.path.join(rd, "relscore", "model.npz"),
                "--scorer-sq", os.path.join(rd, "relscore_sq", "model.npz"),
                "--plans", os.path.join(P["plans"], "fb_%s_%s.jsonl" % (name, split)),
                "--runs", "scorer@plan", "scorer@plan-sq"],
                [os.path.join(rd, "records_scorer_plan-sq_%s.jsonl.gz" % split)]))
        for split in ("dev", "test"):        # kit v3.14: the two scorers combined, conjunction with other entities
            S.append(Step("fb runs %s %s combined and conjunction" % (name, split), fb + ["run"] + common + [
                "--split", split, "--runs-dir", rd, "--scorer", os.path.join(rd, "relscore", "model.npz"),
                "--scorer-sq", os.path.join(rd, "relscore_sq", "model.npz"),
                "--depth-file", os.path.join(rd, "depth", "depth_%s.json" % split),
                "--plans", os.path.join(P["plans"], "fb_%s_%s.jsonl" % (name, split)),
                "--runs", "scorer@plan-mix", "scorer@gold+and", "scorer@nb+and", "scorer@plan+and", "scorer@plan-sq+and",
                "scorer@plan-mix+and"], [os.path.join(rd, "records_scorer_plan-mix+and_%s.jsonl.gz" % split)]))
        S.append(Step("fb report %s (always rebuilt)" % name, fb + ["report"] + common + ["--runs-dir", rd], []))
    return S


def grpo_steps(a, cfg, P):
    """E8: GRPO with an outcome-only reward, from the final planner's SFT adapter (<out>/planner/best) on the
    questions of its SFT data; then test plans, runs with relation cues and the E4b cut-off model (and learned
    relations when relscore ran), and paired comparisons with the SFT planner and the template baselines."""
    base = os.path.join(P["planner"], "best")
    for need in (os.path.join(base, "adapter_config.json"), os.path.join(P["sft"], "sft_train.jsonl"),
                 os.path.join(P["out"], "kmodel_cue", "kmodel.json")):
        if not os.path.exists(need):
            raise SystemExit("!!! %s is missing: run grpo in the E4b folder (study3_joint2) after eval" % need)
    gdir = os.path.join(P["out"], "planner_grpo")
    common = ["--data", P["data"], "--sft", P["sft"], "--graph", P["graph"]]
    if P["metaqa"]:
        common += ["--metaqa-graph", P["mgraph"]]
    S = [Step("grpo reward check (gold targets)", ad("grpo.py") + ["check"] + common +
              ["--out", os.path.join(gdir, "check.json")], [os.path.join(gdir, "check.json")])]
    cmd = ad("grpo.py") + ["train"] + common + ["--init-adapter", base, "--backbone", cfg["backbone"], "--out", gdir]
    for flag, v in (("--max-updates", a.grpo_updates), ("--max-rollouts", a.grpo_rollouts), ("--seed", a.seed)):
        if v is not None:
            cmd += [flag, str(v)]
    S.append(Step("grpo planner (outcome-only reward, from E4b)", cmd, [os.path.join(gdir, "run_summary.json")],
                  gpu=True))
    sets = {k: [(d, lim) for d, lim in v if not is_ops(d)] for k, v in gen_sets(P, a.joint, a.ops).items()}
    for dsets, limit in sets["test"]:
        out = plan_file(P, "grpo", "test", dsets)
        cmd = ad("planner.py") + ["generate", "--adapter", os.path.join(gdir, "best"), "--system", "study3",
                                  "--backbone", cfg["backbone"], "--data", P["data"], "--datasets", ",".join(dsets),
                                  "--split", "test", "--sft", P["sft"], "--out", out]
        if limit:
            cmd += ["--limit-per-group", str(limit)]
        S.append(Step("plans grpo test %s" % "+".join(dsets), cmd, [out + ".info.json"], gpu=True))
    kcue = os.path.join(P["out"], "kmodel_cue", "kmodel.json")
    rmodel = os.path.join(P["out"], "relscore", "model.npz")
    klearn = os.path.join(P["out"], "kmodel_learned", "kmodel.json")
    learned = os.path.exists(rmodel) and os.path.exists(klearn)
    for dsets, limit in sets["test"]:
        tag = "+".join(dsets)
        cmd, m = run_cmd(P, "grpo_cue_test", "test", dsets, "plans:" + plan_file(P, "grpo", "test", dsets), limit,
                         "cue", kcue)
        S.append(Step("run grpo cue test %s" % tag, cmd, [m]))
        if learned:
            cmd, m = run_cmd(P, "grpo_learned_test", "test", dsets, "plans:" + plan_file(P, "grpo", "test", dsets),
                             limit, "learned", klearn, extra=["--relscorer", rmodel])
            S.append(Step("run grpo learned test %s" % tag, cmd, [m]))
    rec = lambda run, d: os.path.join(P["runs"], run, d, "records_test.json")
    pairs = [("grpo_vs_s3_all", "grpo_cue_test", "all", "s3_cue_test", "all"),
             ("grpo_vs_s3", "grpo_cue_test", "adaptive:" + kcue, "s3_cue_test", "adaptive:" + kcue),
             ("grpo_vs_template", "grpo_cue_test", "adaptive:" + kcue, "template_cue_test", "all"),
             ("grpo_vs_classifier", "grpo_cue_test", "adaptive:" + kcue, "classifier_cue_test", "all")]
    if learned:
        pairs.append(("grpo_learned_vs_s3_learned_all", "grpo_learned_test", "all", "s3_learned_test", "all"))
    for j, (dsets, _) in enumerate(sets["test"]):
        tag = "+".join(dsets)
        prefix = "" if j == 0 else ("metaqa_" if dsets[0].startswith("metaqa") else tag + "_")
        for an, a_run, a_cut, b_run, b_cut in pairs:
            out = os.path.join(P["out"], "compare", prefix + an + ".json")
            S.append(Step("compare %s%s" % (prefix, an), ad("compare.py") + [
                "--a", rec(a_run, tag), "--cut-a", a_cut, "--b", rec(b_run, tag), "--cut-b", b_cut, "--out", out],
                [out]))
    S.append(Step("report (always rebuilt)", [PY, os.path.join(ROOT, "adaptive", "study3.py"), "--config",
                                              cfg["config_path"], "--out", P["out"], "_report"], []))
    return S


def agree(a):
    """Share of BioHopR depth-2 test questions whose regenerated BRACED plan equals the ablation record's."""
    from adaptive.datasets import read_jsonl
    plans = {r["question"]: r for r in read_jsonl(a.train[0]) if r.get("dataset") == "biohopr" and r["depth"] == 2}
    with open(a.dev[0]) as f:
        recs = json.load(f)
    same = n = 0
    diff = []
    for r in recs:
        p = plans.get(r["question"])
        if p is None:
            continue
        n += 1
        if [x.strip() for x in p["sub_queries"]] == [x.strip() for x in r["sub_queries"]]:
            same += 1
        elif len(diff) < 20:
            diff.append(dict(question=r["question"], ablation=r["sub_queries"], regenerated=p["sub_queries"]))
    res = dict(n=n, identical=same, share=same / max(n, 1), examples=diff)
    os.makedirs(os.path.dirname(a.kout), exist_ok=True)
    with open(a.kout, "w") as f:
        json.dump(res, f, indent=1)
    print("BRACED plans regenerated in batches: %d of %d identical to the ablation records (%.1f%%)" % (
        same, n, 100.0 * same / max(n, 1)))


def fitk(a):
    """Merge train/dev records of several runs, then fit the K model."""
    o = a.kout
    os.makedirs(o, exist_ok=True)
    merged = {}
    for split, files in (("train", a.train), ("dev", a.dev)):
        recs = []
        for p in files:
            with open(p) as f:
                recs += json.load(f)
        merged[split] = os.path.join(o, "records_%s_merged.json" % split)
        with open(merged[split], "w") as f:
            json.dump(recs, f)
    subprocess.check_call([PY, os.path.join(ROOT, "adaptive", "kselect.py"), "fit", "--train", merged["train"],
                           "--dev", merged["dev"], "--out", o])


def report(a, cfg, P):
    rows = []
    for m in sorted(glob.glob(os.path.join(P["runs"], "*", "*", "metrics_test.json"))):
        with open(m) as f:
            d = json.load(f)
        run = m.split(os.sep)[-3]
        for g, v in d["groups"].items():
            rows.append((g, run, v, d["cuts"]))
    L = ["# Study 3 results (test)", "", "Generated %s from %s" % (time.strftime("%Y-%m-%d %H:%M"), P["runs"]), "",
         "macro-F1 per cut-off; depth = depth accuracy of the plan; path = exact path accuracy; "
         "seed = gold source among the seeds.", ""]
    for g in sorted({r[0] for r in rows}):
        L += ["## %s" % g, "", "| run | n | depth | path | seed | hits@1 | K10 | K25 | K100 | all | adaptive |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for gg, run, v, cuts in sorted([r for r in rows if r[0] == g], key=lambda r: r[1]):
            f = lambda x: "–" if x is None else "%.3f" % x
            c = lambda k: f(v[k]["macro_f1"]) if k in v else "–"
            L.append("| %s | %d | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                run, v["n"], f(v["depth_acc"]), f(v["plan_exact"]), f(v["seed_ok"]), f(v["hits1"]), c("K10"),
                c("K25"), c("K100"), c("all"), c("adaptive")))
        L.append("")
    comp = sorted(glob.glob(os.path.join(P["out"], "compare", "*.json")))
    if comp:
        L += ["## Paired comparisons (macro-F1, paired bootstrap)", "",
              "| comparison | group | n | A | B | A - B | 95% CI | p |", "|---|---|---|---|---|---|---|---|"]
        for c in comp:
            with open(c) as f:
                d = json.load(f)
            for g, v in d.get("groups", {}).items():
                if True:
                    L.append("| %s | %s | %d | %.4f | %.4f | %+.4f | [%+.4f, %+.4f] | %.4f |" % (
                        os.path.basename(c)[:-5], g, v["n"], v["a"]["macro_f1"], v["b"]["macro_f1"],
                        v["diff"]["d_macro"], v["diff"]["d_macro_ci"][0], v["diff"]["d_macro_ci"][1],
                        v["diff"]["p_macro"]))
    gs = os.path.join(P["out"], "planner_grpo", "run_summary.json")
    if os.path.exists(gs):
        with open(gs) as f:
            d = json.load(f)
        b0, bb = d["start_dev"], d["best_dev"]
        L += ["", "## GRPO training (E8, outcome-only reward)", "",
              "Stopped: %s. %d updates from %d sampled questions; %d groups skipped (%.1f%%, all rewards equal); "
              "%d dev checks, %.0f min." % (d["stop"], d["updates"], d["rollouts"], d["skipped"], 100 * d["skip_rate"],
                                           d["checks"], d["seconds"] / 60.0), "",
              "| dev | macro-F1 | plan accuracy | depth accuracy |", "|---|---|---|---|",
              "| update 0 (SFT adapter) | %.4f | %s | %s |" % (b0["macro_f1"], b0.get("plan_ok"), b0.get("depth_ok")),
              "| best (update %d) | %.4f | %s | %s |" % (d["best_update"], bb["macro_f1"], bb.get("plan_ok"),
                                                        bb.get("depth_ok")), "",
              "| dataset | sampled questions | skipped | skip rate |", "|---|---|---|---|"]
        for ds, v in d["skip_by_dataset"].items():
            L.append("| %s | %d | %d | %.1f%% |" % (ds, v["rollouts"], v["skipped"], 100 * v["skip_rate"]))
    ag = os.path.join(P["out"], "compare", "braced_plans_vs_ablation_records.json")
    if os.path.exists(ag):
        with open(ag) as f:
            d = json.load(f)
        L += ["", "BRACED's planner, regenerated in batches for this study, wrote the same plan as in the "
                  "ablation records for %d of %d BioHopR depth-2 test questions (%.1f%%)." % (
                      d["identical"], d["n"], 100 * d["share"])]
    with open(P["report"], "w") as f:
        f.write("\n".join(L) + "\n")
    print("written: %s" % P["report"])


def check_folder(a, P):
    """Stop before a run would mix planners: the SFT data of a folder decide whether MetaQA is trained on."""
    try:
        with open(os.path.join(P["sft"], "sft_info.json")) as f:
            mix = json.load(f).get("mix", "")
    except Exception:
        return
    joint_data = "metaqa:" in mix
    trained = os.path.exists(os.path.join(P["planner"], "best", "adapter_config.json"))
    if a.joint and not joint_data and trained:
        raise SystemExit("!!! The planner in %s was trained without MetaQA. A joint planner needs its own folder: "
                         "use a new --out." % P["out"])
    if joint_data and not a.joint:
        raise SystemExit("!!! The planner data in %s include MetaQA (a joint run): add --joint." % P["out"])
    if ("_ops:" in mix) != bool(getattr(a, "ops", False)) and (trained or "_ops:" in mix):
        raise SystemExit("!!! The planner data in %s were built %s the operation sets: %s --ops." % (
            P["out"], "with" if "_ops:" in mix else "without", "add" if "_ops:" in mix else "remove"))
    if a.para_train != ("_para:" in mix):
        raise SystemExit("!!! The planner data in %s were built %s paraphrases: %s --para-train." % (
            P["out"], "with" if "_para:" in mix else "without", "add" if "_para:" in mix else "remove"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True, help="lab_config.json")
    ap.add_argument("--out", help="output folder (default: <lab folder>/study3)")
    ap.add_argument("step", choices=["prepare", "train", "plans", "eval", "all", "relscore", "fbdata", "fbpilot",
                                     "fbplan", "grpo", "_fitk", "_report", "_agree"])
    ap.add_argument("--grpo-updates", type=int, help="grpo: cap on optimizer updates (default 1500, as BRACED)")
    ap.add_argument("--grpo-rollouts", type=int, help="grpo: cap on sampled questions (default 8000, as BRACED)")
    ap.add_argument("--fb-src", default="~/data/rog", help="fbdata: where the RoG parquet files are downloaded")
    ap.add_argument("--fb-datasets", default="webqsp,cwq", help="fbpilot: datasets, in order")
    ap.add_argument("--fb-base", default="~/braced_lab/study3_joint2",
                    help="fbplan: the E4b folder (its planner adapter, SFT data and typed graphs)")
    ap.add_argument("--metaqa-root", help="MetaQA folder (kb.txt, 1-hop/ ...), for prepare")
    ap.add_argument("--plan", action="store_true", help="print the commands and stop")
    ap.add_argument("--force", action="store_true", help="redo steps whose outputs exist")
    ap.add_argument("--max-steps", type=int, help="planner SFT steps (default: one epoch)")
    ap.add_argument("--patience", type=int,
                    help="planner SFT: dev checks without improvement before stopping, 0 = always train the "
                         "whole epoch (default 3)")
    ap.add_argument("--dev-n", type=int, help="planner SFT: dev targets scored per check, 0 = all (default 240)")
    ap.add_argument("--seed", type=int, help="planner SFT seed: LoRA initialisation, data order and dropout (default 0); "
                                             "use one --out folder per seed")
    ap.add_argument("--para-train", action="store_true",
                    help="add backbone paraphrases of train/dev questions to the planner's SFT data (use its own --out)")
    ap.add_argument("--joint", action="store_true",
                    help="add MetaQA training questions to the planner's SFT data (use its own --out); without it "
                         "MetaQA is a test set only")
    ap.add_argument("--ops", action="store_true",
                    help="E5: generated question sets with operations (conjunction, difference, superlative, count, "
                         "yes/no ...) on both graphs, in the planner's SFT data and on test; needs --joint")
    ap.add_argument("--eval-every", type=int, help="planner SFT: optimizer steps between dev checks (default 100)")
    ap.add_argument("--only", help="run only steps whose name contains this text")
    ap.add_argument("--train", nargs="*", default=[])
    ap.add_argument("--dev", nargs="*", default=[])
    ap.add_argument("--kout")
    a = ap.parse_args(argv)
    if a.ops and not a.joint:
        raise SystemExit("!!! --ops needs --joint (the operation sets cover both graphs)")
    cfg = labcfg.load(a.config)
    P = paths(a, cfg)
    if not a.step.startswith("_"):
        check_folder(a, P)
    if a.step == "_fitk":
        return fitk(a)
    if a.step == "_report":
        return report(a, cfg, P)
    if a.step == "_agree":
        return agree(a)
    steps = []
    if a.step in ("prepare", "all"):
        steps += prepare_steps(a, cfg, P)
    if a.step in ("train", "all"):
        steps += train_steps(a, cfg, P)
    if a.step in ("plans", "all"):
        steps += plans_steps(a, cfg, P)
    if a.step in ("eval", "all"):
        steps += eval_steps(a, cfg, P)
    if a.step == "relscore":
        steps += relscore_steps(a, cfg, P)
    if a.step == "fbdata":
        steps += fbdata_steps(a, cfg, P)
    if a.step == "fbpilot":
        steps += fbpilot_steps(a, cfg, P)
    if a.step == "fbplan":
        steps += fbplan_steps(a, cfg, P)
    if a.step == "grpo":
        steps += grpo_steps(a, cfg, P)
    if a.only:
        steps = [s for s in steps if a.only in s.name]
    os.makedirs(P["logs"], exist_ok=True)
    env = labcfg.child_env(cfg)
    for i, s in enumerate(steps, 1):
        state = "done" if (s.done() and not a.force) else "to do"
        line = "[%d/%d] %-52s %s%s" % (i, len(steps), s.name, state, "  (GPU %s)" % env["CUDA_VISIBLE_DEVICES"]
                                       if s.gpu else "")
        print(line, flush=True)
        if a.plan:
            print("      " + " ".join(shlex.quote(x) for x in s.cmd), flush=True)
            continue
        if state == "done":
            continue
        lp = os.path.join(P["logs"], "%02d_%s.log" % (i, "".join(c if c.isalnum() else "_" for c in s.name)[:60]))
        t0 = time.time()
        with open(lp, "w") as lf:
            lf.write("$ %s\n\n" % " ".join(shlex.quote(x) for x in s.cmd))
            lf.flush()
            rc = subprocess.call(s.cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=ROOT)
        if rc != 0:
            print("!!! step failed (exit %d) after %.0fs; log: %s" % (rc, time.time() - t0, lp), flush=True)
            with open(lp) as f:
                print("".join(f.readlines()[-25:]), flush=True)
            raise SystemExit(rc)
        print("      ok (%.0fs), log: %s" % (time.time() - t0, lp), flush=True)


if __name__ == "__main__":
    main()
