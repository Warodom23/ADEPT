#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Latency of a single request: planner call, parsing, execution and cut-off, one question at a time (GPU).

The measurement of Table 13 in the BRACED paper, for the Study 3 planner and the BRACED planner on
the same host: the same test questions are sent one at a time (batch size one, no concurrency),
model loading is excluded, and every stage of a request is timed:

  plan   chat template, tokenisation, greedy generation and decoding (the one language-model call)
  parse  sub-queries -> seeds and typed hops (adaptive/plan.py)
  exec   h-hop path-count execution (adaptive/executor.py)
  cut    the learned cut-off (Study 3) or the fixed top 25 (BRACED), names of the answers
  graph  parse + exec + cut

The sample is evenly spaced by id within every (dataset, depth) group: half from the biomedical
test sets, half from MetaQA (vanilla and NTM) when the run has MetaQA. Both planners are loaded
once and alternate question by question, so drift of the host affects them alike. As a check that
the timed pipeline is the evaluated one, the output also gives the macro-F1 of the sample and the
share of plans identical to the batched plans of the run.

  python3 adaptive/latency.py --config ~/braced_lab/lab_config.json --run ~/braced_lab/study3_joint2 \\
      --n 200 --out ~/study3_latency.json
  python3 adaptive/latency.py --versions          # software and hardware only (no GPU work)
Run it when nothing else uses the GPU.
"""
import argparse
import collections
import importlib
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "lab"))
from common import metrics as M                                        # noqa: E402
from adaptive import kselect as KS                                      # noqa: E402
from adaptive.datasets import read_jsonl                                # noqa: E402
from adaptive.executor import execute                                   # noqa: E402
from adaptive.plan import build_plan, parse_subqueries                  # noqa: E402
from adaptive.run_adaptive import Env, SEED_RULE                        # noqa: E402

BIO_TEST = ["biohopr", "biohopr_multi", "biohopr3", "biohopr_para", "biohopr3_para"]
MQA_TEST = ["metaqa", "metaqa_ntm"]
KEEP = 1000                      # candidates kept per question, as adaptive/run_adaptive.py
BRACED_K = 25                    # BRACED's fixed cut-off


# ---------------------------------------------------------------- environment
def _first(path, key, sep):
    try:
        with open(path) as f:
            for line in f:
                if line.startswith(key):
                    return line.split(sep, 1)[1].strip().strip('"')
    except Exception:
        return None
    return None


def versions():
    """Software and hardware of this host (torch is imported only here and in the planners)."""
    out = dict(python=platform.python_version(), platform=platform.platform(), host=platform.node())
    for m in ("torch", "transformers", "peft", "bitsandbytes", "accelerate", "numpy"):
        try:
            out[m] = importlib.import_module(m).__version__
        except Exception:
            out[m] = None
    try:
        import torch
        out["torch_cuda"] = torch.version.cuda
        out["cudnn"] = torch.backends.cudnn.version()
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            out["gpu"] = p.name
            out["gpu_gb"] = round(p.total_memory / 2.0 ** 30, 1)
    except Exception:
        pass
    try:
        smi = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version",
                              "--format=csv,noheader"], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             universal_newlines=True, timeout=30)
        out["nvidia_smi"] = [l.strip() for l in smi.stdout.splitlines() if l.strip()]
    except Exception:
        out["nvidia_smi"] = None
    out["cuda_visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES")
    out["cpu"] = _first("/proc/cpuinfo", "model name", ":")
    out["logical_cpus"] = os.cpu_count()
    mem = _first("/proc/meminfo", "MemTotal", ":")
    out["ram_gb"] = round(int(mem.split()[0]) / 2.0 ** 20) if mem else None
    out["os"] = _first("/etc/os-release", "PRETTY_NAME", "=")
    return out


# ---------------------------------------------------------------- sample
def pick(items, n):
    """n items evenly spaced by id within each (dataset, depth) group; the remainder goes to the
    first groups in sorted order."""
    groups = collections.defaultdict(list)
    for it in items:
        groups[(it["dataset"], int(it["depth"]))].append(it)
    keys = sorted(groups)
    if not keys or n <= 0:
        return []
    base, extra = divmod(n, len(keys))
    out = []
    for i, k in enumerate(keys):
        m = base + (1 if i < extra else 0)
        if m <= 0:
            continue
        g = sorted(groups[k], key=lambda it: it["id"])
        step = max(1, len(g) // m)
        out += g[::step][:m]
    return out


def sample(data, n, with_metaqa):
    """(items, per-graph counts): half biomedical, half MetaQA when available."""
    def have(ds):
        return [d for d in ds if os.path.exists(os.path.join(data, d, "test.jsonl"))]
    bio, mqa = have(BIO_TEST), (have(MQA_TEST) if with_metaqa else [])
    n_mqa = n // 2 if mqa else 0
    items = []
    for dsets, m in ((bio, n - n_mqa), (mqa, n_mqa)):
        rows = []
        for d in dsets:
            rows += read_jsonl(os.path.join(data, d, "test.jsonl"))
        items += pick(rows, m)
    return items, dict(primekg=n - n_mqa, metaqa=n_mqa, datasets=bio + mqa)


# ---------------------------------------------------------------- planners
class LLMPlanner(object):
    """One planner on the GPU: backbone in 4-bit, its adapter, its system prompt; greedy decoding
    exactly as adaptive/planner.py generate, but one question per call."""

    def __init__(self, backbone, adapter, system, max_new, no_4bit=False):
        import torch
        from adaptive import planner as PL
        self.torch, self.PL = torch, PL
        ns = argparse.Namespace(backbone=backbone, no_4bit=no_4bit, tiny_test=None)
        self.model, self.tok = PL.load_model(ns, train=False, adapter=adapter)
        self.tok.padding_side = "left"
        self.system = PL.SYSTEMS[system]
        self.max_new = max_new
        self.dev = PL.device_of(self.model)
        self.cuda = torch.cuda.is_available()

    def __call__(self, it):
        torch = self.torch
        prompt = self.tok.apply_chat_template(self.PL.messages(it["question"], self.system), tokenize=False,
                                              add_generation_prompt=True)
        enc = self.tok(prompt, return_tensors="pt", add_special_tokens=False).to(self.dev)
        with torch.no_grad():
            gen = self.model.generate(**enc, do_sample=False, max_new_tokens=self.max_new,
                                      pad_token_id=self.tok.pad_token_id, use_cache=True)
        if self.cuda:
            torch.cuda.synchronize()
        n_prompt = int(enc["input_ids"].shape[1])
        new = gen[0][n_prompt:]
        return self.tok.decode(new, skip_special_tokens=True), n_prompt, int(new.shape[0])


class FilePlanner(object):
    """Stand-in for the tests: the plan texts of a plans .jsonl file, no model."""

    def __init__(self, path):
        self.rows = {}
        for r in read_jsonl(path):
            self.rows[(r.get("dataset"), r["id"])] = r

    def __call__(self, it):
        r = self.rows.get((it["dataset"], it["id"])) or self.rows.get((None, it["id"])) or {}
        text = r.get("text")
        if text is None:
            text = json.dumps([{"sub_query": s} for s in (r.get("sub_queries") or [])])
        return text, 0, len(text.split())


# ---------------------------------------------------------------- one request
def request(planner, spec, it, env, kmodel, max_sq):
    """Run one question through one planner and its executor; returns the timing row."""
    t0 = time.perf_counter()
    text, n_prompt, n_new = planner(it)
    t1 = time.perf_counter()
    sq = parse_subqueries(text or "", max_sq)
    pl = build_plan(sq, env.G, env.lex, env.matcher, relations=spec["relations"])
    t2 = time.perf_counter()
    res = execute(env.G, pl["seeds"], pl["hops"], votes="paths", exclude_seeds=SEED_RULE[env.kind])
    t3 = time.perf_counter()
    if spec["cut"] == "adaptive" and kmodel is not None:
        keep = res["ranked"][:KEEP]
        rec = dict(question=it["question"], gold=[], ranked=[env.G.names[u] for u in keep],
                   score=[float(v) for v in res["score"][:KEEP]], layer_sizes=res["layer_sizes"],
                   hops=[h.as_dict() for h in pl["hops"]], depth_pred=pl["depth"])
        k = int(kmodel.cut(KS.norm_record(rec))[0])
        answers = rec["ranked"][:k]
    else:
        k = BRACED_K
        answers = [env.G.names[u] for u in res["ranked"][:k]]
    t4 = time.perf_counter()
    P, G = M.norm_set(answers), M.norm_set(it.get("gold") or [])
    tp = len(P & G)
    f1 = 0.0 if not tp else 2.0 * tp / (len(P) + len(G))
    ms = lambda a, b: round((b - a) * 1000.0, 3)
    return dict(id=it["id"], dataset=it["dataset"], graph=env.kind, depth=int(it["depth"]),
                depth_pred=int(pl["depth"]), sub_queries=sq, n_prompt=n_prompt, n_new=n_new, k=k,
                n_candidates=int(len(res["ranked"])), f1=round(f1, 4), plan_ms=ms(t0, t1), parse_ms=ms(t1, t2),
                exec_ms=ms(t2, t3), cut_ms=ms(t3, t4), graph_ms=ms(t1, t4), total_ms=ms(t0, t4))


# ---------------------------------------------------------------- summary
def summarize(rows):
    if not rows:
        return dict(n=0)
    col = lambda k: np.array([r[k] for r in rows], dtype=np.float64)
    tot, gr = col("total_ms"), col("graph_ms")
    med = float(np.median(tot))
    out = dict(n=len(rows), median_ms=med, p95_ms=float(np.percentile(tot, 95)), max_ms=float(tot.max()),
               mean_ms=float(tot.mean()), p95_over_median=float(np.percentile(tot, 95) / med) if med else None,
               plan_median_ms=float(np.median(col("plan_ms"))), graph_median_ms=float(np.median(gr)),
               graph_p95_ms=float(np.percentile(gr, 95)), graph_max_ms=float(gr.max()),
               parse_median_ms=float(np.median(col("parse_ms"))), exec_median_ms=float(np.median(col("exec_ms"))),
               cut_median_ms=float(np.median(col("cut_ms"))),
               graph_share_of_median=float(np.median(gr) / med) if med else None,
               new_tokens_mean=float(col("n_new").mean()), prompt_tokens_mean=float(col("n_prompt").mean()),
               calls=1.0, macro_f1=float(col("f1").mean()))
    if "same_plan" in rows[0]:
        same = [r["same_plan"] for r in rows if r.get("same_plan") is not None]
        out["same_plan_as_run"] = (sum(same) / float(len(same))) if same else None
    return out


def summaries(rows):
    out = {}
    for p in sorted({r["planner"] for r in rows}):
        R = [r for r in rows if r["planner"] == p]
        s = dict(all=summarize(R))
        for g in ("primekg", "metaqa"):
            s[g] = summarize([r for r in R if r["graph"] == g])
        s["by_depth_pred"] = {str(d): summarize([r for r in R if r["depth_pred"] == d])
                              for d in sorted({r["depth_pred"] for r in R})}
        out[p] = s
    return out


def print_table(S):
    print("\n%-8s %-8s %4s %9s %9s %9s %9s %8s %8s" % ("planner", "graph", "n", "median", "p95", "max",
                                                       "graph med", "new tok", "F1"))
    for p, s in S.items():
        for g in ("all", "primekg", "metaqa"):
            x = s.get(g) or {}
            if not x.get("n"):
                continue
            print("%-8s %-8s %4d %7.0fms %7.0fms %7.0fms %7.2fms %8.1f %8.3f" % (
                p, g, x["n"], x["median_ms"], x["p95_ms"], x["max_ms"], x["graph_median_ms"], x["new_tokens_mean"],
                x["macro_f1"]))
        for d, x in s["by_depth_pred"].items():
            print("%-8s depth %-2s %4d %7.0fms %7.0fms %7.0fms %7.2fms %8.1f %8.3f" % (
                p, d, x["n"], x["median_ms"], x["p95_ms"], x["max_ms"], x["graph_median_ms"], x["new_tokens_mean"],
                x["macro_f1"]))


# ---------------------------------------------------------------- main
def stored_plans(run, name):
    """Batched plans of the run for the test questions, keyed by (dataset, id)."""
    out = {}
    pdir = os.path.join(run, "plans")
    for d in ("biohopr+biohopr_multi+biohopr3+biohopr_para+biohopr3_para", "metaqa+metaqa_ntm"):
        p = os.path.join(pdir, "%s_test_%s.jsonl" % (name, d))
        if os.path.exists(p):
            for r in read_jsonl(p):
                out[(r.get("dataset"), r["id"])] = [s.strip() for s in (r.get("sub_queries") or [])]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", help="lab_config.json (backbone, BRACED adapter, GPU)")
    ap.add_argument("--run", help="Study 3 output folder (planner/best, cache/, data/, kmodel_cue/)")
    ap.add_argument("--n", type=int, default=200, help="test questions (default 200, as BRACED)")
    ap.add_argument("--warmup", type=int, default=5, help="requests per planner before timing")
    ap.add_argument("--planners", default="s3,braced")
    ap.add_argument("--max-new", type=int, default=160)
    ap.add_argument("--max-sq", type=int, default=3)
    ap.add_argument("--no-4bit", action="store_true")
    ap.add_argument("--out", help="output .json")
    ap.add_argument("--versions", action="store_true", help="print software and hardware, then stop")
    ap.add_argument("--plans-from", help=argparse.SUPPRESS)      # tests: name=plans.jsonl,... instead of models
    a = ap.parse_args(argv)
    if a.versions:
        print(json.dumps(versions(), indent=1))
        return
    if not (a.config and a.run and a.out):
        ap.error("--config, --run and --out are needed (or --versions)")
    import labcfg
    cfg = labcfg.load(a.config)
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", labcfg.gpu_list(cfg)[0])
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if cfg.get("hf_home"):
        os.environ.setdefault("HF_HOME", cfg["hf_home"])
    run = os.path.abspath(os.path.expanduser(a.run))
    data, graph, mgraph = (os.path.join(run, "data"), os.path.join(run, "cache", "typed_graph.npz"),
                           os.path.join(run, "cache", "metaqa_graph.npz"))
    kpath = os.path.join(run, "kmodel_cue", "kmodel.json")
    kmodel = KS.KModel.load(kpath) if os.path.exists(kpath) else None
    if kmodel is None:
        print("!!! no %s: the Study 3 planner is cut at the top %d instead" % (kpath, BRACED_K))
    items, counts = sample(data, a.n, os.path.exists(mgraph))
    envs = {"primekg": Env("primekg", graph)}
    if counts["metaqa"]:
        envs["metaqa"] = Env("metaqa", mgraph)
    specs = {"s3": dict(adapter=os.path.join(run, "planner", "best"), system="study3", relations="cue",
                        cut="adaptive"),
             "braced": dict(adapter=cfg.get("braced_adapter"), system="braced", relations="off", cut="top%d" % BRACED_K)}
    names = [p.strip() for p in a.planners.split(",") if p.strip()]
    if "braced" in names and not specs["braced"]["adapter"]:
        print("!!! no braced_adapter in %s: BRACED is skipped" % a.config)
        names.remove("braced")
    files = dict(x.split("=", 1) for x in a.plans_from.split(",")) if a.plans_from else {}
    planners = {}
    for p in names:
        if p in files:
            planners[p] = FilePlanner(files[p])
        else:
            t = time.time()
            planners[p] = LLMPlanner(cfg["backbone"], specs[p]["adapter"], specs[p]["system"], a.max_new, a.no_4bit)
            print("loaded %s in %.0fs (not timed)" % (p, time.time() - t), flush=True)
    stored = {p: stored_plans(run, p) for p in names}
    kind = lambda it: "metaqa" if it["dataset"].startswith("metaqa") else "primekg"
    for it in items[:a.warmup]:
        for p in names:
            request(planners[p], specs[p], it, envs[kind(it)], kmodel, a.max_sq)
    print("warm-up done (%d requests per planner); timing %d questions" % (min(a.warmup, len(items)), len(items)),
          flush=True)
    rows = []
    t0 = time.time()
    for i, it in enumerate(items):
        order = names[i % len(names):] + names[:i % len(names)]
        for p in order:
            r = request(planners[p], specs[p], it, envs[kind(it)], kmodel, a.max_sq)
            r["planner"] = p
            sp = stored[p].get((it["dataset"], it["id"]))
            r["same_plan"] = None if sp is None else ([s.strip() for s in r["sub_queries"]] == sp)
            rows.append(r)
        if (i + 1) % 25 == 0:
            print("%d/%d questions (%.0fs)" % (i + 1, len(items), time.time() - t0), flush=True)
    S = summaries(rows)
    env = versions()
    try:
        import torch
        if torch.cuda.is_available():
            env["gpu_peak_allocated_gb"] = round(torch.cuda.max_memory_allocated() / 2.0 ** 30, 2)
    except Exception:
        pass
    out = dict(created=time.strftime("%Y-%m-%d %H:%M"), env=env,
               settings=dict(run=run, n=len(items), counts=counts, warmup=a.warmup, max_new=a.max_new, max_sq=a.max_sq,
                             batch=1, concurrency=1, backbone=cfg.get("backbone"), kmodel=kpath if kmodel else None,
                             planners={p: dict(specs[p], source=("file:" + files[p]) if p in files else "model")
                                       for p in names},
                             note="model loading excluded; graph = parse + exec + cut; times in ms"),
               summary=S, rows=rows)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print_table(S)
    print("\nwritten: %s" % a.out)


if __name__ == "__main__":
    main()
