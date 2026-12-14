#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Study 3 evaluation on CPU: plans -> seeds and hops -> h-hop execution -> cut-off -> metrics.

Planners
  plans:FILE           plans.jsonl written by adaptive/planner.py generate (any LLM planner)
  braced:FILE          BRACED eval records (ablation/eval_variant.py), their sub-queries re-parsed
  lookup / template / classifier  adaptive/baselines.py, fitted on the train split of the same datasets
                       (lookup = exact masked template only; template = lookup, else the classifier)
  oracle               the gold path and the gold source (upper bound of planning)

Execution options: --relations cue|off|learned (off = type-only hops, BRACED; learned = the relation of
every hop picked at execution by the scorer of adaptive/relscore.py, --relscorer model.npz, instead of
the hand-written cue words), --votes paths|last,
--max-frontier N. Cut-offs: fixed K values (--k 25), the whole list, and with --kmodel the
adaptive cut of adaptive/kselect.py. Metrics per dataset and depth: macro/micro F1, Hits@1,
depth accuracy, exact-path accuracy, seed accuracy, empty answers.

  python3 adaptive/run_adaptive.py --data s3data --datasets biohopr,biohopr3 --split test \
      --graph cache/typed_graph.npz --planner plans:runs/plans/s3_test.jsonl --out runs/eval/s3_test
"""
import argparse
import collections
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from common import metrics as M                                # noqa: E402
from adaptive.graph import TypedGraph                          # noqa: E402
from adaptive.executor import execute, Hop                     # noqa: E402
from adaptive.plan import LEXICONS, Lexicon, SeedMatcher, build_plan, parse_subqueries   # noqa: E402
from adaptive.datasets import FAMILY_RELS, read_jsonl, load_items       # noqa: E402
from adaptive import baselines as BL                           # noqa: E402
from adaptive import kselect as KS                             # noqa: E402
from adaptive import program as PG                             # noqa: E402
from adaptive import relscore as RS                            # noqa: E402


class Env(object):
    """Graph, lexicon and seed matcher of one knowledge graph."""

    def __init__(self, kind, path, short_fallback=True):
        if not path or not os.path.exists(path):
            raise SystemExit("!!! typed graph for %s not found: %s" % (kind, path))
        self.kind = kind
        self.G = TypedGraph.load(path)
        self.lex = Lexicon(LEXICONS[kind])
        self.matcher = SeedMatcher(self.G, self.lex, short_fallback=short_fallback, skip_type_words=short_fallback,
                                   maximal=short_fallback)
        self.pos = {}
        for i, nm in enumerate(self.G.names):
            self.pos.setdefault(nm.lower().strip(), i)

    def source_pos(self, item):
        if self.kind == "metaqa":
            i = self.G.idx.get(item["source"])
            if i is not None:
                return i
        return self.pos.get(str(item.get("source", "")).lower().strip())


def base_dataset(dataset):
    """biohopr_multi / biohopr_para / metaqa_ntm -> the dataset whose train split they share."""
    for suf in ("_multi", "_para", "_ntm"):
        if dataset.endswith(suf):
            return dataset[:-len(suf)]
    return dataset


def kind_of(dataset):
    return "metaqa" if dataset.startswith("metaqa") else "primekg"


# Each benchmark's answer convention for the topic entity (executor.execute, exclude_seeds):
# BioHopR and the 3-hop set never list the source as an answer; MetaQA's paths never return to it.
SEED_RULE = {"primekg": True, "metaqa": "layers"}


def hop_families(env, hop):
    """Family names whose relations make up a hop's relation set (None for a type-only hop)."""
    if not hop.relations:
        return None
    rs = set(hop.relations)
    fams = sorted(f["name"] for f in env.lex.families if set(f["rels"]) <= rs)
    return fams


def plan_matches(env, hops, sig):
    """Hop types and relation families equal the gold path (families: relation names without the inverse
    prefix, so a learned hop that holds only the relation names present in the graph still matches)."""
    if not sig or len(hops) != len(sig):
        return False
    for h, (fam, t) in zip(hops, sig):
        if h.target_type != t or {RS.family(r) for r in (h.relations or [])} != \
                {RS.family(r) for r in FAMILY_RELS.get(fam, [])}:
            return False
    return True


def plan_key(r):
    """Plans and records are matched by (dataset, id): MetaQA's vanilla and NTM questions share ids."""
    return (r.get("dataset"), r["id"])


def load_plans(path):
    out = {}
    for r in read_jsonl(path):
        out[plan_key(r)] = r
    return out


def load_braced(path):
    with open(path) as f:
        recs = json.load(f)
    return {r["question"]: r for r in recs}


def run(a):
    t0 = time.time()
    datasets = [d.strip() for d in a.datasets.split(",") if d.strip()]
    depths = set(int(x) for x in a.depths.split(",")) if a.depths else None
    items = load_items(a.data, datasets, a.split, depths)
    if a.limit_per_group:
        groups = collections.defaultdict(list)
        for it in items:
            groups[(it["dataset"], it.get("qtype") or it["depth"])].append(it)
        items = []
        for k in sorted(groups, key=lambda k: (k[0], str(k[1]))):
            g = sorted(groups[k], key=lambda it: it["id"])
            step = max(1, len(g) // a.limit_per_group)
            items += g[::step][:a.limit_per_group]
    envs = {}
    for kind in sorted({kind_of(d) for d in datasets}):
        envs[kind] = Env(kind, a.graph if kind == "primekg" else a.metaqa_graph, short_fallback=not a.braced_seeds)
    planner = a.planner
    if a.relations == "learned":
        if not a.relscorer:
            raise SystemExit("!!! --relations learned needs --relscorer model.npz (adaptive/relscore.py fit)")
        if not planner.startswith(("plans:", "braced:")):
            raise SystemExit("!!! --relations learned reads the planner's sub-queries: use plans:FILE or braced:FILE")
        if any(it.get("program") for it in items):
            raise SystemExit("!!! --relations learned covers chain plans; the operation sets are not supported")
        scorer = RS.RelationScorer.load(a.relscorer)
        for env in envs.values():
            env.chooser = RS.make_chooser(env.G, scorer, a.rel_topm)
    plans, braced, tmpl = None, None, {}
    if planner.startswith("plans:"):
        plans = load_plans(planner[6:])
    elif planner.startswith("braced:"):
        braced = load_braced(planner[7:])
    elif planner in ("template", "classifier", "lookup"):
        for kind, env in envs.items():
            base = sorted({base_dataset(d) for d in datasets if kind_of(d) == kind})
            alltr = load_items(a.data, base, "train")
            tr = [it for it in alltr if it.get("sig")]
            if tr:
                tmpl[kind] = BL.fit_template_planner(tr, env.G, env.lex, env.matcher,
                                                     use_lookup=planner != "classifier", fallback=planner != "lookup")
            trp = [it for it in alltr if it.get("program")]
            if trp:
                tmpl[kind + ":ops"] = BL.fit_program_planner(trp, env.G, env.lex, env.matcher,
                                                             use_lookup=planner != "classifier",
                                                             fallback=planner != "lookup")
    elif planner != "oracle":
        raise SystemExit("!!! unknown planner %r" % planner)
    kmodel = KS.KModel.load(a.kmodel) if a.kmodel else None
    fixed = [int(x) for x in a.k.split(",") if x.strip()] if a.k else []
    records, missing = [], 0
    for it in items:
        env = envs[kind_of(it["dataset"])]
        G = env.G
        sp = env.source_pos(it)
        sub_queries, text = [], None
        if it.get("program"):
            r = program_record(a, it, env, planner, plans, tmpl, sp)
            if r is None:
                missing += 1
            else:
                records.append(r)
            continue
        if planner == "oracle":
            hops = [Hop(t, FAMILY_RELS.get(f)) for f, t in (it.get("sig") or [])]
            if a.relations == "off":
                hops = [Hop(h.target_type) for h in hops]
            pl = dict(seeds=[sp] if sp is not None else [], hops=hops, depth=len(hops), notes=["oracle"])
        elif planner in ("template", "classifier", "lookup"):
            pl = BL.template_plan(tmpl[env.kind], it, G, env.lex, env.matcher)
            if a.relations == "off":
                pl["hops"] = [Hop(h.target_type) for h in pl["hops"]]
        else:
            if plans is not None:
                r = plans.get(plan_key(it)) or plans.get((None, it["id"]))
                if r is None:
                    missing += 1
                    continue
                text = r.get("text")
                sub_queries = r.get("sub_queries") or parse_subqueries(text or "", a.max_sq)
            else:
                r = braced.get(it["question"])
                if r is None:
                    missing += 1
                    continue
                sub_queries = r.get("sub_queries") or []
            pl = build_plan(sub_queries, G, env.lex, env.matcher, relations=a.relations)
            for h in pl["hops"]:
                h.ctx["question"] = it["question"]
        res = execute(G, pl["seeds"], pl["hops"], votes=a.votes, max_frontier=a.max_frontier,
                      exclude_seeds=False if a.keep_seeds else SEED_RULE[env.kind],
                      chooser=getattr(env, "chooser", None))
        for h, ch in zip(pl["hops"], res["chosen"]):
            if h.choose:                    # learned relations: record what the scorer picked
                h.relations = list(ch) if ch else None
        keep = res["ranked"][:a.keep]
        sig = it.get("sig")
        records.append(dict(
            id=it["id"], dataset=it["dataset"], split=it["split"], depth=it["depth"], depth_pred=pl["depth"],
            question=it["question"], gold=it["gold"], sig=sig, sub_queries=sub_queries,
            hops=[dict(h.as_dict(), families=hop_families(env, h)) for h in pl["hops"]],
            plan_exact=plan_matches(env, pl["hops"], sig) if sig else None,
            seeds=[G.names[s] for s in pl["seeds"]], seed_ok=(sp in pl["seeds"]) if sp is not None else None,
            layer_sizes=res["layer_sizes"], n_candidates=int(len(res["ranked"])),
            ranked=[G.names[u] for u in keep], score=[float(v) for v in res["score"][:a.keep]],
            notes=pl.get("notes", [])))
    if missing:
        print("!!! %d items had no plan in %s" % (missing, planner))
    os.makedirs(a.out, exist_ok=True)
    rp = os.path.join(a.out, "records_%s.json" % a.split)
    with open(rp + ".tmp", "w") as f:
        json.dump(records, f)
    os.replace(rp + ".tmp", rp)
    metrics = evaluate(records, fixed, kmodel)
    metrics.update(planner=planner, relations=a.relations, votes=a.votes, max_frontier=a.max_frontier,
                   relscorer=os.path.abspath(a.relscorer) if a.relations == "learned" else None,
                   seed_rule={k: (False if a.keep_seeds else SEED_RULE[k]) for k in envs}, plan_key="dataset+id",
                   split=a.split, datasets=datasets, n=len(records), seconds=round(time.time() - t0, 1),
                   kmodel=os.path.abspath(a.kmodel) if a.kmodel else None)
    with open(os.path.join(a.out, "metrics_%s.json" % a.split), "w") as f:
        json.dump(metrics, f, indent=1)
    print_metrics(metrics)
    print("written: %s  (%.0fs)" % (a.out, time.time() - t0))
    return metrics


def program_record(a, it, env, planner, plans, tmpl, sp):
    """Record of one question of a generated operation set (bio_ops, metaqa_ops and their paraphrases):
    any plan is parsed with adaptive/program.py, chains included, and scored against the gold program."""
    G = env.G
    gold = PG.steps_from_gold(it["program"], G, env.pos, FAMILY_RELS)
    sub_queries = []
    if planner == "oracle":
        steps = [dict(s) for s in gold]
        if a.relations == "off":
            for s in steps:
                if s["op"] == "hop":
                    s["hop"] = Hop(s["hop"].target_type)
                    s["fams"] = []
                if s.get("count_rels") is not None:
                    s["count_rels"], s["count_fams"] = None, []
        parsed = dict(chain=False, steps=steps, notes=["oracle"])
    elif planner in ("template", "classifier", "lookup"):
        pp = tmpl.get(env.kind + ":ops")
        if pp is None:
            return None
        parsed = BL.program_plan(pp, it, G, env.lex, env.matcher, FAMILY_RELS, relations=a.relations)
    else:
        r = plans.get(plan_key(it)) or plans.get((None, it["id"])) if plans is not None else None
        if r is None:
            return None
        sub_queries = r.get("sub_queries") or parse_subqueries(r.get("text") or "", a.max_sq)
        parsed = PG.parse_program(sub_queries, G, env.lex, env.matcher, relations=a.relations)
    res = PG.run_program(G, parsed, exclude_seeds=False if a.keep_seeds else SEED_RULE[env.kind], votes=a.votes,
                         max_frontier=a.max_frontier)
    if parsed.get("chain"):
        pl = parsed["plan"]
        seeds, depth_pred = pl["seeds"], pl["depth"]
        desc = ["chain %s" % " > ".join("%s %s" % (h.target_type, "/".join(hop_families(env, h) or ["type-only"]))
                                        for h in pl["hops"])]
    else:
        st = parsed["steps"]
        seeds = next((s.get("seeds") or [] for s in st if s["op"] == "hop" and s.get("src") is None), [])
        depth_pred = sum(1 for s in st if s["op"] == "hop")
        desc = PG.describe(st, G)
    ranked = [G.names[u] for u in res["ranked"][:a.keep]] if res["kind"] == "set" else list(res["ranked"])
    return dict(
        id=it["id"], dataset=it["dataset"], split=it["split"], depth=it["depth"], depth_pred=depth_pred,
        qtype=it.get("qtype"), answer_kind=res["kind"], question=it["question"], gold=it["gold"], sig=None,
        program=it["program"], program_pred=desc, sub_queries=sub_queries,
        hops=[dict(h.as_dict(), families=hop_families(env, h)) for h in res["hops"]],
        plan_exact=PG.program_matches(parsed, gold), seeds=[G.names[s] for s in seeds],
        seed_ok=(sp in seeds) if sp is not None else None, layer_sizes=res["layer_sizes"],
        n_candidates=int(len(res["ranked"])), ranked=ranked, score=[float(v) for v in list(res["score"])[:a.keep]],
        notes=list(res.get("notes") or []))


def cut_methods(fixed, kmodel):
    out = [("K%d" % k, (lambda k: (lambda rec: k))(k)) for k in fixed]
    out.append(("all", lambda rec: len(rec["ranked"])))
    if kmodel is not None:
        out.append(("adaptive", lambda rec: kmodel.cut(rec)[0]))
    return out


def evaluate(records, fixed, kmodel):
    methods = cut_methods(fixed, kmodel)
    groups = collections.defaultdict(list)
    for r in records:
        if r.get("qtype"):
            groups[(r["dataset"], r["qtype"])].append(r)       # operation sets: by question type
        else:
            groups[(r["dataset"], r["depth"])].append(r)
        groups[(r["dataset"], 0)].append(r)
        groups[("all", 0)].append(r)
    out = dict(groups={})
    for (ds, d), recs in sorted(groups.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        key = "%s/%s" % (ds, d if isinstance(d, str) else ("d%d" % d if d else "all"))
        norm = [KS.norm_record(r) for r in recs]
        hits = [KS.hits_of(n) for n in norm]
        g = dict(n=len(recs))
        g["depth_acc"] = float(np.mean([r["depth_pred"] == r["depth"] for r in recs]))
        ex = [r["plan_exact"] for r in recs if r["plan_exact"] is not None]
        g["plan_exact"] = float(np.mean(ex)) if ex else None
        so = [r["seed_ok"] for r in recs if r["seed_ok"] is not None]
        g["seed_ok"] = float(np.mean(so)) if so else None
        g["empty"] = float(np.mean([r["n_candidates"] == 0 for r in recs]))
        g["hits1"] = float(np.mean([h[0][0] if len(h[0]) else 0.0 for h in hits]))
        g["median_candidates"] = float(np.median([r["n_candidates"] for r in recs]))
        for name, fn in methods:
            rows, ks = [], []
            for n, (h, ng) in zip(norm, hits):
                k = fn(n)
                ks.append(k)
                rows.append(KS.f1_at(h, ng, k))
            s = M.summarize(rows)
            g[name] = dict(macro_f1=s["macro_f1"], micro_f1=s["micro_f1"], macro_p=s["macro_p"], macro_r=s["macro_r"],
                           mean_k=float(np.mean(ks)) if ks else 0.0)
        out["groups"][key] = g
    out["cuts"] = [m for m, _ in methods]
    return out


def print_metrics(m):
    cuts = m["cuts"]
    print("\n%-18s %6s %6s %6s %6s %6s %6s  %s" % ("group", "n", "depth", "path", "seed", "hits1", "empty",
                                                    "  ".join("%-15s" % ("F1@" + c + " ma/mi") for c in cuts)))
    for key, g in m["groups"].items():
        f = lambda x: "  -  " if x is None else "%.3f" % x
        print("%-18s %6d %6s %6s %6s %6s %6s  %s" % (
            key, g["n"], f(g["depth_acc"]), f(g["plan_exact"]), f(g["seed_ok"]), f(g["hits1"]), f(g["empty"]),
            "  ".join("%.3f / %.3f   " % (g[c]["macro_f1"], g[c]["micro_f1"]) for c in cuts)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True, help="folder written by adaptive/datasets.py")
    ap.add_argument("--datasets", default="biohopr,biohopr3")
    ap.add_argument("--split", default="test")
    ap.add_argument("--depths", help="e.g. 1,2 (default: all)")
    ap.add_argument("--limit-per-group", type=int, help="evenly spaced items per (dataset, depth), e.g. MetaQA")
    ap.add_argument("--graph", help="typed PrimeKG graph (.npz)")
    ap.add_argument("--metaqa-graph", help="typed MetaQA graph (.npz)")
    ap.add_argument("--planner", default="oracle")
    ap.add_argument("--relations", choices=["cue", "off", "learned"], default="cue")
    ap.add_argument("--relscorer", help="model.npz of adaptive/relscore.py, for --relations learned")
    ap.add_argument("--rel-topm", type=int, default=1, help="learned relations: families kept per hop (default 1)")
    ap.add_argument("--votes", choices=["paths", "last"], default="paths")
    ap.add_argument("--max-frontier", type=int)
    ap.add_argument("--max-sq", type=int, default=3, help="sub-queries read from a plan (BRACED: 3)")
    ap.add_argument("--braced-seeds", action="store_true",
                    help="BRACED's seed matcher exactly (no short-name fallback, type-word names and names nested in "
                         "longer names kept)")
    ap.add_argument("--keep-seeds", action="store_true",
                    help="keep the seed entities (default: each benchmark's rule, SEED_RULE)")
    ap.add_argument("--k", default="25", help="fixed cut-offs to report, e.g. 10,25,100")
    ap.add_argument("--kmodel", help="kmodel.json from adaptive/kselect.py fit")
    ap.add_argument("--keep", type=int, default=1000, help="candidates stored per question")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return run(a)


if __name__ == "__main__":
    main()
