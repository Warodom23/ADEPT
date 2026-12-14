#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E7 pilot on Freebase (WebQSP, CWQ): semantic hops, a learned relation scorer, an executor with a given
depth, and the evaluation protocol fixed in DESIGN.md Section 11. Input: the per-question subgraphs of the
RoG release as converted by fbdata.py (data/<name>/<split>.jsonl and graphs_<split>.jsonl.gz).

A semantic hop is one relation between two named nodes, or two relations through a CVT node, written
"r1|r2": CVT nodes are Freebase's unnamed mediators (m.0... / g.1...), so a hop through one is one fact
(the E7 data profile: 98-99% of WebQSP's 2-hop shortest paths pass through a CVT). Relations keep their
direction (inv_<relation> when an edge is walked backwards). Topic entities are removed from every layer.

  gold    shortest semantic paths from the topic entities to the answers (up to 3 hops)
          -> data/<name>/semgold_<split>.jsonl, semgold_info.json
  fit     relation scorer (relscore.RelationScorer) on the hops of the train gold paths. The text of a hop
          is the question with its topic entities masked plus its wh-word; the context is the previous
          relation ("SEED" for a first hop) and whether the hop is the last one. Epoch chosen on dev hops.
          -> model.npz, fit_info.json
  depth   Naive Bayes depth classifier over the masked question (train) -> depth_<split>.json
  run     one pass over a split's subgraphs, several runs at once. Depth: the gold paths' (scorer@gold),
          fixed (scorer@1, scorer@2), the classifier's (scorer@nb) or a planner's (scorer@plan). Relations:
          the scorer's top relation at each hop, or every gold path (oracle).
          -> records_<run>_<split>.jsonl.gz, metrics_<split>.json
  report  every run against the ceilings, by semantic depth, paired bootstrap -> FB_PILOT_<name>.md
  targets planner SFT targets, one sub-query per semantic hop verbalised from the gold relation
          ("Find the place of birth of X.", "Find the country whose capital is X.") -> sft_fb_<split>.jsonl
  mix     planner SFT files: the Freebase targets of several datasets plus a replay sample of an
          earlier planner's SFT data (E4b), for a planner trained from that planner's adapter
  With --text subquery, fit trains a second scorer whose hop text is the hop's own sub-query (the
  question is a separate feature group); scorer@plan-sq runs it on a planner's sub-queries.
  scorer@plan-mix ranks each hop's relations by the product of the two scorers' probabilities. A run
  ending in "+and" then intersects the answers with every other topic entity (E5's intersection at the
  answer): among the relations that connect that entity to an answer, the question scorer's top one keeps
  the answers it reaches; an entity with no such relation is skipped (CWQ's conjunctions).

Metrics: Hits@1 is strict top-1 (answers ranked by path count, ties by name); set P/R/F1 and macro-F1 compare
the whole answer set with the gold by exact lower-cased names (common/metrics.py, as in BRACED); RoG-style Hit,
for comparison only, counts a question when any gold answer is a substring of the whole prediction list after
SQuAD-style normalisation (RoG's evaluate_results.py).

  python3 adaptive/fbqa.py gold   --data S3/data --name webqsp
  python3 adaptive/fbqa.py fit    --data S3/data --name webqsp --out S3/runs/fb_webqsp/relscore
  python3 adaptive/fbqa.py depth  --data S3/data --name webqsp --out S3/runs/fb_webqsp/depth
  python3 adaptive/fbqa.py run    --data S3/data --name webqsp --split test --runs-dir S3/runs/fb_webqsp \\
      --scorer S3/runs/fb_webqsp/relscore/model.npz --depth-file S3/runs/fb_webqsp/depth/depth_test.json
  python3 adaptive/fbqa.py report --data S3/data --name webqsp --runs-dir S3/runs/fb_webqsp
"""
import argparse
import collections
import gzip
import json
import math
import os
import random
import re
import string
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from adaptive import fbdata as FB                                  # noqa: E402
from adaptive.relscore import RelationScorer, tokens               # noqa: E402
from adaptive.datasets import read_jsonl, write_jsonl              # noqa: E402
from adaptive.baselines import NBPlanner, mask_question            # noqa: E402
from common import metrics as M                                    # noqa: E402

INV = FB.INV
MAXD = 3
MAX_PATHS = 30
FRONTIER_CAP = 400            # heaviest frontier nodes whose relations are candidates of a hop
TRAIN_CANDS = 200             # candidates kept per training hop: every gold relation plus sampled others
KEEP_RANKED = 20              # answer names kept per record (metrics use the whole set)
WH = ("what", "who", "where", "when", "which", "how")
SPLITS = ("train", "dev", "test")
RUNS = ("oracle", "scorer@gold", "scorer@1", "scorer@2", "scorer@nb", "scorer@plan", "scorer@plan-sq")
# kit v3.14: the two scorers combined, and conjunction with the other topic entities ("+and")
MORE_RUNS = ("scorer@plan-mix", "scorer@gold+and", "scorer@nb+and", "scorer@plan+and", "scorer@plan-sq+and",
             "scorer@plan-mix+and")
PAIRS = (("scorer@nb", "scorer@1"), ("scorer@gold", "scorer@1"), ("scorer@2", "scorer@1"),
         ("scorer@plan", "scorer@1"), ("scorer@plan", "scorer@nb"), ("scorer@plan-sq", "scorer@plan"),
         ("scorer@plan-sq", "scorer@nb"), ("scorer@plan-mix", "scorer@plan"), ("scorer@plan-mix", "scorer@plan-sq"),
         ("scorer@nb+and", "scorer@nb"), ("scorer@plan-sq+and", "scorer@plan-sq"),
         ("scorer@plan-mix+and", "scorer@plan-mix"), ("scorer@plan-mix+and", "scorer@nb"))
VERBS = ("List the", "Retrieve the", "Find the", "Identify the")
FB_SETS = ("webqsp", "cwq")
COMPARATORS = {   # published numbers (DESIGN.md Section 11); RoG's Hit is its own substring measure
    "webqsp": [("SubgraphRAG (macro-F1, Llama-3.1-8B, 1 call)", "macro-F1", 70.57),
               ("RoG (Hits@1 as reported, RoG-style)", "RoG-style Hit", 85.7),
               ("RoG recomputed by READS (Hits@1)", "Hits@1", 79.5), ("GNN-RAG (Hit)", "RoG-style Hit", 85.7)],
    "cwq": [("SubgraphRAG (macro-F1, Llama-3.1-8B, 1 call)", "macro-F1", 47.16),
            ("RoG (Hits@1 as reported, RoG-style)", "RoG-style Hit", 62.6),
            ("RoG recomputed by READS (Hits@1)", "Hits@1", 56.7), ("GNN-RAG (Hit)", "RoG-style Hit", 66.7)],
}


def is_cvt(name):
    return bool(FB.CVT.match(name))


# ---------------------------------------------------------------- one question's subgraph
class SemGraph(object):
    """Directed adjacency of one question's triples (every edge also stored as inv_<relation>) and its
    semantic hops: sem(u) = {relation or "r1|r2" through a CVT: nodes reached}."""

    def __init__(self, triples):
        self.idx, self.names = {}, []
        self.adj = collections.defaultdict(list)
        for tr in triples:
            if len(tr) != 3:
                continue
            h, r, t = str(tr[0]), str(tr[1]).strip(), str(tr[2])
            a, b = self._node(h), self._node(t)
            self.adj[a].append((r, b))
            self.adj[b].append((INV + r, a))
        self.cvt = [is_cvt(n) for n in self.names]
        self.lower = {}
        for i, nm in enumerate(self.names):
            self.lower.setdefault(FB.norm(nm), i)
        self._sem = {}

    def _node(self, name):
        i = self.idx.get(name)
        if i is None:
            i = self.idx[name] = len(self.names)
            self.names.append(name)
        return i

    def find(self, name):
        i = self.idx.get(str(name))
        return i if i is not None else self.lower.get(FB.norm(name))

    def sem(self, u):
        d = self._sem.get(u)
        if d is not None:
            return d
        out = collections.defaultdict(set)
        for r, v in self.adj.get(u, ()):
            if v == u:
                continue
            if not self.cvt[v]:
                out[r].add(v)
                continue
            for r2, w in self.adj.get(v, ()):
                if w == u or w == v or self.cvt[w]:
                    continue
                out[r + "|" + r2].add(w)
        d = {k: sorted(s) for k, s in out.items()}
        self._sem[u] = d
        return d

    def frontier_rels(self, F, cap=FRONTIER_CAP):
        nodes = sorted(F, key=lambda u: (-F[u], self.names[u]))[:cap]
        rels = set()
        for u in nodes:
            rels.update(self.sem(u).keys())
        return sorted(rels)

    def step(self, F, rel, banned=()):
        out = collections.defaultdict(float)
        for u, w in F.items():
            for v in self.sem(u).get(rel, ()):
                if v not in banned:
                    out[v] += w
        return dict(out)

    def execute(self, seeds, seq):
        F, banned = {s: 1.0 for s in seeds}, set(seeds)
        for r in seq:
            F = self.step(F, r, banned)
            if not F:
                break
        return F

    def shortest(self, sources, targets, maxd=MAXD, max_paths=MAX_PATHS):
        """(depth, [semantic relation sequences], reached targets) of the shortest semantic paths from any
        source to any target; (0, [], []) when none is within maxd hops."""
        targets = set(targets) - set(sources)
        if not sources or not targets:
            return 0, [], []
        dist = {s: 0 for s in sources}
        preds = collections.defaultdict(list)
        frontier = list(dict.fromkeys(sources))
        found = None
        for d in range(1, maxd + 1):
            nxt = []
            for u in frontier:
                for r, vs in self.sem(u).items():
                    for v in vs:
                        dv = dist.get(v)
                        if dv is None:
                            dist[v] = d
                            nxt.append(v)
                            preds[v].append((u, r))
                        elif dv == d:
                            preds[v].append((u, r))
            if any(dist.get(t) == d for t in targets):
                found = d
                break
            frontier = nxt
            if not frontier:
                break
        if found is None:
            return 0, [], []
        reached = sorted(t for t in targets if dist.get(t) == found)
        seqs, seen, budget = [], set(), 50000
        stack = [(t, ()) for t in reversed(reached)]
        while stack and len(seqs) < max_paths and budget > 0:
            budget -= 1
            v, tail = stack.pop()
            if dist[v] == 0:
                if tail not in seen:
                    seen.add(tail)
                    seqs.append(list(tail))
                continue
            for u, r in preds[v]:
                if dist[u] == dist[v] - 1:
                    stack.append((u, (r,) + tail))
        return found, seqs, [self.names[t] for t in reached]


def seeds_of(g, it):
    return sorted({i for i in (g.find(x) for x in it.get("sources") or []) if i is not None})


def targets_of(g, it):
    names = list(it.get("gold_entities") or []) + list(it.get("gold") or [])
    return sorted({i for i in (g.find(x) for x in names) if i is not None and not g.cvt[i]})


def hop_text(it):
    """The scorer's text: the wh-word as a marker token plus the question with its topic entities masked."""
    q = it["question"]
    wh = next((w for w in re.findall(r"[a-z]+", q.lower()) if w in WH), "none")
    return "qw%s %s" % (wh, mask_question(q, it.get("sources") or []))


def _words(s):
    w = s.replace("_", " ").split()
    if len(w) > 1 and w[-1] == "s":          # sibling_s -> sibling
        w = w[:-1]
    return " ".join(w)


def _rel_parts(r):
    inv = r.startswith(INV)
    parts = (r[len(INV):] if inv else r).split(".")
    return inv, _words(parts[-2]) if len(parts) >= 2 else "entity", _words(parts[-1])


def verbalize(semrel, ref):
    """Sub-query phrase of a semantic relation, without its verb: 'place of birth of X' (forward),
    'country whose capital is X' (backward), 'sibling of X through sibling relationship' (through a CVT)."""
    rs = semrel.split("|")
    if len(rs) == 1:
        inv, typ, prop = _rel_parts(rs[0])
        return ("%s whose %s is %s" % (typ, prop, ref)) if inv else ("%s of %s" % (prop, ref))
    (i1, t1, p1), (i2, t2, p2) = _rel_parts(rs[0]), _rel_parts(rs[-1])
    if i2:
        return "%s whose %s links to %s through %s" % (t2, p2, ref, p1)
    return "%s of %s through %s" % (p2, ref, t2)


def best_rel(rels, it):
    """The gold relation whose name shares most words with the question (ties: name order): parallel gold
    paths verbalise to the most natural sub-query."""
    q = set(tokens(it["question"]))
    return sorted(rels, key=lambda r: (-len(q & set(tokens(r.replace("|", " ")))), r))[0]


def seed_name_of(g, S, rel):
    """Name of the topic entity a relation leaves from (the first one that has it)."""
    for s in S:
        if rel in g.sem(s):
            return g.names[s]
    return g.names[S[0]] if S else ""


def plan_text(sq, it):
    """A sub-query as scorer text: topic entities masked, like the question."""
    return mask_question(sq or "", it.get("sources") or [])


def iter_split(data, name, split):
    """(item, triples) in file order: fbdata.py writes the item and graph files in the same order."""
    items = read_jsonl(os.path.join(data, name, split + ".jsonl"))
    with gzip.open(os.path.join(data, name, "graphs_%s.jsonl.gz" % split), "rt", encoding="utf-8") as f:
        for it, line in zip(items, f):
            d = json.loads(line)
            if d["id"] != it["id"]:
                raise SystemExit("!!! %s %s: item %s and graph %s are out of order" % (name, split, it["id"], d["id"]))
            yield it, d["triples"]


def load_semgold(data, name, split):
    p = os.path.join(data, name, "semgold_%s.jsonl" % split)
    if not os.path.exists(p):
        raise SystemExit("!!! %s is missing: run 'fbqa.py gold' first" % p)
    return {r["id"]: r for r in read_jsonl(p)}


def _dist(xs):
    xs = np.asarray(xs, dtype=np.float64)
    if not len(xs):
        return dict(n=0)
    return dict(n=int(len(xs)), mean=round(float(xs.mean()), 2), median=float(np.median(xs)),
                p90=float(np.percentile(xs, 90)), max=float(xs.max()))


# ---------------------------------------------------------------- gold
def cmd_gold(a):
    t0 = time.time()
    info = dict(dataset=a.name, max_depth=MAXD, splits={})
    for split in SPLITS:
        p = os.path.join(a.data, a.name, split + ".jsonl")
        if not os.path.exists(p):
            continue
        rows = []
        for k, (it, tr) in enumerate(iter_split(a.data, a.name, split)):
            g = SemGraph(tr)
            S, T = seeds_of(g, it), targets_of(g, it)
            d, seqs, reached = g.shortest(S, T)
            rows.append(dict(id=it["id"], sem_depth=d, sem_paths=seqs, raw_depth=it.get("depth", 0), n_seeds=len(S),
                             n_targets=len(T), reached=len(reached)))
            if (k + 1) % 2000 == 0:
                print("  %s %s: %d questions (%.0fs)" % (a.name, split, k + 1, time.time() - t0), flush=True)
        write_jsonl(rows, os.path.join(a.data, a.name, "semgold_%s.jsonl" % split))
        n = len(rows)
        reach = [r for r in rows if r["sem_depth"]]
        dep = collections.Counter(r["sem_depth"] if r["sem_depth"] else "none" for r in rows)
        raw_sem = collections.Counter("%s->%s" % (r["raw_depth"] or "none", r["sem_depth"] or "none") for r in rows)
        info["splits"][split] = dict(
            questions=n, semantic_depth={str(k): round(v / float(max(n, 1)), 4) for k, v in sorted(dep.items(), key=str)},
            raw_to_semantic={k: v for k, v in sorted(raw_sem.items())},
            paths_through_cvt=round(float(np.mean([any("|" in r for s in x["sem_paths"] for r in s) for x in reach])), 4)
            if reach else None,
            paths_per_question=_dist([len(r["sem_paths"]) for r in reach]),
            seeds_found=round(float(np.mean([r["n_seeds"] > 0 for r in rows])), 4) if n else None)
        print("%s %s: %d questions, semantic depth %s" % (a.name, split, n, info["splits"][split]["semantic_depth"]),
              flush=True)
    tr_rels = set()
    p = os.path.join(a.data, a.name, "semgold_train.jsonl")
    if os.path.exists(p):
        for r in read_jsonl(p):
            for s in r["sem_paths"]:
                tr_rels.update(s)
    for split in ("dev", "test"):
        p = os.path.join(a.data, a.name, "semgold_%s.jsonl" % split)
        if os.path.exists(p) and tr_rels:
            rs = [r for r in read_jsonl(p) if r["sem_depth"]]
            info["splits"][split]["every_path_needs_unseen_relation"] = round(float(np.mean(
                [not any(set(s) <= tr_rels for s in r["sem_paths"]) for r in rs])), 4) if rs else None
    info["train_path_relations"] = len(tr_rels)
    info["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(a.data, a.name, "semgold_info.json"), "w") as f:
        json.dump(info, f, indent=1)
    print("written: %s" % os.path.join(a.data, a.name, "semgold_info.json"))


# ---------------------------------------------------------------- relation scorer
class FbScorer(RelationScorer):
    """RelationScorer whose per-epoch dev accuracy reuses each dev hop's features (built once): the dev hops of
    CWQ carry hundreds of candidates each. The top relation is the same as rank()'s (ties by relation name)."""

    def accuracy(self, exs):
        if not exs:
            return None
        cache = self.__dict__.setdefault("_dev_cache", {})
        ok = []
        for e in exs:
            hit = cache.get(id(e))
            if hit is None:
                fams = sorted(set(e["cands"]))
                hit = cache[id(e)] = (self.example(e["text"], e["prev"], e["target"], fams, question=e.get("question")),
                                      fams)
            ex, fams = hit
            ok.append(fams[int(np.argmax(self._scores(ex)))] in e["gold"])
        return float(np.mean(ok))


def item_hops(g, it, sg, rng=None, cap=TRAIN_CANDS, sq=False):
    """Hops of one item along its gold semantic paths (teacher forcing): the candidates of hop k are the
    relations at the frontier reached from the topic entities along a gold prefix. rng: sample at most cap
    candidates (every gold relation kept); None keeps them all. sq: the hop's text is the verbalised gold
    sub-query of that hop (masked) and the question goes to the separate question features."""
    d, seqs = sg["sem_depth"], sg["sem_paths"]
    if not d or not seqs:
        return []
    S = seeds_of(g, it)
    if not S:
        return []
    text = hop_text(it)
    out, prefixes = [], [()]
    for k in range(d):
        nxt = []
        for pre in prefixes[:3]:
            F = g.execute(S, pre) if pre else {s: 1.0 for s in S}
            if not F:
                continue
            cands = g.frontier_rels(F)
            gold = sorted({tuple(s)[k] for s in seqs if tuple(s[:k]) == pre} & set(cands))
            if not gold:
                continue
            if rng is not None and len(cands) > cap:
                others = [c for c in cands if c not in gold]
                keep = rng.choice(len(others), size=max(cap - len(gold), 0), replace=False)
                cands = sorted(gold + [others[i] for i in keep])
            e = dict(text=text, prev=pre[-1] if pre else "SEED", target="final" if k == d - 1 else "bridge",
                     cands=cands, gold=gold, hop=k + 1, depth=d, id=it["id"])
            if sq:
                b = best_rel(gold, it)
                ref = seed_name_of(g, S, b) if k == 0 else "those"
                e["text"], e["question"] = plan_text("Find the %s." % verbalize(b, ref), it), text
            out.append(e)
            nxt.extend(pre + (r,) for r in gold)
        prefixes = nxt
        if not prefixes:
            break
    return out


def split_hops(a, split, rng):
    sq = getattr(a, "text", "question") == "subquery"
    sg = load_semgold(a.data, a.name, split)
    hops, n = [], 0
    for it, tr in iter_split(a.data, a.name, split):
        n += 1
        if a.limit and n > a.limit:
            break
        s = sg.get(it["id"])
        if s and s["sem_depth"]:
            hops.extend(item_hops(SemGraph(tr), it, s, rng, sq=sq))
    return hops


def hop_accuracy(sc, hops):
    groups = collections.defaultdict(list)
    conf = collections.Counter()
    for e in hops:
        pred = sc.rank(e["text"], e["prev"], e["target"], e["cands"], e.get("question"))[0][0]
        ok = pred in e["gold"]
        for key in ("all", "hop %d" % e["hop"], "depth %d hop %d" % (e["depth"], e["hop"]),
                    "multi" if len(e["cands"]) > 1 else "single"):
            groups[key].append(ok)
        if not ok:
            conf["gold %s, picked %s" % (e["gold"][0], pred)] += 1
    return ({k: dict(n=len(v), acc=round(float(np.mean(v)), 4)) for k, v in sorted(groups.items())},
            conf.most_common(30))


def top_words(sc, hops, n_rel=40, n=10):
    seen = collections.defaultdict(set)
    freq = collections.Counter()
    for e in hops:
        T = set(tokens(e["text"]))
        for r in e["gold"]:
            seen[r] |= T
            freq[r] += 1
    out = {}
    for r, _ in freq.most_common(n_rel):
        sc_w = sorted(((sc.W[sc._h("wr|%s|%s" % (w, r))], w) for w in seen[r]), reverse=True)
        out[r] = [[w, round(float(s), 3)] for s, w in sc_w[:n] if s > 0]
    return out


def cmd_fit(a):
    t0 = time.time()
    rng = np.random.RandomState(a.seed)
    train = split_hops(a, "train", rng)
    dev = split_hops(a, "dev", None)
    print("training hops: %d (%d with more than one candidate); dev hops: %d (%d)" % (
        len(train), sum(len(e["cands"]) > 1 for e in train), len(dev), sum(len(e["cands"]) > 1 for e in dev)),
        flush=True)
    sc = FbScorer(bits=a.bits, use_question=a.text == "subquery")
    try:
        hist, best = sc.fit(train, dev, epochs=a.epochs, lr=a.lr, l2=a.l2, seed=a.seed)
    except ValueError as e:          # every training hop has one candidate: nothing to learn
        print("!!! %s: the scorer keeps zero weights (ties are broken by relation name)" % e, flush=True)
        hist, best = [], 0
    os.makedirs(a.out, exist_ok=True)
    sc.meta.update(dataset=a.name, kind="freebase", text=a.text, epochs=a.epochs, lr=a.lr, l2=a.l2, seed=a.seed,
                   train_cands_cap=TRAIN_CANDS, frontier_cap=FRONTIER_CAP)
    model = os.path.join(a.out, "model.npz")
    sc.save(model)
    ev_dev, conf = hop_accuracy(sc, dev)
    info = dict(model=os.path.abspath(model), best_epoch=best, history=hist, n_train_hops=len(train),
                n_dev_hops=len(dev), candidates_dev=_dist([len(e["cands"]) for e in dev]), dev=ev_dev,
                dev_confusions=conf, top_words=top_words(sc, train), seconds=round(time.time() - t0, 1))
    with open(os.path.join(a.out, "fit_info.json"), "w") as f:
        json.dump(info, f, indent=1)
    print("\n%-24s %7s %9s" % ("dev hops", "n", "accuracy"))
    for k, v in ev_dev.items():
        print("%-24s %7d %9.4f" % (k, v["n"], v["acc"]))
    print("written: %s  (%.0fs)" % (a.out, time.time() - t0))


# ---------------------------------------------------------------- depth classifier
def cmd_depth(a):
    os.makedirs(a.out, exist_ok=True)
    tr_items = read_jsonl(os.path.join(a.data, a.name, "train.jsonl"))
    sg = load_semgold(a.data, a.name, "train")
    X, y = [], []
    for it in tr_items:
        d = sg.get(it["id"], {}).get("sem_depth")
        if d:
            X.append(mask_question(it["question"], it.get("sources") or []))
            y.append(d)
    nb = NBPlanner(alpha=0.5, keyf=str, unkeyf=int).fit(X, y)
    major = collections.Counter(y).most_common(1)[0][0]
    info = dict(train=len(y), train_depths={str(k): v for k, v in sorted(collections.Counter(y).items())},
                majority=major, splits={})
    for split in ("dev", "test"):
        p = os.path.join(a.data, a.name, split + ".jsonl")
        if not os.path.exists(p):
            continue
        items = read_jsonl(p)
        gs = load_semgold(a.data, a.name, split)
        pred = {it["id"]: int(nb.predict(mask_question(it["question"], it.get("sources") or []))) for it in items}
        with open(os.path.join(a.out, "depth_%s.json" % split), "w") as f:
            json.dump(pred, f)
        rr = [(pred[i], gs[i]["sem_depth"]) for i in pred if gs.get(i, {}).get("sem_depth")]
        info["splits"][split] = dict(n=len(rr), accuracy=round(float(np.mean([p_ == g_ for p_, g_ in rr])), 4)
                                     if rr else None,
                                     majority_accuracy=round(float(np.mean([g_ == major for _, g_ in rr])), 4)
                                     if rr else None,
                                     predicted={str(k): v for k, v in sorted(collections.Counter(pred.values()).items())})
        print("%s %s: depth accuracy %s (majority %s) on %d reachable questions" % (
            a.name, split, info["splits"][split]["accuracy"], info["splits"][split]["majority_accuracy"], len(rr)))
    with open(os.path.join(a.out, "depth_info.json"), "w") as f:
        json.dump(info, f, indent=1)


# ---------------------------------------------------------------- execution and metrics
def scorer_execute(g, S, depth, sc, text, cache, max_try=5, question=None, ranker=None):
    """Top relation at each hop among those at the frontier; the next one when the top one only leads back
    to a topic entity. text: one text for every hop, or a list (hop k's sub-query). ranker(text, prev, target,
    cands), when given, replaces sc.rank. Returns (answers {node: path count}, [[relation, probability], ...])."""
    F, banned, prev, chosen = {s: 1.0 for s in S}, set(S), "SEED", []
    for k in range(depth):
        cands = g.frontier_rels(F)
        if not cands:
            return {}, chosen
        target = "final" if k == depth - 1 else "bridge"
        tk = text[k] if isinstance(text, list) else text
        ck = (tuple(r for r, _ in chosen), target, tk)
        ranked = cache.get(ck)
        if ranked is None:
            ranked = cache[ck] = (ranker(tk, prev, target, cands) if ranker else
                                  sc.rank(tk, prev, target, cands, question))
        nxt = {}
        for r, p in ranked[:max_try]:
            nxt = g.step(F, r, banned)
            if nxt:
                chosen.append([r, round(float(p), 4)])
                break
        if not nxt:
            return {}, chosen
        F, prev = nxt, chosen[-1][0]
    return F, chosen


def mix_ranker(sc, sc_sq, qtext):
    """Relations ranked by the product of the question scorer's and the sub-query scorer's probabilities."""
    def rank(tk, prev, target, cands):
        a = dict(sc.rank(qtext, prev, target, cands))
        b = dict(sc_sq.rank(tk, prev, target, cands, qtext))
        z = {c: math.log(max(a.get(c, 0.0), 1e-12)) + math.log(max(b.get(c, 0.0), 1e-12)) for c in cands}
        m = max(z.values())
        e = {c: math.exp(v - m) for c, v in z.items()}
        t = sum(e.values())
        return sorted(((c, e[c] / t) for c in cands), key=lambda x: (-x[1], x[0]))
    return rank


def constrain(g, F, S, first_rel, sc, text, cache):
    """Intersect the answers with each topic entity the chain did not start from: among the relations that
    connect that entity to a current answer, the scorer's top one keeps the answers it reaches. An entity
    with no such relation, or whose relation would leave no answer, is skipped."""
    used = {s for s in S if first_rel in g.sem(s)}
    cons = []
    for s in S:
        if s in used:
            continue
        sem = g.sem(s)
        cands = sorted(r for r, vs in sem.items() if any(v in F for v in vs))
        if not cands:
            continue
        key = ("and", s, tuple(cands))
        ranked = cache.get(key)
        if ranked is None:
            ranked = cache[key] = sc.rank(text, "SEED", "final", cands)
        r, p = ranked[0]
        keep = set(sem[r])
        F2 = {v: w for v, w in F.items() if v in keep}
        if F2:
            F = F2
            cons.append([g.names[s], r, round(float(p), 4)])
    return F, cons


def rog_norm(s):
    s = str(s).lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def rog_hit(pred_names, gold):
    joined = " ".join(rog_norm(p) for p in pred_names)
    return 1.0 if any(rog_norm(x) and rog_norm(x) in joined for x in gold) else 0.0


def ceilings(item):
    gold = M.norm_set(item.get("gold") or [])
    n_in = item.get("answers_in_graph", 0)
    r = min(n_in, len(gold)) / float(len(gold)) if gold else 0.0
    return dict(hit=1.0 if n_in > 0 else 0.0, f1=2 * r / (1 + r) if r > 0 else 0.0)


def load_plans(path):
    """{id: (depth, [sub-queries])} from a planner's plans.jsonl (depth = number of sub-queries, 1 when the
    plan does not parse) or {id: depth} JSON."""
    if path.endswith(".json"):
        with open(path) as f:
            return {k: (int(v), []) for k, v in json.load(f).items()}
    out = {}
    for r in read_jsonl(path):
        sq = r.get("sub_queries")
        if sq is None:
            try:
                sq = [d.get("sub_query", "") for d in json.loads(r.get("text") or "[]")]
            except (ValueError, AttributeError):
                sq = []
        sq = [str(x) for x in sq] if isinstance(sq, list) else []
        out[r["id"]] = (max(1, min(MAXD, len(sq))), sq)
    return out


def cmd_run(a):
    t0 = time.time()
    sg = load_semgold(a.data, a.name, a.split)
    sc = RelationScorer.load(a.scorer) if a.scorer else None
    sc_sq = RelationScorer.load(a.scorer_sq) if getattr(a, "scorer_sq", None) else None
    nb = None
    if a.depth_file and os.path.exists(a.depth_file):
        with open(a.depth_file) as f:
            nb = {k: int(v) for k, v in json.load(f).items()}
    plan = load_plans(a.plans) if a.plans else None
    runs = [r for r in (a.runs or RUNS) if r == "oracle" or (sc is not None and (
        (not r.startswith("scorer@nb") or nb is not None) and (not r.startswith("scorer@plan") or plan is not None)
        and (not (r.startswith("scorer@plan-sq") or r.startswith("scorer@plan-mix")) or sc_sq is not None)))]
    os.makedirs(a.runs_dir, exist_ok=True)
    outs = {r: gzip.open(os.path.join(a.runs_dir, "records_%s_%s.jsonl.gz.tmp" % (r.replace("@", "_"), a.split)),
                         "wt", encoding="utf-8") for r in runs}
    acc = {r: collections.defaultdict(list) for r in runs}
    ceil = collections.defaultdict(list)
    for k, (it, tr) in enumerate(iter_split(a.data, a.name, a.split)):
        if a.limit and k >= a.limit:
            break
        s = sg.get(it["id"]) or dict(sem_depth=0, sem_paths=[])
        g = SemGraph(tr)
        S = seeds_of(g, it)
        text = hop_text(it)
        cache = {}
        c = ceilings(it)
        dkey = "depth %s" % (s["sem_depth"] or "none")
        for key in ("all", dkey):
            ceil[key + " hit"].append(c["hit"])
            ceil[key + " f1"].append(c["f1"])
            ceil[key + " reach"].append(1.0 if s["sem_depth"] else 0.0)
        gold1 = {x[0] for x in s["sem_paths"] if x}
        cache_sq, cache_mix, cache_and = {}, {}, {}
        for r in runs:
            base, conj, cons = r.split("+")[0], r.endswith("+and"), None
            if base == "oracle":
                d = s["sem_depth"]
                F = collections.defaultdict(float)
                for seq in s["sem_paths"]:
                    for v, w in g.execute(S, seq).items():
                        F[v] += w
                chosen = None
            elif base in ("scorer@plan-sq", "scorer@plan-mix"):
                d, sqs = (plan or {}).get(it["id"], (1, []))
                texts = [plan_text(sqs[k], it) if k < len(sqs) else text for k in range(d)]
                if base == "scorer@plan-sq":
                    F, chosen = scorer_execute(g, S, d, sc_sq, texts, cache_sq, question=text)
                else:
                    F, chosen = scorer_execute(g, S, d, None, texts, cache_mix, ranker=mix_ranker(sc, sc_sq, text))
            else:
                d = {"scorer@gold": s["sem_depth"] or 1, "scorer@1": 1, "scorer@2": 2,
                     "scorer@nb": (nb or {}).get(it["id"], 1),
                     "scorer@plan": (plan or {}).get(it["id"], (1, []))[0]}[base]
                F, chosen = scorer_execute(g, S, d, sc, text, cache)
            if conj:
                cons = []
                if F and chosen:
                    F, cons = constrain(g, F, S, chosen[0][0], sc, text, cache_and)
            ranked = sorted(F, key=lambda u: (-F[u], g.names[u]))
            names = [g.names[u] for u in ranked]
            m = M.prf(names, it.get("gold") or [])
            h1 = M.p_at_1(names, it.get("gold") or [])
            rh = rog_hit(names, it.get("gold") or [])
            rec = dict(id=it["id"], question=it["question"], sem_depth=s["sem_depth"], depth=d, relations=chosen,
                       n_pred=len(names), ranked=names[:KEEP_RANKED], gold=it.get("gold") or [], tp=m["tp"],
                       fp=m["fp"], fn=m["fn"], p=round(m["p"], 4), r=round(m["r"], 4), f1=round(m["f1"], 4),
                       hit1=h1, rog_hit=rh)
            if cons is not None:
                rec["constraints"] = cons
            if chosen is not None and s["sem_depth"]:
                rec["depth_ok"] = d == s["sem_depth"]
                rec["rel1_ok"] = bool(chosen) and chosen[0][0] in gold1
                rec["path_ok"] = [x for x, _ in chosen] in s["sem_paths"]
            outs[r].write(json.dumps(rec, ensure_ascii=False) + "\n")
            for key in ("all", dkey):
                acc[r][key].append(rec)
        if (k + 1) % 1000 == 0:
            print("  %s %s: %d questions (%.0fs)" % (a.name, a.split, k + 1, time.time() - t0), flush=True)
    for r in runs:
        outs[r].close()
        p = os.path.join(a.runs_dir, "records_%s_%s.jsonl.gz" % (r.replace("@", "_"), a.split))
        os.replace(p + ".tmp", p)
    mpath = os.path.join(a.runs_dir, "metrics_%s.json" % a.split)
    metrics = dict(dataset=a.name, split=a.split, runs={}, ceilings={})
    if os.path.exists(mpath):                  # runs added later (planner) keep the earlier ones
        with open(mpath) as f:
            metrics = json.load(f)
    metrics.update(scorer=os.path.abspath(a.scorer) if a.scorer else None, seconds=round(time.time() - t0, 1))
    for key in sorted({k.rsplit(" ", 1)[0] for k in ceil}):
        metrics["ceilings"][key] = dict(n=len(ceil[key + " hit"]), hit=round(float(np.mean(ceil[key + " hit"])), 4),
                                        oracle_f1=round(float(np.mean(ceil[key + " f1"])), 4),
                                        semantic_reach=round(float(np.mean(ceil[key + " reach"])), 4))
    for r in runs:
        metrics["runs"][r] = {key: summarize_recs(v) for key, v in sorted(acc[r].items())}
    with open(mpath + ".tmp", "w") as f:
        json.dump(metrics, f, indent=1)
    os.replace(mpath + ".tmp", mpath)
    print("\n%-12s %6s %7s %9s %9s %8s %7s %7s %7s" % ("run (all)", "n", "Hits@1", "macro-F1", "micro-F1", "RoG-Hit",
                                                       "depth", "rel1", "path"))
    for r in metrics["runs"]:
        v = metrics["runs"][r]["all"]
        f2 = lambda x: "    -" if x is None else "%.4f" % x
        print("%-12s %6d %7.4f %9.4f %9.4f %8.4f %7s %7s %7s" % (r, v["n"], v["hits1"], v["macro_f1"], v["micro_f1"],
                                                                 v["rog_hit"], f2(v["depth_acc"]), f2(v["rel1_acc"]),
                                                                 f2(v["path_acc"])))
    c = metrics["ceilings"]["all"]
    print("ceilings: answer in subgraph %.4f, oracle F1 %.4f, semantic reach %.4f  (%.0fs)" % (
        c["hit"], c["oracle_f1"], c["semantic_reach"], time.time() - t0))


def summarize_recs(recs):
    s = M.summarize([dict(tp=r["tp"], fp=r["fp"], fn=r["fn"], p=r["p"], r=r["r"], f1=r["f1"], n_pred=r["n_pred"])
                     for r in recs])
    out = dict(n=s["n"], hits1=round(float(np.mean([r["hit1"] for r in recs])), 4) if recs else 0.0,
               macro_f1=round(s["macro_f1"], 4), micro_f1=round(s["micro_f1"], 4), macro_p=round(s["macro_p"], 4),
               macro_r=round(s["macro_r"], 4), rog_hit=round(float(np.mean([r["rog_hit"] for r in recs])), 4)
               if recs else 0.0, empty=s.get("empty", 0),
               answers=_dist([r["n_pred"] for r in recs]))
    for k in ("depth_ok", "rel1_ok", "path_ok"):
        v = [r[k] for r in recs if k in r]
        out[k.replace("_ok", "_acc")] = round(float(np.mean(v)), 4) if v else None
    return out


# ---------------------------------------------------------------- planner targets (GPU stage)
def gold_plan(g, S, it, paths):
    """The gold path whose relations share most words with the question, and its sub-queries."""
    q = set(tokens(it["question"]))
    path = sorted(paths, key=lambda p: (-sum(len(q & set(tokens(r.replace("|", " ")))) for r in p), p))[0]
    return path, [verbalize(r, seed_name_of(g, S, r) if k == 0 else "those") for k, r in enumerate(path)]


def cmd_targets(a):
    rng = random.Random(a.seed)
    info = dict(dataset=a.name, splits={})
    for split in ("train", "dev"):
        sg = load_semgold(a.data, a.name, split)
        rows, skipped = [], collections.Counter()
        for it, tr in iter_split(a.data, a.name, split):
            s = sg.get(it["id"])
            if not s or not s["sem_depth"] or not s["sem_paths"]:
                skipped["no semantic path"] += 1
                continue
            g = SemGraph(tr)
            S = seeds_of(g, it)
            path, phrases = gold_plan(g, S, it, s["sem_paths"])
            sqs = ["%s %s." % (rng.choice(VERBS), ph) for ph in phrases]
            rows.append(dict(id=it["id"], dataset=a.name, depth=s["sem_depth"], question=it["question"],
                             target=json.dumps([{"sub_query": x} for x in sqs], ensure_ascii=False), path=path))
        write_jsonl(rows, os.path.join(a.data, a.name, "sft_fb_%s.jsonl" % split))
        info["splits"][split] = dict(n=len(rows), skipped=dict(skipped), depths={str(k): v for k, v in sorted(
            collections.Counter(r["depth"] for r in rows).items())}, examples=[r["target"] for r in rows[:5]])
        print("%s %s: %d targets %s" % (a.name, split, len(rows), info["splits"][split]["depths"]), flush=True)
    with open(os.path.join(a.data, a.name, "sft_fb_info.json"), "w") as f:
        json.dump(info, f, indent=1)


def _spread(rows, n, rng, key):
    """Up to n rows spread evenly over the groups of key(row); deterministic for a seed."""
    if n is None or n >= len(rows):
        return list(rows)
    g = collections.defaultdict(list)
    for r in rows:
        g[key(r)].append(r)
    out, per = [], max(1, n // max(len(g), 1))
    for k in sorted(g, key=str):
        grp = sorted(g[k], key=lambda r: str(r["id"]))
        rng.shuffle(grp)
        out += grp[:per]
    return out


def cmd_mix(a):
    rng = random.Random(a.seed)
    tr, dv = [], []
    info = dict(freebase={}, base_sft=os.path.abspath(os.path.expanduser(a.base_sft)) if a.base_sft else None)
    for name in a.datasets:
        for split, cap, dst in (("train", a.cap_train, tr), ("dev", a.cap_dev, dv)):
            rows = read_jsonl(os.path.join(a.data, name, "sft_fb_%s.jsonl" % split))
            g = collections.defaultdict(list)
            for r in rows:
                g[r["depth"]].append(r)
            for d in sorted(g):
                grp = sorted(g[d], key=lambda r: str(r["id"]))
                rng.shuffle(grp)
                dst.extend(grp[:cap] if cap else grp)
            info["freebase"]["%s %s" % (name, split)] = {str(d): min(len(v), cap or len(v)) for d, v in sorted(g.items())}
    if a.base_sft:
        b = os.path.expanduser(a.base_sft)
        key = lambda r: (r["dataset"], r.get("qtype") or r.get("depth"))
        btr = _spread(read_jsonl(os.path.join(b, "sft_train.jsonl")), a.replay_train, rng, key)
        bdv = _spread(read_jsonl(os.path.join(b, "sft_dev.jsonl")), a.replay_dev, rng, key)
        tr += btr
        dv += bdv
        info["replay"] = dict(train=len(btr), dev=len(bdv), groups=sorted({"%s/%s" % key(r) for r in btr}))
    rng.shuffle(tr)
    os.makedirs(a.out, exist_ok=True)
    write_jsonl(tr, os.path.join(a.out, "sft_train.jsonl"))
    write_jsonl(dv, os.path.join(a.out, "sft_dev.jsonl"))
    info.update(n_train=len(tr), n_dev=len(dv))
    with open(os.path.join(a.out, "sft_fb_info.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(json.dumps(info, indent=1))


# ---------------------------------------------------------------- report
def read_records(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def cmd_report(a):
    rd, name = a.runs_dir, a.name
    L = ["# E7 pilot: %s (Freebase subgraphs of the RoG release)" % name.upper(), "",
         "Generated by `adaptive/fbqa.py report` on %s. A semantic hop is one relation, or two through a CVT node; "
         "topic entities are given; relations at each hop are chosen by the learned scorer among those at the "
         "frontier; answers are every node the chosen path reaches, ranked by path count." % time.strftime("%Y-%m-%d"),
         ""]
    gi = os.path.join(a.data, name, "semgold_info.json")
    if os.path.exists(gi):
        with open(gi) as f:
            info = json.load(f)
        L += ["## Semantic depth (CVT folded into one hop)", "", "| split | questions | depth shares | paths through "
              "a CVT | test path needs an unseen relation |", "|---|---|---|---|---|"]
        for sp, v in info["splits"].items():
            L.append("| %s | %d | %s | %s | %s |" % (sp, v["questions"], ", ".join("%s: %.3f" % kv for kv in
                                                                                 v["semantic_depth"].items()),
                                                    v.get("paths_through_cvt"),
                                                    v.get("every_path_needs_unseen_relation", "-")))
        L += [""]
    fi = os.path.join(rd, "relscore", "fit_info.json")
    if os.path.exists(fi):
        with open(fi) as f:
            fit = json.load(f)
        L += ["## Relation scorer", "", "Trained on %d hops of the train gold paths, best epoch %s; candidates per dev "
              "hop: median %s, p90 %s." % (fit["n_train_hops"], fit["best_epoch"],
                                          fit["candidates_dev"].get("median"), fit["candidates_dev"].get("p90")), "",
              "| dev hops | n | top-1 relation in gold |", "|---|---|---|"]
        for k, v in fit["dev"].items():
            L.append("| %s | %d | %.4f |" % (k, v["n"], v["acc"]))
        L += [""]
    di = os.path.join(rd, "depth", "depth_info.json")
    if os.path.exists(di):
        with open(di) as f:
            dinfo = json.load(f)
        L += ["## Depth classifier (Naive Bayes, masked question)", "", "| split | reachable | accuracy | majority "
              "(always %s) |" % dinfo["majority"], "|---|---|---|---|"]
        for sp, v in dinfo["splits"].items():
            L.append("| %s | %d | %s | %s |" % (sp, v["n"], v["accuracy"], v["majority_accuracy"]))
        L += [""]
    pairs_out = {}
    for split in ("test", "dev"):
        mp = os.path.join(rd, "metrics_%s.json" % split)
        if not os.path.exists(mp):
            continue
        with open(mp) as f:
            met = json.load(f)
        c = met["ceilings"]["all"]
        L += ["## %s" % split.capitalize(), "",
              "Ceilings: an answer in the subgraph %.4f, F1 when returning exactly the gold answers present %.4f, "
              "an answer within %d semantic hops %.4f." % (c["hit"], c["oracle_f1"], MAXD, c["semantic_reach"]), "",
              "| run | n | Hits@1 | macro-F1 | micro-F1 | RoG-style Hit | depth acc. | hop-1 relation | path | "
              "answers (median) |", "|---|---|---|---|---|---|---|---|---|---|"]
        f2 = lambda x: "-" if x is None else "%.4f" % x
        for r, v in met["runs"].items():
            w = v["all"]
            L.append("| %s | %d | %.4f | %.4f | %.4f | %.4f | %s | %s | %s | %s |" % (
                r, w["n"], w["hits1"], w["macro_f1"], w["micro_f1"], w["rog_hit"], f2(w["depth_acc"]),
                f2(w["rel1_acc"]), f2(w["path_acc"]), w["answers"].get("median")))
        groups = sorted(k for k in met["ceilings"] if k != "all")
        L += ["", "Macro-F1 by semantic depth (n; ceiling = oracle F1):", "",
              "| run | " + " | ".join("%s (n %d; %.3f)" % (k, met["ceilings"][k]["n"], met["ceilings"][k]["oracle_f1"])
                                    for k in groups) + " |", "|---|" + "---|" * len(groups)]
        for r, v in met["runs"].items():
            L.append("| %s | %s |" % (r, " | ".join("%.4f" % v[k]["macro_f1"] if k in v else "-" for k in groups)))
        L += [""]
        recs = {}
        for r in met["runs"]:
            p = os.path.join(rd, "records_%s_%s.jsonl.gz" % (r.replace("@", "_"), split))
            if os.path.exists(p):
                recs[r] = {x["id"]: x for x in read_records(p)}
        rows = []
        for ra, rb in PAIRS:
            if ra in recs and rb in recs:
                ids = sorted(set(recs[ra]) & set(recs[rb]))
                pb = M.paired_bootstrap([recs[ra][i] for i in ids], [recs[rb][i] for i in ids], B=a.boot)
                rows.append((ra, rb, pb))
                pairs_out["%s %s vs %s" % (split, ra, rb)] = pb
        if rows:
            L += ["Paired bootstrap of macro-F1 (%d resamples):" % a.boot, "", "| A vs B | difference | 95% CI | p | "
                  "better / worse questions |", "|---|---|---|---|---|"]
            for ra, rb, pb in rows:
                L.append("| %s vs %s | %+.4f | %+.4f to %+.4f | %.4f | %d / %d |" % (
                    ra, rb, pb["d_macro"], pb["d_macro_ci"][0], pb["d_macro_ci"][1], pb["p_macro"], pb["improved"],
                    pb["degraded"]))
            L += [""]
    if name in COMPARATORS:
        L += ["## Published comparators (reported numbers, not rerun)", "", "| system | measure | value |",
              "|---|---|---|"]
        for s_, m_, v_ in COMPARATORS[name]:
            L.append("| %s | %s | %.2f |" % (s_, m_, v_))
        L += ["", "RoG-style Hit counts any gold answer found anywhere in the prediction list; our Hits@1 is strict "
              "top-1, so only macro-F1 is directly comparable with SubgraphRAG.", ""]
    out = a.out or os.path.join(rd, "FB_PILOT_%s.md" % name)
    with open(out, "w") as f:
        f.write("\n".join(L) + "\n")
    with open(out[:-3] + "_pairs.json", "w") as f:
        json.dump(pairs_out, f, indent=1)
    print("\n".join(L))
    print("written: %s" % out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd")
    for nm in ("gold", "fit", "depth", "run", "report", "targets", "mix"):
        p = sub.add_parser(nm)
        p.add_argument("--data", required=True, help="Study 3 data folder (with <name>/ from fbdata.py)")
        if nm == "mix":
            p.add_argument("--datasets", nargs="+", default=list(FB_SETS), choices=sorted(FB.REPOS))
            p.add_argument("--base-sft", help="SFT folder of the planner trained before (sft_train/dev.jsonl)")
            p.add_argument("--out", required=True)
            p.add_argument("--cap-train", type=int, default=3000, help="Freebase targets per dataset and depth")
            p.add_argument("--cap-dev", type=int, default=150)
            p.add_argument("--replay-train", type=int, default=4000)
            p.add_argument("--replay-dev", type=int, default=240)
            p.add_argument("--seed", type=int, default=0)
            continue
        p.add_argument("--name", required=True, choices=sorted(FB.REPOS))
        if nm == "targets":
            p.add_argument("--seed", type=int, default=0)
        if nm in ("fit", "depth"):
            p.add_argument("--out", required=True)
        if nm == "fit":
            p.add_argument("--epochs", type=int, default=8)
            p.add_argument("--lr", type=float, default=0.3)
            p.add_argument("--l2", type=float, default=1e-6)
            p.add_argument("--bits", type=int, default=22)
            p.add_argument("--seed", type=int, default=0)
            p.add_argument("--limit", type=int, help="first N questions per split (tests)")
            p.add_argument("--text", choices=["question", "subquery"], default="question",
                           help="hop text: the masked question, or the hop's verbalised gold sub-query")
        if nm == "run":
            p.add_argument("--split", required=True, choices=["dev", "test", "train"])
            p.add_argument("--runs-dir", required=True)
            p.add_argument("--scorer", help="model.npz of 'fit'")
            p.add_argument("--depth-file", help="depth_<split>.json of 'depth'")
            p.add_argument("--plans", help="planner plans (plans.jsonl) or {id: depth} JSON for scorer@plan")
            p.add_argument("--scorer-sq", help="model.npz of 'fit --text subquery' for scorer@plan-sq")
            p.add_argument("--runs", nargs="*", choices=RUNS + MORE_RUNS)
            p.add_argument("--limit", type=int)
        if nm == "report":
            p.add_argument("--runs-dir", required=True)
            p.add_argument("--out")
            p.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args(argv)
    if not a.cmd:
        ap.print_help()
        return
    a.data = os.path.expanduser(a.data)
    {"gold": cmd_gold, "fit": cmd_fit, "depth": cmd_depth, "run": cmd_run, "report": cmd_report,
     "targets": cmd_targets, "mix": cmd_mix}[a.cmd](a)


if __name__ == "__main__":
    main()
