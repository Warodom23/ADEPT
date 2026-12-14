#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""WebQSP and CWQ (Freebase) for Study 3: the per-question subgraphs released with RoG, as kit item files,
and the data profile that decides how the planner and the executor are ported to Freebase.

Source: rmanluo/RoG-webqsp and rmanluo/RoG-cwq on Hugging Face (fields id, question, answer, q_entity,
a_entity, graph = [[head, relation, tail], ...]; splits train / validation / test). Entities are names;
Freebase mediator (CVT) nodes keep their ids (m.0... / g.1...).

  download  both datasets as parquet files (huggingface_hub), e.g. into ~/data/rog
  convert   data/<name>/{train,dev,test}.jsonl (validation -> dev) and graphs_<split>.jsonl.gz (the triples
            of every question), with the weak gold of RoG: every shortest path from a topic entity to an
            answer entity, as directed relation sequences (inv_<relation> when an edge is walked backwards)
  stats     data profile: questions, topic entities, answers, subgraph sizes, answers present in the
            subgraph, shortest-path length, CVT nodes on the paths, relation vocabulary, relations on test
            paths never seen on training paths, question openings -> stats.json and stats.md

  python3 adaptive/fbdata.py download --out ~/data/rog
  python3 adaptive/fbdata.py convert --name webqsp --src ~/data/rog/RoG-webqsp --out S3/data
  python3 adaptive/fbdata.py stats --data S3/data --name webqsp
"""
import argparse
import collections
import glob
import gzip
import json
import os
import re
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

REPOS = {"webqsp": "rmanluo/RoG-webqsp", "cwq": "rmanluo/RoG-cwq"}
SPLITS = {"train": "train", "validation": "dev", "test": "test"}
INV = "inv_"
CVT = re.compile(r"^[mg]\.[0-9a-z_]+$")
LITERAL = re.compile(r"^-?\d+(?:\.\d+)?$|^\d{4}(?:-\d{2}(?:-\d{2})?)?$")
MAX_DEPTH = 4
MAX_PATHS = 30


def node_kind(name):
    if CVT.match(name):
        return "cvt"
    if LITERAL.match(name):
        return "literal"
    return "entity"


def norm(s):
    return " ".join(str(s).lower().split())


# ---------------------------------------------------------------- reading the release
def iter_rows(src, split):
    """Rows of one split: from local parquet files (a download folder), a <split>.jsonl file (tests),
    or a Hugging Face id through the datasets library."""
    if os.path.isdir(src):
        files = sorted(glob.glob(os.path.join(src, "**", "%s-*.parquet" % split), recursive=True))
        if not files:
            files = sorted(glob.glob(os.path.join(src, "**", "%s*.parquet" % split), recursive=True))
        if files:
            import pyarrow.parquet as pq
            for f in files:
                pf = pq.ParquetFile(f)
                for b in pf.iter_batches(batch_size=64):
                    for row in b.to_pylist():
                        yield row
            return
        jl = os.path.join(src, "%s.jsonl" % split)
        if os.path.exists(jl):
            with open(jl) as f:
                for line in f:
                    if line.strip():
                        yield json.loads(line)
            return
        raise SystemExit("!!! no %s parquet or jsonl file under %s" % (split, src))
    from datasets import load_dataset
    for row in load_dataset(src, split=split):
        yield row


def download(out):
    """Both releases as parquet files; DOWNLOAD_OK is written in a folder once its download has finished."""
    from huggingface_hub import snapshot_download
    for name, repo in sorted(REPOS.items()):
        d = os.path.join(out, repo.split("/")[1])
        if os.path.exists(os.path.join(d, "DOWNLOAD_OK")):
            print("%s: already downloaded in %s" % (repo, d), flush=True)
            continue
        t0 = time.time()
        p = snapshot_download(repo_id=repo, repo_type="dataset", local_dir=d, allow_patterns=["*.parquet", "*.md",
                                                                                            "*.json"])
        files = glob.glob(os.path.join(p, "**", "*.parquet"), recursive=True)
        mb = sum(os.path.getsize(f) for f in files) / 1e6
        with open(os.path.join(d, "DOWNLOAD_OK"), "w") as f:
            f.write("%s %d parquet files %.0f MB %s\n" % (repo, len(files), mb, time.strftime("%Y-%m-%d %H:%M")))
        print("%s -> %s (%d parquet files, %.0f MB, %.0fs)" % (repo, p, len(files), mb, time.time() - t0), flush=True)


# ---------------------------------------------------------------- one question
class SubGraph(object):
    """Directed adjacency of one question's triples; every edge is also stored backwards as inv_<relation>."""

    def __init__(self, triples):
        self.idx, self.names = {}, []
        self.adj = collections.defaultdict(list)
        self.rels = collections.Counter()
        for tr in triples:
            if len(tr) != 3:
                continue
            h, r, t = str(tr[0]), str(tr[1]).strip(), str(tr[2])
            a, b = self._node(h), self._node(t)
            self.adj[a].append((b, r))
            self.adj[b].append((a, INV + r))
            self.rels[r] += 1
        self.lower = {}
        for i, nm in enumerate(self.names):
            self.lower.setdefault(norm(nm), i)

    def _node(self, name):
        i = self.idx.get(name)
        if i is None:
            i = self.idx[name] = len(self.names)
            self.names.append(name)
        return i

    def find(self, name):
        i = self.idx.get(name)
        return i if i is not None else self.lower.get(norm(name))

    def shortest_paths(self, sources, targets, max_depth=MAX_DEPTH, max_paths=MAX_PATHS):
        """(depth, [relation sequences], cvt_on_path) of the shortest paths from any source to any target,
        or (None, [], False) when no target is within max_depth hops."""
        dist = {s: 0 for s in sources}
        preds = collections.defaultdict(list)            # node -> [(predecessor, relation)] on shortest paths
        frontier = list(dict.fromkeys(sources))
        targets = set(targets) - set(sources)
        found = None
        for d in range(1, max_depth + 1):
            nxt = []
            for u in frontier:
                for v, r in self.adj.get(u, ()):
                    dv = dist.get(v)
                    if dv is None:
                        dist[v] = d
                        nxt.append(v)
                        preds[v].append((u, r))
                    elif dv == d:
                        preds[v].append((u, r))
            if any(t in dist and dist[t] == d for t in targets):
                found = d
                break
            frontier = nxt
            if not frontier:
                break
        if found is None:
            return None, [], False
        seqs, cvt = [], False
        seen = set()
        stack = [(t, ()) for t in sorted(targets) if dist.get(t) == found]
        budget = 50000                                    # pops: bounds questions with very many shortest paths
        while stack and len(seqs) < max_paths and budget > 0:
            budget -= 1
            v, tail = stack.pop()
            if dist[v] == 0:
                key = tail
                if key not in seen:
                    seen.add(key)
                    seqs.append(list(key))
                continue
            for u, r in preds[v]:
                if dist[u] == dist[v] - 1:
                    if dist[u] > 0 and node_kind(self.names[u]) == "cvt":
                        cvt = True
                    stack.append((u, (r,) + tail))
        return found, seqs, cvt


def convert_row(row, name, split):
    g = SubGraph(row.get("graph") or [])
    q_ent = [str(x) for x in (row.get("q_entity") or [])]
    a_ent = [str(x) for x in (row.get("a_entity") or [])]
    answers = [str(x) for x in (row.get("answer") or [])]
    src = [i for i in (g.find(x) for x in q_ent) if i is not None]
    tgt = [i for i in (g.find(x) for x in (a_ent or answers)) if i is not None]
    depth, paths, cvt = g.shortest_paths(src, tgt)
    item = dict(id=str(row["id"]), dataset=name, split=split, question=str(row["question"]),
                depth=depth or 0, source=q_ent[0] if q_ent else "", sources=q_ent, gold=answers,
                gold_entities=a_ent, paths=paths, cvt_on_path=cvt, sig=None, chain=[], group=str(row["id"]),
                n_triples=sum(g.rels.values()), n_nodes=len(g.names), n_relations=len(g.rels),
                topic_in_graph=len(src), answers_in_graph=sum(1 for x in answers if g.find(x) is not None),
                answer_kinds=sorted({node_kind(x) for x in answers}))
    return item, [list(t) for t in (row.get("graph") or [])]


def convert(a):
    t0 = time.time()
    outdir = os.path.join(a.out, a.name)
    os.makedirs(outdir, exist_ok=True)
    counts = {}
    for raw, split in SPLITS.items():
        items = []
        gpath = os.path.join(outdir, "graphs_%s.jsonl.gz" % split)
        with gzip.open(gpath + ".tmp", "wt", encoding="utf-8") as gf:
            for k, row in enumerate(iter_rows(a.src, raw)):
                it, triples = convert_row(row, a.name, split)
                items.append(it)
                gf.write(json.dumps(dict(id=it["id"], triples=triples), ensure_ascii=False) + "\n")
                if a.limit and k + 1 >= a.limit:
                    break
                if (k + 1) % 2000 == 0:
                    print("  %s %s: %d questions (%.0fs)" % (a.name, split, k + 1, time.time() - t0), flush=True)
        os.replace(gpath + ".tmp", gpath)
        from adaptive.datasets import write_jsonl
        write_jsonl(items, os.path.join(outdir, split + ".jsonl"))
        counts[split] = len(items)
        print("%s %s: %d questions -> %s" % (a.name, split, len(items), outdir), flush=True)
    with open(os.path.join(outdir, "build_info.json"), "w") as f:
        json.dump(dict(source=a.src, counts=counts, max_depth=MAX_DEPTH, max_paths=MAX_PATHS,
                       seconds=round(time.time() - t0, 1)), f, indent=1)


def load_graph(data, name, split, qid):
    """The triples of one question (slow: scans the split's graph file; for spot checks)."""
    with gzip.open(os.path.join(data, name, "graphs_%s.jsonl.gz" % split), "rt", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["id"] == qid:
                return d["triples"]
    return None


# ---------------------------------------------------------------- profile
def _dist(xs):
    xs = np.asarray(xs, dtype=np.float64)
    if not len(xs):
        return dict(n=0)
    return dict(n=int(len(xs)), mean=round(float(xs.mean()), 2), median=float(np.median(xs)),
                p90=float(np.percentile(xs, 90)), max=float(xs.max()))


def _share(c, n):
    return {str(k): round(v / float(max(n, 1)), 4) for k, v in sorted(c.items(), key=lambda kv: str(kv[0]))}


def profile(data, name):
    from adaptive.datasets import read_jsonl
    out = dict(dataset=name, splits={})
    train_rels = set()
    by_split = {}
    for split in ("train", "dev", "test"):
        p = os.path.join(data, name, split + ".jsonl")
        if os.path.exists(p):
            by_split[split] = read_jsonl(p)
    for it in by_split.get("train", []):
        for s in it["paths"]:
            train_rels.update(r[len(INV):] if r.startswith(INV) else r for r in s)
    for split, items in by_split.items():
        n = len(items)
        depth = collections.Counter(it["depth"] if it["depth"] else "none" for it in items)
        nq = collections.Counter(min(len(it["sources"]), 3) for it in items)
        opening = collections.Counter((it["question"].split() or ["?"])[0].lower() for it in items)
        kinds = collections.Counter(k for it in items for k in it["answer_kinds"])
        rel_prefix = collections.Counter()
        unseen_q = 0
        for it in items:
            seqs = [{r[len(INV):] if r.startswith(INV) else r for r in s} for s in it["paths"]]
            for r in set().union(*seqs) if seqs else ():
                rel_prefix[r.split(".")[0]] += 1
            # every shortest path of the question needs a relation never seen on a training path
            if split != "train" and seqs and not any(s <= train_rels for s in seqs):
                unseen_q += 1
        reach = [it for it in items if it["depth"]]
        out["splits"][split] = dict(
            questions=n,
            topic_entities=_share(nq, n),
            topic_found_in_graph=round(np.mean([it["topic_in_graph"] > 0 for it in items]), 4) if n else None,
            answers=_dist([len(it["gold"]) for it in items]),
            multi_answer_share=round(np.mean([len(it["gold"]) > 1 for it in items]), 4) if n else None,
            answer_in_graph_share=round(np.mean([it["answers_in_graph"] > 0 for it in items]), 4) if n else None,
            answers_in_graph_micro=round(sum(it["answers_in_graph"] for it in items) /
                                         float(max(sum(len(it["gold"]) for it in items), 1)), 4),
            answer_kinds=_share(kinds, n),
            triples=_dist([it["n_triples"] for it in items]), nodes=_dist([it["n_nodes"] for it in items]),
            relations_per_graph=_dist([it["n_relations"] for it in items]),
            shortest_path_depth=_share(depth, n),
            cvt_on_shortest_path=round(np.mean([it["cvt_on_path"] for it in reach]), 4) if reach else None,
            relation_paths_per_question=_dist([len(it["paths"]) for it in reach]),
            relation_domains_on_paths=dict(rel_prefix.most_common(15)),
            question_words=_dist([len(it["question"].split()) for it in items]),
            question_openings=dict(opening.most_common(10)),
            questions_with_a_path_relation_unseen_in_train=(round(unseen_q / float(max(len(reach), 1)), 4)
                                                            if split != "train" else None))
    out["train_path_relations"] = len(train_rels)
    return out


def write_profile(prof, path_json):
    with open(path_json, "w") as f:
        json.dump(prof, f, indent=1)
    L = ["# %s data profile" % prof["dataset"], "",
         "Shortest paths are searched up to %d hops from any topic entity to any answer entity; depth 'none' = "
         "no answer within that range (or not in the subgraph)." % MAX_DEPTH, ""]
    rows = [("questions", lambda s: s["questions"]),
            ("topic entities found in the subgraph", lambda s: s["topic_found_in_graph"]),
            ("answers per question (median / mean / p90)", lambda s: "%s / %s / %s" % (
                s["answers"].get("median"), s["answers"].get("mean"), s["answers"].get("p90"))),
            ("questions with more than one answer", lambda s: s["multi_answer_share"]),
            ("questions with an answer in the subgraph", lambda s: s["answer_in_graph_share"]),
            ("answers present in the subgraph (micro)", lambda s: s["answers_in_graph_micro"]),
            ("triples per subgraph (median / p90 / max)", lambda s: "%s / %s / %s" % (
                s["triples"].get("median"), s["triples"].get("p90"), s["triples"].get("max"))),
            ("relations per subgraph (median)", lambda s: s["relations_per_graph"].get("median")),
            ("shortest-path depth shares", lambda s: ", ".join("%s: %.3f" % kv for kv in
                                                              s["shortest_path_depth"].items())),
            ("CVT node on a shortest path (reachable questions)", lambda s: s["cvt_on_shortest_path"]),
            ("answer kinds", lambda s: ", ".join("%s: %.3f" % kv for kv in s["answer_kinds"].items())),
            ("question openings", lambda s: ", ".join("%s %d" % kv for kv in s["question_openings"].items())),
            ("every shortest path needs a relation unseen on training paths (reachable)",
             lambda s: s["questions_with_a_path_relation_unseen_in_train"])]
    splits = list(prof["splits"])
    L += ["| | " + " | ".join(splits) + " |", "|---|" + "---|" * len(splits)]
    for label, fn in rows:
        L.append("| %s | %s |" % (label, " | ".join(str(fn(prof["splits"][s])) for s in splits)))
    L += ["", "Relations on training paths: %d" % prof["train_path_relations"]]
    with open(path_json[:-5] + ".md", "w") as f:
        f.write("\n".join(L) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd")
    d = sub.add_parser("download")
    d.add_argument("--out", required=True)
    c = sub.add_parser("convert")
    c.add_argument("--name", required=True, choices=sorted(REPOS))
    c.add_argument("--src", required=True, help="download folder of the dataset, or its Hugging Face id")
    c.add_argument("--out", required=True, help="Study 3 data folder")
    c.add_argument("--limit", type=int, help="first N questions per split (tests)")
    s = sub.add_parser("stats")
    s.add_argument("--data", required=True)
    s.add_argument("--name", required=True, choices=sorted(REPOS))
    s.add_argument("--out", help="default: <data>/<name>/stats.json")
    a = ap.parse_args(argv)
    if a.cmd == "download":
        download(os.path.expanduser(a.out))
    elif a.cmd == "convert":
        a.src, a.out = os.path.expanduser(a.src), os.path.expanduser(a.out)
        convert(a)
    elif a.cmd == "stats":
        prof = profile(os.path.expanduser(a.data), a.name)
        out = a.out or os.path.join(os.path.expanduser(a.data), a.name, "stats.json")
        write_profile(prof, out)
        with open(out[:-5] + ".md") as f:
            print(f.read())
        print("written: %s and %s" % (out, out[:-5] + ".md"))
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
