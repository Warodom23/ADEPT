#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Study 3 question sets as JSON-lines files, one item per question (Python 3.8+).

  biohopr   BioHopR at depth 1 and 2. Depth 2 = the original questions (BRACED's splits, its
            200-question dev carve-out, its gold). Depth 1 = BioHopR's own hop1_question about
            the bridge, with BioHopR's answer list; kept only when that list is exactly the
            bridge's neighbours through the question's relation (otherwise the answer list
            belongs to the 2-hop question, not to the 1-hop one), de-duplicated, and assigned
            to one split only (test > dev > train).
  biohopr3  3-hop questions generated from PrimeKG with BioHopR's five relation families and
            its wording. Every chain source -> bridge 1 -> 1..3 bridges 2 -> answers has a unique
            first hop, so the 2-hop question from bridge 1 has the same answers (path semantics);
            with a unique second hop the 1-hop question from bridge 2 is added too. Split 70/10/20
            by source entity (no source shared between splits).
  metaqa    MetaQA (vanilla) 1-, 2- and 3-hop with the relation path from its qtype files.

Item fields: id, dataset, split, depth, question, source, source_type, gold (names),
sig (one [relation family, answer type] per hop), chain (bridge names, when known), group
(items with the same answers: nested variants or the 1-/2-hop pair of one BioHopR row).

  python3 adaptive/datasets.py biohopr  --splits cache/biohopr_splits.pkl --graph cache/typed_graph.npz --out s3data
  python3 adaptive/datasets.py biohopr3 --graph cache/typed_graph.npz --out s3data
  python3 adaptive/datasets.py metaqa   --root ~/data/MetaQA --out s3data
"""
import argparse
import collections
import json
import os
import random
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from common import biohopr as BH            # noqa: E402
from adaptive.plan import LEXICONS          # noqa: E402

FAMILY_RELS = {f["name"]: f["rels"] for lx in LEXICONS.values() for f in lx["relations"]}
BIOHOPR_FAMILIES = ["drug_protein", "disease_protein", "indication", "drug_effect", "disease_phenotype"]
FAMILY_TYPES = {"drug_protein": ("drug", "gene/protein"), "disease_protein": ("disease", "gene/protein"),
                "indication": ("drug", "disease"), "drug_effect": ("drug", "effect/phenotype"),
                "disease_phenotype": ("disease", "effect/phenotype")}
TYPE_WORDS = {"drug", "drugs", "disease", "diseases", "gene", "genes", "protein", "proteins", "gene/protein",
              "phenotype", "phenotypes", "effect", "effects", "effect/phenotype", "symptom", "symptoms"}


# ---------------------------------------------------------------- io
def write_jsonl(items, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def load_items(root, datasets=("biohopr",), split="test", depths=None):
    out = []
    for d in datasets:
        p = os.path.join(root, d, split + ".jsonl")
        if not os.path.exists(p):
            raise SystemExit("!!! missing %s (build it with adaptive/datasets.py %s)" % (p, d))
        for it in read_jsonl(p):
            if depths is None or it["depth"] in depths:
                out.append(it)
    return out


def summary(items):
    c = collections.Counter((it["split"], it["depth"]) for it in items)
    return {"%s/d%d" % k: v for k, v in sorted(c.items())}


# ---------------------------------------------------------------- BioHopR depth 1 + 2
def _name_index(G):
    idx = {}
    for i, nm in enumerate(G.names):
        idx.setdefault(nm.lower().strip(), i)
    return idx


def _fam_nbrs(G, u, family, ttype):
    return G.neighbors(u, ttype, FAMILY_RELS[family])


def build_biohopr(splits_path, G, phrasing="single"):
    with open(splits_path, "rb") as f:
        import pickle
        sp = pickle.load(f)
    rows = {"train": list(sp["train"]), "test": list(sp["test"])}
    rows["train"], rows["dev"] = BH.carve_dev(rows["train"])     # BRACED's dev carve-out (raw rows)
    pos = _name_index(G)
    qkey = "hop2_question_multi" if phrasing == "multi" else "hop2_question"
    q1key = "hop1_question_multi" if phrasing == "multi" else "hop1_question"
    dname, pfx = ("biohopr_multi", "bhm") if phrasing == "multi" else ("biohopr", "bh")
    out = {s: [] for s in ("train", "dev", "test")}
    one_hop = {}
    stats = collections.Counter()
    for split in ("test", "dev", "train"):
        for i, s in enumerate(rows[split]):
            ex = BH.pack(s)
            tid, _ = BH.parse_question(ex["question"])
            info = BH.TEMPLATE_INFO.get(tid)
            if not info:
                stats["no_template"] += 1
                continue
            gid = "%s-%s-%d" % (pfx, split, i)
            out[split].append(dict(
                id=gid + "-d2", dataset=dname, split=split, depth=2, question=str(s.get(qkey) or ex["question"]),
                source=ex["source"], source_type=info["S"], gold=ex["gold"],
                sig=[[info["rel1"], info["B"]], [info["rel2"], info["T"]]], chain=[ex["bridge"]], group=gid,
                template=tid, raw_index=i))
            stats["d2"] += 1
            # depth 1: the bridge question, only when BioHopR's answers are the bridge's neighbours
            q1 = str(s.get(q1key) or "").strip()
            b = pos.get(ex["bridge"].lower().strip())
            if not q1 or b is None:
                stats["d1_missing"] += 1
                continue
            nb = {G.names[u].lower() for u in _fam_nbrs(G, b, info["rel2"], info["T"])}
            gold = {g.lower().strip() for g in ex["gold"] if g.strip()}
            if gold != nb:
                stats["d1_answers_not_the_bridge_neighbours"] += 1
                continue
            key = q1.lower()
            if key in one_hop:
                stats["d1_duplicate"] += 1
                continue
            one_hop[key] = split
            out[split].append(dict(
                id=gid + "-d1", dataset=dname, split=split, depth=1, question=q1, source=ex["bridge"],
                source_type=info["B"], gold=ex["gold"], sig=[[info["rel2"], info["T"]]], chain=[], group=gid,
                template=tid + "-h1", raw_index=i))
            stats["d1"] += 1
    return out, dict(stats)


# ---------------------------------------------------------------- BioHopR-3 (generated)
# relative clause "X that <verb> Y" for answer-side type X reached from Y through a family,
# in BioHopR's wording (several variants where BioHopR itself uses several)
CLAUSES = {
    ("disease", "disease_protein"): ["is related to", "is associated with"],
    ("gene/protein", "disease_protein"): ["is related to", "is associated with"],
    ("gene/protein", "drug_protein"): ["is associated with"],
    ("drug", "drug_protein"): ["is associated with"],
    ("drug", "indication"): ["can treat"],
    ("disease", "indication"): ["is treated by"],
    ("effect/phenotype", "drug_effect"): ["is a side effect of"],
    ("drug", "drug_effect"): ["has side effect"],
    ("effect/phenotype", "disease_phenotype"): ["is a phenotype of"],
    ("disease", "disease_phenotype"): ["has phenotype"],
}
# verbs whose object is written without its type word ("has phenotype fever")
NO_TYPE_WORD = {"has side effect", "has phenotype"}


def _art(t):
    return "an " + t if t[0] in "aeiou" else "a " + t


def render(answer_type, fams, types, source, rng):
    """'Name a T that v_h a B_{h-1} ... that v_1 <type> SOURCE.' for hops (fams, types) from the source.
    types[k] = type reached by hop k (types[-1] = answer type); fams[k] = family of hop k."""
    h = len(fams)
    parts = ["Name %s" % _art(answer_type)]
    for k in range(h - 1, -1, -1):              # from the answer side back to the source
        x = types[k]
        verb = rng.choice(CLAUSES[(x, fams[k])])
        if k == 0:
            stype = FAMILY_TYPES[fams[0]][0] if FAMILY_TYPES[fams[0]][1] == x else FAMILY_TYPES[fams[0]][1]
            obj = source if verb in NO_TYPE_WORD else "%s %s" % (stype, source)
            parts.append("that %s %s" % (verb, obj))
        elif verb in NO_TYPE_WORD:              # "a drug that has a side effect that is ..."
            parts.append("that %s" % verb.replace("has ", "has a ", 1))
        else:
            parts.append("that %s %s" % (verb, _art(types[k - 1])))
    return " ".join(parts) + "."


def signatures_3hop():
    """(source type, [f1, f2, f3], [t1, t2, t3]) for BioHopR's families, no family twice in a row."""
    out = []
    for f1 in BIOHOPR_FAMILIES:
        for s in FAMILY_TYPES[f1]:
            t1 = [x for x in FAMILY_TYPES[f1] if x != s][0]
            for f2 in BIOHOPR_FAMILIES:
                if f2 == f1 or t1 not in FAMILY_TYPES[f2]:
                    continue
                t2 = [x for x in FAMILY_TYPES[f2] if x != t1][0]
                for f3 in BIOHOPR_FAMILIES:
                    if f3 == f2 or t2 not in FAMILY_TYPES[f3]:
                        continue
                    t3 = [x for x in FAMILY_TYPES[f3] if x != t2][0]
                    out.append((s, [f1, f2, f3], [t1, t2, t3]))
    return out


def _usable_name(nm):
    return len(nm) >= 4 and nm.lower().strip() not in TYPE_WORDS and "|" not in nm


def gen_biohopr3(G, per_sig=400, max_gold=150, max_second=3, seed=0, verbose=True):
    """Chains source -> b1 -> {b2} -> answers with a unique first hop and 1..max_second second-hop
    bridges; the answers are the union of the path endpoints (path semantics, as BioHopR)."""
    rng = random.Random(seed)
    tid = {t: i for i, t in enumerate(G.type_names)}
    chains, stats = [], collections.Counter()
    for s_type, fams, types in signatures_3hop():
        if s_type not in tid:
            continue
        cand = np.nonzero(G.node_type == tid[s_type])[0].tolist()
        rng.shuffle(cand)
        got = 0
        for s in cand:
            if got >= per_sig:
                break
            if not _usable_name(G.names[s]):
                continue
            n1 = _fam_nbrs(G, s, fams[0], types[0])
            if len(n1) != 1:
                continue
            b1 = int(n1[0])
            if not _usable_name(G.names[b1]):
                continue
            n2 = [u for u in _fam_nbrs(G, b1, fams[1], types[1]).tolist() if u != s]
            if not 1 <= len(n2) <= max_second:
                continue
            ends = set()
            for b2 in n2:
                ends.update(_fam_nbrs(G, b2, fams[2], types[2]).tolist())
            if s in ends:
                stats["source among the answers"] += 1
                continue
            ans = sorted(ends - {b1} - set(n2))
            if not 1 <= len(ans) <= max_gold:
                stats["gold size out of range"] += 1
                continue
            single = len(n2) == 1 and _usable_name(G.names[n2[0]])
            chains.append(dict(sig_key="%s:%s" % (s_type, ">".join(fams)), s=int(s), b1=b1, b2=[int(u) for u in n2],
                               fams=fams, types=types, s_type=s_type, gold=sorted(G.names[u] for u in ans),
                               nest1=bool(single)))
            got += 1
        stats["sig %s:%s" % (s_type, ">".join(fams))] = got
        if verbose:
            print("  %-64s %4d chains" % (s_type + ": " + " > ".join(fams), got))
    return chains, stats


def biohopr3_items(G, chains, seed=0, frac=(0.7, 0.1, 0.2)):
    """Depth-3 question per chain, plus the depth-2 question from bridge 1 (same answers) and,
    when the second hop is unique, the depth-1 question from bridge 2. Chains are split with no
    source entity shared between splits."""
    rng = random.Random(seed + 1)
    srcs = sorted({c["s"] for c in chains})
    rng.shuffle(srcs)
    n = len(srcs)
    cut1, cut2 = int(frac[0] * n), int((frac[0] + frac[1]) * n)
    split_of = {s: ("train" if i < cut1 else "dev" if i < cut2 else "test") for i, s in enumerate(srcs)}
    out = {"train": [], "dev": [], "test": []}
    for k, c in enumerate(sorted(chains, key=lambda c: (c["sig_key"], c["s"]))):
        split = split_of[c["s"]]
        gid = "b3-%s-%d" % (split, k)
        names = [G.names[c["s"]], G.names[c["b1"]], G.names[c["b2"][0]]]
        stypes = [c["s_type"], c["types"][0], c["types"][1]]
        for depth in ((3, 2, 1) if c["nest1"] else (3, 2)):
            start = 3 - depth
            fams, types = c["fams"][start:], c["types"][start:]
            q = render(types[-1], fams, types, names[start], rng)
            chain = names[start + 1:] if depth > 1 else []
            if depth == 3:
                chain = [names[1]] + [G.names[u] for u in c["b2"]]
            elif depth == 2:
                chain = [G.names[u] for u in c["b2"]]
            out[split].append(dict(
                id="%s-d%d" % (gid, depth), dataset="biohopr3", split=split, depth=depth, question=q,
                source=names[start], source_type=stypes[start], gold=c["gold"],
                sig=[[f, t] for f, t in zip(fams, types)], chain=chain, group=gid,
                template="%s:%s" % (stypes[start], ">".join(fams))))
    return out


# ---------------------------------------------------------------- MetaQA
METAQA_RELS = ["directed_by", "written_by", "starred_actors", "release_year", "in_language", "has_tags", "has_genre",
               "has_imdb_votes", "has_imdb_rating"]
ROLE = {"movie": ("movie", None), "actor": ("person", "starred_actors"), "director": ("person", "directed_by"),
        "writer": ("person", "written_by"), "year": ("year", "release_year"), "genre": ("genre", "has_genre"),
        "language": ("language", "in_language"), "tag": ("tag", "has_tags"), "tags": ("tag", "has_tags"),
        "imdbrating": ("rating", "has_imdb_rating"), "imdbvotes": ("votes", "has_imdb_votes"),
        "rating": ("rating", "has_imdb_rating"), "votes": ("votes", "has_imdb_votes")}
OBJ_TYPE = {"directed_by": "person", "written_by": "person", "starred_actors": "person", "release_year": "year",
            "in_language": "language", "has_tags": "tag", "has_genre": "genre", "has_imdb_votes": "votes",
            "has_imdb_rating": "rating"}


def qtype_sig(qtype):
    """'actor_to_movie_to_director' -> [[starred_actors, movie], [directed_by, person]]; None if unknown."""
    roles = qtype.strip().split("_to_")
    sig = []
    for a, b in zip(roles[:-1], roles[1:]):
        ra, rb = ROLE.get(a), ROLE.get(b)
        if ra is None or rb is None:
            return None
        if a == "movie":
            rel, t = rb[1], rb[0]
        elif b == "movie":
            rel, t = ra[1], "movie"
        else:
            return None
        if rel is None:
            return None
        sig.append([rel, t])
    return sig


def read_metaqa_kb(path):
    triples = []
    rels = set(METAQA_RELS)
    with open(path, encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\n").split("|")
            if len(p) < 3:
                continue
            j = next((k for k in range(1, len(p) - 1) if p[k] in rels), None)
            if j is None:
                continue
            triples.append(("|".join(p[:j]).strip(), p[j], "|".join(p[j + 1:]).strip()))
    return triples


def metaqa_graph(kb_path):
    """TypedGraph of the MetaQA KB; a node's type joins its roles, e.g. 'person|tag'."""
    from adaptive.graph import TypedGraph
    triples = read_metaqa_kb(kb_path)
    roles = collections.defaultdict(set)
    for s, r, o in triples:
        roles[s].add("movie")
        roles[o].add(OBJ_TYPE[r])
    ids = sorted(roles)
    pos = {k: i for i, k in enumerate(ids)}
    types = ["|".join(sorted(roles[k])) for k in ids]
    src = [pos[s] for s, _, _ in triples]
    dst = [pos[o] for _, _, o in triples]
    rel = [r for _, r, _ in triples]
    return TypedGraph.from_edges(ids, ids, types, src, dst, rel, both_directions=True)


def metaqa_items(root, kind="vanilla"):
    """kind: vanilla (template questions) or ntm (the same questions paraphrased by MetaQA's
    neural translation model; their answers and qtypes are the vanilla ones, line by line)."""
    out = {"train": [], "dev": [], "test": []}
    stats = collections.Counter()
    for h in (1, 2, 3):
        for split in ("train", "dev", "test"):
            qa = os.path.join(root, "%d-hop" % h, kind, "qa_%s.txt" % split)
            qt = os.path.join(root, "%d-hop" % h, "qa_%s_qtype.txt" % split)
            if not os.path.exists(qa):
                stats["missing %s" % qa] += 1
                continue
            with open(qa, encoding="utf-8") as f:
                lines = [l.rstrip("\n") for l in f if l.strip()]
            qtypes = []
            if os.path.exists(qt):
                with open(qt, encoding="utf-8") as f:
                    qtypes = [l.strip() for l in f if l.strip()]
            else:
                stats["missing %s" % qt] += 1
            if qtypes and len(qtypes) != len(lines):
                stats["qtype lines != questions: %s" % qt] += 1
            for i, line in enumerate(lines):
                q, _, ans = line.partition("\t")
                m = re.search(r"\[([^\]]+)\]", q)
                src = m.group(1) if m else ""
                qtype = qtypes[i] if i < len(qtypes) else ""
                sig = qtype_sig(qtype) if qtype else None
                if sig is not None and len(sig) != h:
                    stats["qtype length != hops"] += 1
                    sig = None
                out[split].append(dict(
                    id="mq%d-%s-%d" % (h, split, i), dataset="metaqa" if kind == "vanilla" else "metaqa_" + kind,
                    split=split, depth=h, question=q.strip(),
                    source=src, source_type="", gold=[a.strip() for a in ans.split("|") if a.strip()], sig=sig,
                    chain=[], group="mq%d-%s-%d" % (h, split, i), template=qtype))
                stats["%d-hop %s" % (h, split)] += 1
    return out, dict(stats)


# ---------------------------------------------------------------- cli
def _graph(path):
    from adaptive.graph import TypedGraph
    if not path or not os.path.exists(path):
        raise SystemExit("!!! typed graph not found: %s (make it with adaptive/make_graph.py)" % path)
    return TypedGraph.load(path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd")
    b = sub.add_parser("biohopr")
    b.add_argument("--splits", required=True)
    b.add_argument("--graph", required=True)
    b.add_argument("--out", default="s3data")
    b.add_argument("--phrasing", choices=["single", "multi"], default="single")
    g = sub.add_parser("biohopr3")
    g.add_argument("--graph", required=True)
    g.add_argument("--out", default="s3data")
    g.add_argument("--per-sig", type=int, default=400)
    g.add_argument("--max-gold", type=int, default=150)
    g.add_argument("--max-second", type=int, default=3, help="most second-hop bridges per chain")
    g.add_argument("--seed", type=int, default=0)
    m = sub.add_parser("metaqa")
    m.add_argument("--root", required=True, help="the MetaQA folder (kb.txt, 1-hop/, 2-hop/, 3-hop/)")
    m.add_argument("--out", default="s3data")
    m.add_argument("--graph-out", help="also write the MetaQA typed graph here (.npz)")
    m.add_argument("--kind", choices=["vanilla", "ntm"], default="vanilla")
    a = ap.parse_args(argv)
    if a.cmd == "biohopr":
        out, st = build_biohopr(a.splits, _graph(a.graph), a.phrasing)
        name = "biohopr" if a.phrasing == "single" else "biohopr_multi"
    elif a.cmd == "biohopr3":
        G = _graph(a.graph)
        chains, st = gen_biohopr3(G, a.per_sig, a.max_gold, a.max_second, a.seed)
        out = biohopr3_items(G, chains, a.seed)
        name = "biohopr3"
    elif a.cmd == "metaqa":
        out, st = metaqa_items(os.path.expanduser(a.root), a.kind)
        name = "metaqa" if a.kind == "vanilla" else "metaqa_" + a.kind
        bad = sorted(k for k in st if k.startswith("qtype lines") or (k.startswith("missing") and (
            a.kind == "vanilla" or "_qtype" in k or "qa_test" in k)))
        if bad:
            raise SystemExit("!!! MetaQA files missing or misaligned (nothing written):\n  " + "\n  ".join(bad))
        if a.graph_out:
            metaqa_graph(os.path.join(os.path.expanduser(a.root), "kb.txt")).save(a.graph_out)
            print("written: %s" % a.graph_out)
    else:
        ap.print_help()
        return
    allit = []
    for split, items in out.items():
        write_jsonl(items, os.path.join(a.out, name, split + ".jsonl"))
        allit += items
    info = dict(counts=summary(allit), stats=st)
    with open(os.path.join(a.out, name, "build_info.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(json.dumps(info, indent=1))
    print("written: %s" % os.path.join(a.out, name))


if __name__ == "__main__":
    main()
