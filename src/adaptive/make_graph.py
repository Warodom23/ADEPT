#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the typed PrimeKG graph (.npz) for Study 3 from the files BRACED uses, and check it.

The graph is made from DedupKG (primekg_dedup.py with entity_lookups.pkl and relation_index.pkl),
so canonical ids, merged duplicates and edge directions are BRACED's. The check runs BRACED's
own two-hop bridge-vote traversal (DedupKG.get_neighbors, as in common/braced_env.py) and the
Study 3 executor on BioHopR questions with the gold source as the seed, and requires identical
ranked lists and votes.

  python3 adaptive/make_graph.py --config ~/braced_lab/lab_config.json --out ~/braced_lab/cache/typed_graph.npz
  python3 adaptive/make_graph.py --lookups .../entity_lookups.pkl --relations .../relation_index.pkl \
      --dedup .../primekg_dedup.py --splits .../biohopr_splits.pkl --out cache/typed_graph.npz
"""
import argparse
import importlib.util
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from adaptive.graph import TypedGraph            # noqa: E402
from adaptive.executor import braced_two_hop     # noqa: E402
from common import biohopr as BH                 # noqa: E402


def load_dedup(path):
    spec = importlib.util.spec_from_file_location("primekg_dedup", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.DedupKG


def check(kg, G, splits_path, n):
    """Identical BRACED two-hop ranking on n test questions (gold source as seed, metadata types)."""
    spl, _, _ = BH.load_splits(splits_path)
    pos = {}
    for i, nm in enumerate(G.names):
        pos.setdefault(nm.lower().strip(), i)

    def typed_neighbors(eid, ttype):
        return list(kg.get_neighbors(eid, top_k=None, target_type=(ttype or None)))
    same = diff = 0
    for ex in spl["test"][:n]:
        sid = kg.lookup(ex["source"])
        if sid is None:
            continue
        hop1 = set()
        hop1 |= set(typed_neighbors(sid, ex["bridge_type"]))
        votes = {}
        for b in sorted(hop1, key=str):
            for u in typed_neighbors(b, ex["target_type"]):
                votes[u] = votes.get(u, 0) + 1
        ref = [u for u, _ in sorted(votes.items(), key=lambda kv: (-kv[1], str(kv[0])))]
        h1, ranked, v = braced_two_hop(G, [G.node(sid)], ex["bridge_type"], ex["target_type"])
        got = [G.ids[u] for u in ranked]
        if got == [str(x) for x in ref] and [int(x) for x in v] == [votes[u] for u in ref] and len(h1) == len(hop1):
            same += 1
        else:
            diff += 1
    return same, diff


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", help="lab_config.json of the BRACED lab folder (gives the paths below)")
    ap.add_argument("--lookups")
    ap.add_argument("--relations")
    ap.add_argument("--dedup", help="primekg_dedup.py")
    ap.add_argument("--splits", help="biohopr_splits.pkl (for the check)")
    ap.add_argument("--check", type=int, default=300, help="test questions compared with BRACED (0 = none)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.config:
        sys.path.insert(0, os.path.join(ROOT, "lab"))
        import labcfg
        cfg = labcfg.load(a.config)
        a.lookups = a.lookups or cfg["lookups"]
        a.relations = a.relations or cfg["relations"]
        a.dedup = a.dedup or cfg["primekg_dedup"]
        a.splits = a.splits or cfg["splits"]
    for k in ("lookups", "relations", "dedup"):
        if not getattr(a, k) or not os.path.exists(getattr(a, k)):
            raise SystemExit("!!! --%s not found: %s" % (k, getattr(a, k)))
    t0 = time.time()
    DedupKG = load_dedup(a.dedup)
    kg = DedupKG.load(a.lookups, a.relations, verbose=False)
    print("DedupKG loaded (%.0fs)" % (time.time() - t0))
    G = TypedGraph.from_dedupkg(kg)
    G.save(a.out)
    print("written: %s (%.0f MB, %.0fs)" % (a.out, os.path.getsize(a.out) / 2 ** 20, time.time() - t0))
    info = dict(nodes=G.n, edges=int(len(G.nbr)), relations=G.rel_names, types=G.type_names,
                lookups=os.path.abspath(a.lookups), relations_file=os.path.abspath(a.relations))
    if a.check and a.splits and os.path.exists(a.splits):
        same, diff = check(kg, TypedGraph.load(a.out), a.splits, a.check)
        info["braced_check"] = dict(identical=same, different=diff)
        print("check against BRACED's traversal: %d identical, %d different" % (same, diff))
        if diff:
            print("!!! the typed graph does not reproduce BRACED's ranking; do not use it")
    with open(a.out + ".info.json", "w") as f:
        json.dump(info, f, indent=1)
    if info.get("braced_check", {}).get("different"):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
