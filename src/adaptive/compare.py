#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Paired comparison of two Study 3 runs on the same questions (CPU).

Per question F1 at a chosen cut-off for run A and run B, matched by (dataset, item id); paired bootstrap
of the macro- and micro-F1 difference per dataset, per depth and overall.

  python3 adaptive/compare.py --a runs/eval/s3/records_test.json --cut-a adaptive:runs/kmodel/kmodel.json \
      --b runs/eval/braced/records_test.json --cut-b K25 --out runs/compare/s3_vs_braced.json
Cuts: K<n> (fixed), all (whole list), adaptive:<kmodel.json>.
"""
import argparse
import collections
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from common import metrics as M        # noqa: E402
from adaptive import kselect as KS     # noqa: E402


def cutter(spec):
    if spec == "all":
        return lambda rec: len(rec["ranked"])
    if spec.startswith("K"):
        k = int(spec[1:])
        return lambda rec: k
    if spec.startswith("adaptive:"):
        m = KS.KModel.load(spec.split(":", 1)[1])
        return lambda rec: m.cut(rec)[0]
    raise SystemExit("!!! unknown cut %r" % spec)


def rows_of(path, spec):
    with open(path) as f:
        recs = json.load(f)
    fn = cutter(spec)
    out = {}
    for r in recs:
        n = KS.norm_record(r)
        h, g = KS.hits_of(n)
        out[(r.get("dataset"), r.get("id", r.get("question")))] = (r, KS.f1_at(h, g, fn(n)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--cut-a", default="all")
    ap.add_argument("--cut-b", default="K25")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--out")
    x = ap.parse_args(argv)
    A, B = rows_of(x.a, x.cut_a), rows_of(x.b, x.cut_b)
    ids = [i for i in A if i in B]
    if not ids:
        raise SystemExit("!!! no common question ids")
    groups = collections.defaultdict(list)
    for i in ids:
        r = A[i][0]
        ds, d = r.get("dataset", "?"), r.get("depth", 0)
        sub = "%s/%s" % (ds, r["qtype"]) if r.get("qtype") else "%s/d%d" % (ds, d)   # operation sets: question type
        for key in ("all", ds, sub):
            groups[key].append(i)
    res = {}
    print("%-16s %6s %9s %9s %10s %22s %8s" % ("group", "n", "A macro", "B macro", "diff", "95% CI", "p"))
    for key in sorted(groups, key=lambda k: (k != "all", k)):
        ii = groups[key]
        ra, rb = [A[i][1] for i in ii], [B[i][1] for i in ii]
        d = M.paired_bootstrap(ra, rb, B=x.boot)
        sa, sb = M.summarize(ra), M.summarize(rb)
        res[key] = dict(n=len(ii), a=sa, b=sb, diff=d)
        print("%-16s %6d %9.4f %9.4f %+10.4f   [%+.4f, %+.4f] %8.4f" % (key, len(ii), sa["macro_f1"], sb["macro_f1"],
                                                                  d["d_macro"], d["d_macro_ci"][0], d["d_macro_ci"][1],
                                                                  d["p_macro"]))
    print("only in A: %d, only in B: %d" % (len(A) - len(ids), len(B) - len(ids)))
    if x.out:
        os.makedirs(os.path.dirname(os.path.abspath(x.out)), exist_ok=True)
        with open(x.out, "w") as f:
            json.dump(dict(a=x.a, b=x.b, cut_a=x.cut_a, cut_b=x.cut_b, groups=res), f, indent=1)
        print("written: %s" % x.out)


if __name__ == "__main__":
    main()
