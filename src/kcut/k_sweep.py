#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Per-question cut-off labels for the adaptive-K module of Study 3 (CPU only).

Input: records_<split>.json from ablation/eval_variant.py (ranked candidates + gold per
question). For every question the script scores the first K candidates for each K in the
grid and stores the F1-optimal K, which is the label a K predictor learns. Label = the
smallest K that reaches the question's best F1; NOT the gold-set size (Part 1 showed that
setting K to the gold-set size scores below the best fixed K).

Also reports the best single K on this split (micro and macro) and how the optimal K
varies with gold-set size, candidate-pool size and template, i.e. which features a K
predictor could use at inference (pool size and template are observable; gold size is not).

Usage
  python3 kcut/k_sweep.py --records eval/braced_main/records_train.json --out kcut_out/train
  python3 kcut/k_sweep.py --records eval/braced_main/records_dev.json --out kcut_out/dev
"""
import argparse
import collections
import csv
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common import biohopr as BH       # noqa: E402
from common import metrics as M        # noqa: E402
from common import vizstyle as V       # noqa: E402
from common.report import Report, dump_json  # noqa: E402

DEFAULT_GRID = [1, 2, 3, 5, 8, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100, 150, 200, 300, 500, 1000, 2000, 5000]
GOLD_BANDS = [("<= 5", 1, 5), ("6-15", 6, 15), ("16-50", 16, 50), ("> 50", 51, 10 ** 9)]
POOL_BANDS = [("1-25", 1, 25), ("26-100", 26, 100), ("101-500", 101, 500), ("501-1500", 501, 1500),
              ("> 1500", 1501, 10 ** 9)]


def curve(ranked, gold, grid):
    G = M.norm_set(gold)
    hits = np.cumsum([1 if str(x).lower().strip() in G else 0 for x in ranked]) if ranked else np.array([0])
    n = len(ranked)
    out = []
    for k in grid:
        kk = min(k, n)
        tp = int(hits[kk - 1]) if kk > 0 else 0
        fp, fn = kk - tp, len(G) - tp
        out.append((tp, fp, fn, 0.0 if tp == 0 else 2.0 * tp / (2 * tp + fp + fn)))
    return out


def band(v, bands):
    for name, lo, hi in bands:
        if lo <= v <= hi:
            return name
    return "0"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--records", required=True)
    ap.add_argument("--grid", help="comma-separated K values (default: 1..5000, 22 points)")
    ap.add_argument("--out", default="kcut_out")
    a = ap.parse_args(argv)
    grid = [int(x) for x in a.grid.split(",")] if a.grid else DEFAULT_GRID
    with open(a.records) as f:
        recs = json.load(f)
    out = os.path.abspath(a.out)
    tp = np.zeros((len(recs), len(grid)))
    fp, fn, f1 = np.zeros_like(tp), np.zeros_like(tp), np.zeros_like(tp)
    labels = []
    for i, r in enumerate(recs):
        c = curve(r["ranked"], r["gold"], grid)
        for j, (a_, b_, c_, d_) in enumerate(c):
            tp[i, j], fp[i, j], fn[i, j], f1[i, j] = a_, b_, c_, d_
        best = f1[i].max()
        jbest = int(np.argmax(f1[i] >= best - 1e-12))
        tid, _ = BH.parse_question(r["question"])
        labels.append(dict(idx=r.get("idx", i), template_id=tid, n_gold=len(M.norm_set(r["gold"])),
                           n_pool=r.get("n_hop2", len(r["ranked"])), n_bridges=r.get("n_hop1"),
                           best_k=grid[jbest], best_f1=float(best),
                           f1_at_25=float(f1[i][grid.index(25)]) if 25 in grid else None))
    micro = 2 * tp.sum(0) / np.maximum(2 * tp.sum(0) + fp.sum(0) + fn.sum(0), 1e-12)
    macro = f1.mean(0)
    oracle = float(np.mean([l["best_f1"] for l in labels]))
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "k_labels.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(labels[0].keys()))
        w.writeheader()
        w.writerows(labels)
    rep = Report("Cut-off sweep and per-question K labels",
                 "%s; %d questions; grid of %d cut-offs." % (a.records, len(recs), len(grid)))
    rep.h2("Best single cut-off on this split")
    rep.table(["K", "micro-F1", "macro-F1"], [[k, "%.4f" % mi, "%.4f" % ma] for k, mi, ma in zip(grid, micro, macro)],
              "F1 at each cut-off", os.path.join(out, "f1_by_k.csv"))
    rep.bullets(["best micro-F1 %.4f at K = %d" % (micro.max(), grid[int(micro.argmax())]),
                 "best macro-F1 %.4f at K = %d" % (macro.max(), grid[int(macro.argmax())]),
                 "per-question oracle (each question at its own best K): macro-F1 %.4f — the ceiling an "
                 "adaptive K could reach with this ranking" % oracle])
    rows = []
    for title, key, bands in (("gold-set size (not observable)", "n_gold", GOLD_BANDS),
                              ("candidate pool |N2| (observable)", "n_pool", POOL_BANDS)):
        groups = collections.defaultdict(list)
        for l in labels:
            groups[band(l[key], bands)].append(l)
        for name, _, _ in bands:
            g = groups.get(name, [])
            if g:
                rows.append([title, name, len(g), "%g" % np.median([l["best_k"] for l in g]),
                             "%.3f" % np.mean([l["best_f1"] for l in g]),
                             "%.3f" % np.mean([l["f1_at_25"] for l in g]) if g[0]["f1_at_25"] is not None else "-"])
    groups = collections.defaultdict(list)
    for l in labels:
        groups[l["template_id"]].append(l)
    for t in sorted(groups, key=lambda x: str(x)):
        g = groups[t]
        rows.append(["template (observable)", t, len(g), "%g" % np.median([l["best_k"] for l in g]),
                     "%.3f" % np.mean([l["best_f1"] for l in g]),
                     "%.3f" % np.mean([l["f1_at_25"] for l in g]) if g[0]["f1_at_25"] is not None else "-"])
    rep.h2("How the optimal cut-off varies")
    rep.table(["grouped by", "group", "questions", "median best K", "mean best F1", "mean F1 at K=25"], rows,
              "Median F1-optimal K per group", os.path.join(out, "best_k_by_group.csv"))
    f, ax = V.fig(6.6, 3.6)
    ax.plot(grid, micro, color=V.CAT[0], label="micro-F1")
    ax.plot(grid, macro, color=V.CAT[1], label="macro-F1")
    ax.axhline(oracle, color=V.AXIS, linewidth=1)
    ax.text(grid[0], oracle, " per-question oracle %.3f" % oracle, va="bottom", fontsize=8, color=V.MUTED)
    ax.set_xscale("log")
    ax.set_xlabel("cut-off K (log)")
    ax.set_ylabel("F1")
    V.tidy(ax, grid="both")
    ax.legend(loc="lower right")
    V.subtitle(ax, "F1 against the cut-off", os.path.basename(a.records))
    rep.figure(V.save(f, os.path.join(out, "figures"), "fig_f1_vs_k"), "Micro- and macro-F1 against K.")
    dump_json(dict(grid=grid, micro=micro.tolist(), macro=macro.tolist(), oracle_macro=oracle),
              os.path.join(out, "summary.json"))
    print("written:", rep.write(out))


if __name__ == "__main__":
    main()
