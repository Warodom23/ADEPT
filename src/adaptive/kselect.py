#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Adaptive retrieval cut-off K for vote-ranked candidate lists (Study 3; CPU, numpy only).

For every question the executor returns candidates ranked by votes. Instead of one fixed K
(BRACED: K = 25) this module estimates, for each candidate, the probability that it is a gold
answer, from features that exist at inference time (its rank and vote, the vote profile of the
list, the pool size, the number of bridges, the plan's depth and answer type). It then keeps
the prefix whose expected F1 is highest:

    E[F1@K] ~= 2 * sum_{i<=K} p_i / (K + sum_i p_i + m),   m = beta * sum_i p_i

m is the expected number of gold answers outside the pool (estimated on the training split).
A question with an empty list gets K = 0.

Baselines computed with the same records: fixed K (25 and the best K on train), K looked up by
pool-size band (learned on train), a relative vote threshold (keep votes >= tau * max vote,
tau learned on train), the whole pool, and the per-question oracle.

Records: records_<split>.json from ablation/eval_variant.py (BRACED format: ranked, votes,
n_hop1, n_hop2, gold) or from adaptive/run_adaptive.py (Study 3 format: ranked, score,
layer_sizes, hops, depth, gold).

  python3 adaptive/kselect.py fit  --train eval/braced_main/records_train.json \
          --dev eval/braced_main/records_dev.json --out kmodel
  python3 adaptive/kselect.py eval --model kmodel/kmodel.json \
          --records eval/braced_main/records_test.json --out kmodel/test
"""
import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from common import biohopr as BH          # noqa: E402
from common import metrics as M           # noqa: E402

KMAX = 1000                                # longest prefix considered (and trained on)
FIXED_GRID = [1, 2, 3, 5, 8, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100, 150, 200, 300, 500, 1000]
TAU_GRID = [0.0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 1.0]
POOL_EDGES = [0, 5, 10, 25, 50, 100, 200, 500, 1000, 10 ** 9]
TYPES = ["disease", "drug", "gene/protein", "effect/phenotype"]


# ---------------------------------------------------------------- records
def load_records(path):
    with open(path) as f:
        recs = json.load(f)
    return [norm_record(r) for r in recs]


def norm_record(r):
    """Common view of a BRACED or Study 3 record."""
    ranked = list(r.get("ranked") or [])
    score = r.get("score")
    if score is None:
        score = r.get("votes")
    if score is None or len(score) < len(ranked):
        score = [1.0] * len(ranked)
    score = [float(x) for x in score[:len(ranked)]]
    if r.get("layer_sizes"):
        sizes = [int(x) for x in r["layer_sizes"]]
    else:
        sizes = [len(r.get("seeds") or []), int(r.get("n_hop1") or 0), int(r.get("n_hop2") or len(ranked))]
    hops = r.get("hops")
    if hops is not None:                       # Study 3 record: everything from the plan, nothing from gold
        ttype = (hops[-1].get("target_type") or "") if hops else ""
        rel_aware = bool(hops[-1].get("relations")) if hops else False
        depth = int(r["depth_pred"]) if r.get("depth_pred") is not None else len(hops)
    else:
        tid, _ = BH.parse_question(r.get("question", ""))
        ttype = BH.TEMPLATE_INFO[tid]["T"] if tid else ""
        rel_aware = False
        depth = int(r.get("depth") or 2)
    return dict(idx=r.get("idx"), question=r.get("question", ""), gold=list(r.get("gold") or []),
                ranked=ranked, score=score, sizes=sizes, pool=max(sizes[-1] if sizes else 0, len(ranked)),
                prev=sizes[-2] if len(sizes) >= 2 else 0, depth=depth, ttype=ttype, rel_aware=rel_aware)


def hits_of(rec):
    G = M.norm_set(rec["gold"])
    return np.array([1.0 if str(x).lower().strip() in G else 0.0 for x in rec["ranked"]]), len(G)


def f1_at(hits, n_gold, k):
    k = min(int(k), len(hits))
    tp = float(hits[:k].sum()) if k > 0 else 0.0
    fp, fn = k - tp, n_gold - tp
    return dict(tp=tp, fp=fp, fn=fn, n_pred=k, n_gold=n_gold, p=tp / k if k else 0.0,
                r=tp / n_gold if n_gold else 0.0, f1=0.0 if tp == 0 else 2.0 * tp / (2 * tp + fp + fn))


def f1_curve(hits, n_gold, kmax=KMAX):
    """F1 for K = 1..min(len, kmax)."""
    n = min(len(hits), kmax)
    if n == 0:
        return np.zeros(0)
    tp = np.cumsum(hits[:n])
    k = np.arange(1, n + 1)
    return np.where(tp > 0, 2 * tp / (k + n_gold), 0.0)


# ---------------------------------------------------------------- features
QFEATS = ["log_pool", "log_prev", "single_prev", "log_vmax", "log_levels", "top_share", "depth1", "depth3",
          "rel_aware"] + ["type_" + t for t in TYPES]
CFEATS = ["v_rel", "log_v", "is_top", "level0", "level1", "log_rank", "rank_frac", "gt_frac", "ge_frac", "log_ge",
          "level_frac"]
INTER = [("v_rel", "log_pool"), ("log_rank", "log_pool"), ("is_top", "single_prev"), ("log_rank", "single_prev"),
         ("rank_frac", "single_prev"), ("v_rel", "log_prev"), ("is_top", "log_pool"), ("log_ge", "log_pool"),
         ("gt_frac", "log_prev"), ("log_rank", "log_vmax")] + \
        [("log_rank", "type_" + t) for t in TYPES] + [("v_rel", "type_" + t) for t in TYPES] + \
        [("log_rank", "depth1"), ("log_rank", "depth3"), ("v_rel", "depth3"), ("log_rank", "rel_aware")]
FEATURES = QFEATS + CFEATS + ["%s*%s" % ab for ab in INTER]


def features(rec, kmax=KMAX):
    """Feature matrix (n x len(FEATURES)) for the first min(len, kmax) candidates."""
    n = min(len(rec["ranked"]), kmax)
    if n == 0:
        return np.zeros((0, len(FEATURES)))
    v = np.asarray(rec["score"][:n], dtype=float)
    full = np.asarray(rec["score"], dtype=float)
    pool = float(max(rec["pool"], 1))
    vmax = float(full[0]) if len(full) else 1.0
    neg = -full
    gt = np.searchsorted(neg, -v, side="left").astype(float)
    ge = np.searchsorted(neg, -v, side="right").astype(float)
    levels = np.unique(neg)
    lev = np.searchsorted(levels, -v).astype(float)
    q = dict(log_pool=math.log1p(pool), log_prev=math.log1p(rec["prev"]), single_prev=float(rec["prev"] == 1),
             log_vmax=math.log1p(vmax), log_levels=math.log1p(len(levels)),
             top_share=float(np.sum(full == vmax)) / pool, depth1=float(rec["depth"] == 1),
             depth3=float(rec["depth"] >= 3), rel_aware=float(bool(rec["rel_aware"])))
    for t in TYPES:
        q["type_" + t] = float(rec["ttype"] == t)
    i = np.arange(n, dtype=float)
    c = dict(v_rel=v / max(vmax, 1e-9), log_v=np.log1p(v), is_top=(v == vmax).astype(float),
             level0=(lev == 0).astype(float), level1=(lev == 1).astype(float), log_rank=np.log1p(i),
             rank_frac=(i + 1) / pool, gt_frac=gt / pool, ge_frac=ge / pool, log_ge=np.log1p(ge),
             level_frac=lev / max(len(levels), 1))
    cols = []
    for name in FEATURES:
        if name in q:
            cols.append(np.full(n, q[name]))
        elif name in c:
            cols.append(c[name])
        else:
            a, b = name.split("*")
            va = q[a] if a in q else c[a]
            vb = q[b] if b in q else c[b]
            cols.append(np.asarray(va) * np.asarray(vb) * np.ones(n))
    return np.column_stack(cols)


# ---------------------------------------------------------------- logistic regression (Newton / IRLS)
class LogReg(object):
    def __init__(self, l2=1.0):
        self.l2 = float(l2)
        self.w = None
        self.mu = None
        self.sd = None

    def fit(self, X, y, sw=None, iters=25, tol=1e-6, verbose=False):
        self.mu = X.mean(0)
        self.sd = X.std(0)
        self.sd[self.sd < 1e-9] = 1.0
        Z = np.column_stack([np.ones(len(X)), (X - self.mu) / self.sd])
        sw = np.ones(len(X)) if sw is None else np.asarray(sw, float)
        sw = sw * (len(sw) / sw.sum())
        w = np.zeros(Z.shape[1])
        reg = np.full(Z.shape[1], self.l2)
        reg[0] = 0.0
        prev = None
        for it in range(iters):
            p = 1.0 / (1.0 + np.exp(-np.clip(Z @ w, -35, 35)))
            g = Z.T @ (sw * (p - y)) + reg * w
            H = (Z * (sw * p * (1 - p))[:, None]).T @ Z + np.diag(reg + 1e-8)
            step = np.linalg.solve(H, g)
            w -= step
            loss = -np.sum(sw * (y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))) / len(y)
            if verbose:
                print("  iter %d loss %.5f |step| %.2e" % (it, loss, np.abs(step).max()))
            if prev is not None and abs(prev - loss) < tol:
                break
            prev = loss
        self.w = w
        return self

    def predict(self, X):
        if len(X) == 0:
            return np.zeros(0)
        Z = np.column_stack([np.ones(len(X)), (X - self.mu) / self.sd])
        return 1.0 / (1.0 + np.exp(-np.clip(Z @ self.w, -35, 35)))

    def to_json(self):
        return dict(l2=self.l2, w=self.w.tolist(), mu=self.mu.tolist(), sd=self.sd.tolist())

    @classmethod
    def from_json(cls, d):
        m = cls(d["l2"])
        m.w, m.mu, m.sd = np.array(d["w"]), np.array(d["mu"]), np.array(d["sd"])
        return m


def expected_f1_cut(p, beta=0.0, min_k=1):
    """K maximising 2 * cumsum(p)_K / (K + sum(p) * (1 + beta))."""
    n = len(p)
    if n == 0:
        return 0, 0.0
    cs = np.cumsum(p)
    k = np.arange(1, n + 1)
    ef = 2 * cs / (k + cs[-1] * (1.0 + beta))
    j = int(np.argmax(ef[min_k - 1:])) + min_k - 1
    return j + 1, float(ef[j])


# ---------------------------------------------------------------- the model file
class KModel(object):
    def __init__(self, lr, beta, kmax=KMAX, info=None):
        self.lr, self.beta, self.kmax, self.info = lr, beta, kmax, info or {}

    def cut(self, rec):
        """(K, expected F1, probabilities) for one normalised record."""
        X = features(rec, self.kmax)
        p = self.lr.predict(X)
        k, ef = expected_f1_cut(p, self.beta)
        return k, ef, p

    def to_json(self):
        return dict(kind="adaptive_k_logreg", features=FEATURES, kmax=self.kmax, beta=self.beta,
                    lr=self.lr.to_json(), info=self.info)

    @classmethod
    def from_json(cls, d):
        if d.get("features") != FEATURES:
            raise SystemExit("!!! the model file was made with a different feature list; refit it")
        return cls(LogReg.from_json(d["lr"]), d["beta"], d.get("kmax", KMAX), d.get("info"))

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.to_json(), f, indent=1)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls.from_json(json.load(f))


# ---------------------------------------------------------------- training
def design(recs, kmax=KMAX, alpha=0.5):
    Xs, ys, ws = [], [], []
    for r in recs:
        X = features(r, kmax)
        if not len(X):
            continue
        h, _ = hits_of(r)
        Xs.append(X)
        ys.append(h[:len(X)])
        ws.append(np.full(len(X), 1.0 / len(X) ** alpha))
    return np.vstack(Xs), np.concatenate(ys), np.concatenate(ws)


def outside_ratio(recs):
    """Gold answers outside the (kmax-truncated) list per gold answer inside it."""
    inside = outside = 0.0
    for r in recs:
        h, g = hits_of(r)
        a = float(h[:KMAX].sum())
        inside += a
        outside += g - a
    return outside / max(inside, 1.0)


def eval_adaptive(model, recs):
    rows, ks = [], []
    for r in recs:
        h, g = hits_of(r)
        k, _, _ = model.cut(r)
        rows.append(f1_at(h, g, k))
        ks.append(k)
    return rows, ks


def learn_baselines(train):
    """Fixed K, pool-band K and relative vote threshold, all chosen on the training records."""
    H = [hits_of(r) for r in train]
    fixed = {}
    for k in FIXED_GRID:
        fixed[k] = float(np.mean([f1_at(h, g, k)["f1"] for h, g in H]))
    best_k = max(fixed, key=lambda k: (fixed[k], -k))
    bands = {}
    for lo, hi in zip(POOL_EDGES[:-1], POOL_EDGES[1:]):
        idx = [i for i, r in enumerate(train) if lo < r["pool"] <= hi]
        if not idx:
            bands["%d-%d" % (lo, hi)] = best_k
            continue
        sc = {k: np.mean([f1_at(H[i][0], H[i][1], k)["f1"] for i in idx]) for k in FIXED_GRID}
        bands["%d-%d" % (lo, hi)] = max(sc, key=lambda k: (sc[k], -k))
    taus = {}
    for t in TAU_GRID:
        taus[t] = float(np.mean([f1_at(h, g, tau_k(r, t))["f1"] for (h, g), r in zip(H, train)]))
    best_tau = max(taus, key=lambda t: (taus[t], t))
    return dict(fixed_curve=fixed, best_k=best_k, band_k=bands, tau_curve=taus, best_tau=best_tau)


def tau_k(rec, tau):
    s = rec["score"]
    if not s:
        return 0
    thr = tau * s[0]
    return int(np.sum(np.asarray(s) >= thr - 1e-12))


def band_k(rec, bands):
    for lo, hi in zip(POOL_EDGES[:-1], POOL_EDGES[1:]):
        if lo < rec["pool"] <= hi:
            return bands["%d-%d" % (lo, hi)]
    return 0


def all_methods(recs, model, base):
    """method -> (rows, ks) on the same records."""
    out = {}
    H = [hits_of(r) for r in recs]

    def run(fn):
        ks = [fn(r) for r in recs]
        return [f1_at(h, g, k) for (h, g), k in zip(H, ks)], ks
    out["fixed_K25"] = run(lambda r: 25)
    out["fixed_K%d_train" % base["best_k"]] = run(lambda r: base["best_k"])
    out["pool_band_K"] = run(lambda r: band_k(r, base["band_k"]))
    out["vote_tau%.2f" % base["best_tau"]] = run(lambda r: tau_k(r, base["best_tau"]))
    out["top_vote_level"] = run(lambda r: tau_k(r, 1.0))
    out["whole_pool"] = run(lambda r: len(r["ranked"]))
    if model is not None:
        out["adaptive_expected_f1"] = eval_adaptive(model, recs)
    orc = []
    for (h, g), r in zip(H, recs):
        c = f1_curve(h, g, len(h))
        orc.append(int(np.argmax(c)) + 1 if len(c) else 0)
    out["oracle_K"] = ([f1_at(h, g, k) for (h, g), k in zip(H, orc)], orc)
    out["gold_size_K"] = run(lambda r: len(M.norm_set(r["gold"])))
    return out


def table(methods):
    rows = []
    for name, (rr, ks) in methods.items():
        s = M.summarize(rr)
        rows.append(dict(method=name, macro_f1=s["macro_f1"], micro_f1=s["micro_f1"], macro_p=s["macro_p"],
                         macro_r=s["macro_r"], mean_k=float(np.mean(ks)) if ks else 0.0,
                         median_k=float(np.median(ks)) if ks else 0.0, empty=s["empty"], n=s["n"]))
    return rows


def print_table(rows, title):
    print("\n%s" % title)
    print("%-26s %8s %8s %8s %8s %8s %8s" % ("method", "macroF1", "microF1", "macroP", "macroR", "meanK", "medK"))
    for r in rows:
        print("%-26s %8.4f %8.4f %8.4f %8.4f %8.1f %8.1f" % (r["method"], r["macro_f1"], r["micro_f1"], r["macro_p"],
                                                          r["macro_r"], r["mean_k"], r["median_k"]))


def write_outputs(out, rows, methods, recs, extra=None):
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "kcut_table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    names = list(methods)
    with open(os.path.join(out, "kcut_per_question.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idx", "pool", "depth", "type"] + ["K_" + n for n in names] + ["F1_" + n for n in names])
        for i, r in enumerate(recs):
            w.writerow([r["idx"], r["pool"], r["depth"], r["ttype"]] + [methods[n][1][i] for n in names] +
                       ["%.4f" % methods[n][0][i]["f1"] for n in names])
    summ = dict(table=rows, created=time.strftime("%Y-%m-%d %H:%M"))
    if extra:
        summ.update(extra)
    with open(os.path.join(out, "kcut_summary.json"), "w") as f:
        json.dump(summ, f, indent=1)


def paired(methods, a, b, B=2000):
    if a not in methods or b not in methods:
        return None
    d = M.paired_bootstrap(methods[a][0], methods[b][0], B=B)
    return d


def cmd_fit(a):
    t0 = time.time()
    train = load_records(a.train)
    dev = load_records(a.dev) if a.dev else None
    print("train %d records%s" % (len(train), (", dev %d" % len(dev)) if dev else ""))
    beta0 = outside_ratio(train)
    print("gold outside the list per gold inside (train): %.3f" % beta0)
    grid = [(l2, al) for l2 in [float(x) for x in a.l2.split(",")] for al in [float(x) for x in a.alpha.split(",")]]
    # features once; weights and dev probabilities per grid point
    tf = [(features(r), hits_of(r)) for r in train]
    tf = [(X, h) for X, h in tf if len(X)]
    X = np.vstack([x for x, _ in tf])
    y = np.concatenate([h[0][:len(x)] for x, h in tf])
    lens = np.array([len(x) for x, _ in tf], dtype=float)
    sel = dev if dev else train
    sf = [(features(r), hits_of(r)) for r in sel]
    best = None
    for l2, al in grid:
        w = np.repeat(1.0 / lens ** al, lens.astype(int))
        lr = LogReg(l2).fit(X, y, w)
        probs = [lr.predict(x) for x, _ in sf]
        for bm in [float(v) for v in a.beta_mult.split(",")]:
            rows = []
            for p, (_, (h, g)) in zip(probs, sf):
                rows.append(f1_at(h, g, expected_f1_cut(p, beta0 * bm)[0]))
            sc = M.summarize(rows)["macro_f1"]
            print("  l2 %-6g alpha %-4g beta x%-4g -> %s macro-F1 %.4f" % (l2, al, bm, "dev" if dev else "train", sc))
            if best is None or sc > best[0]:
                best = (sc, l2, al, bm, KModel(lr, beta0 * bm))
    sc, l2, al, bm, model = best
    model.info = dict(l2=l2, alpha=al, beta_mult=bm, beta0=beta0, selected_on="dev" if dev else "train",
                      selection_macro_f1=sc, n_train=len(train), train=os.path.abspath(a.train),
                      dev=os.path.abspath(a.dev) if a.dev else None)
    base = learn_baselines(train)
    model.info["baselines"] = dict(best_k=base["best_k"], band_k=base["band_k"], best_tau=base["best_tau"])
    os.makedirs(a.out, exist_ok=True)
    model.save(os.path.join(a.out, "kmodel.json"))
    with open(os.path.join(a.out, "baselines.json"), "w") as f:
        json.dump(base, f, indent=1)
    print("selected: l2 %g alpha %g beta %.3f (x%g)  [%.0fs]" % (l2, al, model.beta, bm, time.time() - t0))
    for nm, recs in (("train", train), ("dev", dev)):
        if recs:
            mt = all_methods(recs, model, base)
            rows = table(mt)
            print_table(rows, "%s (%d questions)" % (nm, len(recs)))
            write_outputs(os.path.join(a.out, nm), rows, mt, recs)
    print("\nwritten: %s" % os.path.join(a.out, "kmodel.json"))


def cmd_eval(a):
    model = KModel.load(a.model)
    base = model.info.get("baselines")
    bfile = os.path.join(os.path.dirname(os.path.abspath(a.model)), "baselines.json")
    if os.path.exists(bfile):
        with open(bfile) as f:
            base = json.load(f)
    recs = load_records(a.records)
    mt = all_methods(recs, model, base)
    rows = table(mt)
    print_table(rows, "%s (%d questions)" % (a.records, len(recs)))
    extra = {}
    for b in ("fixed_K25", "fixed_K%d_train" % base["best_k"], "pool_band_K"):
        d = paired(mt, "adaptive_expected_f1", b, B=a.boot)
        if d:
            extra["adaptive_vs_" + b] = d
            print("adaptive - %-22s macro %+.4f [%+.4f, %+.4f] p=%.4f  micro %+.4f [%+.4f, %+.4f]  "
                  "better on %d, worse on %d questions" % (
                      b, d["d_macro"], d["d_macro_ci"][0], d["d_macro_ci"][1], d["p_macro"], d["d_micro"],
                      d["d_micro_ci"][0], d["d_micro_ci"][1], d["improved"], d["degraded"]))
    write_outputs(a.out, rows, mt, recs, extra)
    print("written: %s" % a.out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd")
    f = sub.add_parser("fit", help="fit the K model on train records, select it on dev records")
    f.add_argument("--train", required=True)
    f.add_argument("--dev")
    f.add_argument("--out", default="kmodel")
    f.add_argument("--l2", default="0.1,1,10")
    f.add_argument("--alpha", default="0,0.5,1")
    f.add_argument("--beta-mult", default="0,1,2")
    e = sub.add_parser("eval", help="apply a fitted K model and the baselines to records")
    e.add_argument("--model", required=True)
    e.add_argument("--records", required=True)
    e.add_argument("--out", default="kmodel/eval")
    e.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args(argv)
    if a.cmd == "fit":
        cmd_fit(a)
    elif a.cmd == "eval":
        cmd_eval(a)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
