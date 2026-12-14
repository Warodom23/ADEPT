# -*- coding: utf-8 -*-
"""Entity-set metrics and bootstrap statistics shared by every script (Python 3.8+).

Names are compared lower-cased and stripped, as in the BRACED evaluation.
micro-F1 pools TP/FP/FN over questions; macro-F1 averages per-question F1.
"""
import numpy as np


def norm_set(names):
    return {str(x).lower().strip() for x in names if x is not None and str(x).strip()}


def prf(pred, gold):
    P, G = norm_set(pred), norm_set(gold)
    tp = len(P & G)
    fp, fn = len(P) - tp, len(G) - tp
    return dict(tp=tp, fp=fp, fn=fn, n_pred=len(P), n_gold=len(G),
                p=tp / len(P) if P else 0.0, r=tp / len(G) if G else 0.0,
                f1=0.0 if tp == 0 else 2.0 * tp / (2 * tp + fp + fn))


def p_at_1(ranked, gold):
    return 1.0 if ranked and str(ranked[0]).lower().strip() in norm_set(gold) else 0.0


def summarize(rows):
    """rows: list of prf() dicts -> micro/macro P, R, F1."""
    if not rows:
        return dict(n=0, micro_f1=0.0, macro_f1=0.0, micro_p=0.0, micro_r=0.0, macro_p=0.0, macro_r=0.0)
    tp = sum(r["tp"] for r in rows)
    fp = sum(r["fp"] for r in rows)
    fn = sum(r["fn"] for r in rows)
    return dict(
        n=len(rows),
        micro_p=tp / (tp + fp) if tp + fp else 0.0,
        micro_r=tp / (tp + fn) if tp + fn else 0.0,
        micro_f1=2.0 * tp / (2 * tp + fp + fn) if tp else 0.0,
        macro_p=float(np.mean([r["p"] for r in rows])),
        macro_r=float(np.mean([r["r"] for r in rows])),
        macro_f1=float(np.mean([r["f1"] for r in rows])),
        empty=int(sum(1 for r in rows if r["n_pred"] == 0)),
    )


def _arrays(rows):
    return (np.array([r["tp"] for r in rows], float), np.array([r["fp"] for r in rows], float),
            np.array([r["fn"] for r in rows], float), np.array([r["f1"] for r in rows], float))


def _micro(tp, fp, fn):
    den = 2 * tp.sum(-1) + fp.sum(-1) + fn.sum(-1)
    return np.where(den > 0, 2 * tp.sum(-1) / np.maximum(den, 1e-12), 0.0)


def bootstrap(rows, B=10000, seed=0, alpha=0.05):
    """Percentile CIs for micro- and macro-F1 over questions."""
    tp, fp, fn, f1 = _arrays(rows)
    rng = np.random.default_rng(seed)
    n = len(f1)
    out = dict(micro=[], macro=[])
    for start in range(0, B, 1000):
        b = min(1000, B - start)
        idx = rng.integers(0, n, size=(b, n))
        out["micro"].append(_micro(tp[idx], fp[idx], fn[idx]))
        out["macro"].append(f1[idx].mean(1))
    res = {}
    for k in out:
        v = np.concatenate(out[k])
        res[k + "_ci"] = (float(np.quantile(v, alpha / 2)), float(np.quantile(v, 1 - alpha / 2)))
    return res


def paired_bootstrap(rows_a, rows_b, B=10000, seed=0, alpha=0.05):
    """Difference a - b on the same questions: point estimate, CI and two-sided p (sign flip)."""
    assert len(rows_a) == len(rows_b), "paired bootstrap needs the same questions in the same order"
    ta, fa, na, f1a = _arrays(rows_a)
    tb, fb, nb, f1b = _arrays(rows_b)
    rng = np.random.default_rng(seed)
    n = len(f1a)
    d_macro, d_micro = [], []
    for start in range(0, B, 1000):
        b = min(1000, B - start)
        idx = rng.integers(0, n, size=(b, n))
        d_macro.append(f1a[idx].mean(1) - f1b[idx].mean(1))
        d_micro.append(_micro(ta[idx], fa[idx], na[idx]) - _micro(tb[idx], fb[idx], nb[idx]))
    d_macro, d_micro = np.concatenate(d_macro), np.concatenate(d_micro)
    point_macro = float(f1a.mean() - f1b.mean())
    point_micro = float(_micro(ta[None], fa[None], na[None])[0] - _micro(tb[None], fb[None], nb[None])[0])

    def p_two(d, point):
        # share of resamples on the other side of zero, doubled (percentile method)
        if point == 0:
            return 1.0
        side = (d <= 0).mean() if point > 0 else (d >= 0).mean()
        return float(min(1.0, 2 * side))

    return dict(
        d_macro=point_macro, d_macro_ci=(float(np.quantile(d_macro, alpha / 2)), float(np.quantile(d_macro, 1 - alpha / 2))),
        p_macro=p_two(d_macro, point_macro),
        d_micro=point_micro, d_micro_ci=(float(np.quantile(d_micro, alpha / 2)), float(np.quantile(d_micro, 1 - alpha / 2))),
        p_micro=p_two(d_micro, point_micro),
        improved=int((f1a > f1b + 1e-12).sum()), degraded=int((f1a < f1b - 1e-12).sum()),
    )


def wilcoxon(rows_a, rows_b):
    """Wilcoxon signed-rank on per-question F1 (needs scipy; returns None without it)."""
    try:
        from scipy.stats import wilcoxon as _w
    except Exception:
        return None
    a = np.array([r["f1"] for r in rows_a])
    b = np.array([r["f1"] for r in rows_b])
    if np.allclose(a, b):
        return dict(stat=0.0, p=1.0)
    s = _w(a, b, zero_method="wilcox")
    return dict(stat=float(s.statistic), p=float(s.pvalue))


def tvd(counts_a, counts_b):
    """Total variation distance between two count dicts."""
    keys = set(counts_a) | set(counts_b)
    na, nb = float(sum(counts_a.values())) or 1.0, float(sum(counts_b.values())) or 1.0
    return 0.5 * sum(abs(counts_a.get(k, 0) / na - counts_b.get(k, 0) / nb) for k in keys)
