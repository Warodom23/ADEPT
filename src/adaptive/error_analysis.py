#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Error analysis of the final Study 3 planner on MetaQA and on the paraphrased biomedical sets (CPU).

  python3 adaptive/error_analysis.py --final ~/braced_lab/study3_joint2 --transfer ~/braced_lab/study3_para \
      --out ~/braced_lab/study3_joint2/compare/error_analysis.json

Reads only the per-question records (records_test.json) of these runs:
  --final     s3_cue_test (MetaQA and biomedical) and classifier_cue_test (MetaQA): E4b and Naive Bayes
  --transfer  s3_cue_test (MetaQA and biomedical): E2 on MetaQA, E3 on the biomedical sets
Sections:
  1. error classes on MetaQA: wrong depth, wrong seed, wrong hop type, wrong relation, exact plan with F1 < 1
  2. NTM hops whose gold relation is a person role: the role word kept, replaced by another role's word, or gone
  3. paraphrased biomedical questions that name fewer hop types than the original (type words of the planner
     lexicon), with paired bootstrap per subset; not applied to MetaQA, whose questions often ask for a type by a
     wh-word, so that the rule flags many rewordings that keep every hop
  5. NTM questions that only one of the final planner and the classifier answers exactly
  4. depth errors of the transfer planner: merged hops, extra sub-queries, or a sub-query the parser cannot type
F1 keeps the whole candidate list, as in the reported tables.
"""
import argparse
import collections
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from common import metrics as M        # noqa: E402
from adaptive import kselect as KS     # noqa: E402
from adaptive.plan import LEXICONS     # noqa: E402

BIO = "biohopr+biohopr_multi+biohopr3+biohopr_para+biohopr3_para"
MQA = "metaqa+metaqa_ntm"
PERSON = ("directed_by", "written_by", "starred_actors")
ROLE_CUE = {d["name"]: re.compile(d["cues"], re.I) for d in LEXICONS["metaqa"]["relations"]}


def load_records(path):
    """Records keyed by (dataset, id), each with its F1 row at the whole list (_row) and F1 (_f1)."""
    with open(path) as f:
        recs = json.load(f)
    out = {}
    for r in recs:
        n = KS.norm_record(r)
        h, g = KS.hits_of(n)
        r["_row"] = KS.f1_at(h, g, len(n["ranked"]))
        r["_f1"] = r["_row"]["f1"]
        out[(r["dataset"], r["id"])] = r
    return out


def error_class(r):
    """First failing stage of one record, in pipeline order."""
    if r["_f1"] >= 0.999:
        return "correct"
    if r.get("depth_pred") != r["depth"]:
        return "depth"
    if r.get("seed_ok") is False:
        return "seed"
    if r.get("plan_exact") is False:
        for (fam, typ), h in zip(r.get("sig") or [], r.get("hops") or []):
            if h.get("target_type") != typ:
                return "hop type"
            if h.get("families") != [fam]:
                return "relation"
        return "plan other"
    return "exact plan, F1 < 1"


def type_counter(kind):
    """Counts of type words per canonical type in a question; bracketed entity names are ignored."""
    rx = [(re.compile(r"\b(?:%s)\b" % p, re.I), t) for p, t in LEXICONS[kind]["types"]]

    def counts(q):
        q = re.sub(r"\[[^\]]*\]", " ", q)
        c = collections.Counter()
        for r, t in rx:
            c[t] += len(r.findall(q))
        return c
    return counts


def dropped_types(orig_q, para_q, sig, counts):
    """Hop types the rewritten question names fewer times than it has hops of that type, capped by the
    original wording (a type the original never names cannot be dropped)."""
    need = collections.Counter(t for _, t in sig)
    co, cp = counts(orig_q), counts(para_q)
    return sorted(t for t in need if cp[t] < min(need[t], co[t]))


def role_case(ntm_q, van_q, fam):
    """What the rewritten question kept of a person-role relation."""
    if not ROLE_CUE[fam].search(van_q):
        return "original lacks it too"
    if ROLE_CUE[fam].search(ntm_q):
        return "role word kept"
    if any(ROLE_CUE[o].search(ntm_q) and not ROLE_CUE[o].search(van_q) for o in PERSON if o != fam):
        return "replaced by another role's word"         # a role word the original did not use
    return "no role word left"


def hop_right(r, j, fam, typ):
    hs = r.get("hops") or []
    return r.get("depth_pred") == r["depth"] and j < len(hs) and hs[j].get("target_type") == typ \
        and hs[j].get("families") == [fam]


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def paired(A, B, keys, boot):
    d = M.paired_bootstrap([A[k]["_row"] for k in keys], [B[k]["_row"] for k in keys], B=boot)
    return dict(n=len(keys), a=mean([A[k]["_f1"] for k in keys]), b=mean([B[k]["_f1"] for k in keys]),
                diff=d["d_macro"], ci=list(d["d_macro_ci"]), p=d["p_macro"])


def split_by_dropped(R, kind, orig, para, depth):
    counts = type_counter(kind)
    out = collections.defaultdict(list)
    for (ds, i), r in R.items():
        if ds != para or r["depth"] != depth:
            continue
        o = R.get((orig, i[:-2] if i.endswith("-p") else i))
        if o is None:
            continue
        out["a hop type dropped" if dropped_types(o["question"], r["question"], r["sig"], counts)
            else "every hop type kept"].append((ds, i))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--final", required=True, help="folder of the final planner's runs (E4b)")
    ap.add_argument("--transfer", required=True, help="folder of the transfer planner (E2 on MetaQA, E3 biomedical)")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    rec = lambda folder, run, tag: load_records(os.path.join(os.path.expanduser(folder), "runs", run, tag,
                                                             "records_test.json"))
    E, NB, E2 = rec(a.final, "s3_cue_test", MQA), rec(a.final, "classifier_cue_test", MQA), \
        rec(a.transfer, "s3_cue_test", MQA)
    EB, E3 = rec(a.final, "s3_cue_test", BIO), rec(a.transfer, "s3_cue_test", BIO)
    res = collections.OrderedDict()

    print("== 1. MetaQA error classes: questions (F1 lost per question) ==")
    for ds in ("metaqa", "metaqa_ntm"):
        for d in (1, 2, 3):
            for name, R in (("final", E), ("classifier", NB), ("transfer", E2)):
                items = [r for (x, _), r in R.items() if x == ds and r["depth"] == d]
                c, loss = collections.Counter(), collections.Counter()
                for r in items:
                    k = error_class(r)
                    c[k] += 1
                    loss[k] += 1 - r["_f1"]
                res["classes %s %s/d%d" % (name, ds, d)] = {k: dict(n=c[k], loss=loss[k] / len(items)) for k in c}
                print("  %-10s %-10s d%d F1 %.3f  %s" % (name, ds, d, mean([r["_f1"] for r in items]), "; ".join(
                    "%s %d (%.3f)" % (k, c[k], loss[k] / len(items)) for k, _ in c.most_common() if k != "correct")))

    print("\n== 2. NTM person-role hops: hops, final right, classifier right ==")
    for d in (1, 2, 3):
        t = collections.defaultdict(lambda: [0, 0, 0])
        for (ds, i), r in E.items():
            if ds != "metaqa_ntm" or r["depth"] != d:
                continue
            for j, (fam, typ) in enumerate(r["sig"]):
                if fam in PERSON:
                    v = t[role_case(r["question"], E[("metaqa", i)]["question"], fam)]
                    v[0] += 1
                    v[1] += hop_right(r, j, fam, typ)
                    v[2] += hop_right(NB[(ds, i)], j, fam, typ)
        tot = sum(v[0] for v in t.values())
        wrong = {k: v[0] - v[1] for k, v in t.items()}
        lost = sum(w for k, w in wrong.items() if k in ("no role word left", "replaced by another role's word"))
        res["roles d%d" % d] = dict(cases={k: dict(hops=v[0], final_right=v[1], classifier_right=v[2])
                                           for k, v in t.items()},
                                    share_of_final_wrong_hops_with_role_word_lost=lost / max(1, sum(wrong.values())))
        print("  depth %d: %d hops; %.0f%% of the final planner's wrong hops lost or replaced the role word" % (
            d, tot, 100.0 * res["roles d%d" % d]["share_of_final_wrong_hops_with_role_word_lost"]))
        for k, v in sorted(t.items(), key=lambda x: -x[1][0]):
            print("    %-32s %5d (%4.1f%%)  final %5.1f%%  classifier %5.1f%%" % (
                k, v[0], 100.0 * v[0] / tot, 100.0 * v[1] / v[0], 100.0 * v[2] / v[0]))

    print("\n== 3. paraphrased biomedical questions that drop a hop type: A vs B, paired bootstrap ==")
    plans = [("paraphrased 3-hop set, final vs E3", EB, E3, "primekg", "biohopr3", "biohopr3_para", (2, 3)),
             ("paraphrased BioHopR, final vs E3", EB, E3, "primekg", "biohopr", "biohopr_para", (2,))]
    for label, A, B, kind, orig, para, depths in plans:
        pooled = collections.defaultdict(list)
        for d in depths:
            groups = split_by_dropped(A, kind, orig, para, d)
            lossA = {g: sum(1 - A[k]["_f1"] for k in ks) for g, ks in groups.items()}
            for g, keys in sorted(groups.items()):
                pooled[g] += keys
                v = paired(A, B, keys, a.boot)
                v["share_of_A_loss"] = lossA[g] / max(1e-9, sum(lossA.values()))
                v["A_depth_acc"] = mean([A[k].get("depth_pred") == d for k in keys])
                v["B_depth_acc"] = mean([B[k].get("depth_pred") == d for k in keys])
                res["dropped %s d%d %s" % (label, d, g)] = v
                print("  %-36s d%d %-20s n=%-4d A %.3f B %.3f  %+.3f [%+.3f, %+.3f] p=%.3f  share of A's loss %.0f%%" % (
                    label, d, g, v["n"], v["a"], v["b"], v["diff"], v["ci"][0], v["ci"][1], v["p"],
                    100 * v["share_of_A_loss"]))
        if len(depths) > 1:
            for g, keys in sorted(pooled.items()):
                v = paired(A, B, keys, a.boot)
                res["dropped %s all %s" % (label, g)] = v
                print("  %-36s all %-20s n=%-4d A %.3f B %.3f  %+.3f [%+.3f, %+.3f] p=%.3f" % (
                    label, g, v["n"], v["a"], v["b"], v["diff"], v["ci"][0], v["ci"][1], v["p"]))

    print("\n== 4. depth errors of the transfer planner (and the final one) ==")
    for name, R in (("transfer", E2), ("final", E)):
        for ds in ("metaqa", "metaqa_ntm"):
            c = collections.Counter()
            for (x, _), r in R.items():
                if x == ds and r.get("depth_pred") != r["depth"]:
                    n = len(r.get("sub_queries") or [])
                    c["merged hops (fewer sub-queries)" if n < r["depth"] else
                      "extra sub-queries" if n > r["depth"] else "right number, one sub-query untyped"] += 1
            res["depth errors %s %s" % (name, ds)] = dict(c)
            print("  %-8s %-10s %d: %s" % (name, ds, sum(c.values()), dict(c)))
    print("\n== 5. NTM questions only one of the final planner and the classifier answers exactly ==")
    for d in (1, 2, 3):
        keys = [k for k, r in E.items() if k[0] == "metaqa_ntm" and r["depth"] == d]
        only_c = [k for k in keys if E[k]["_f1"] < 0.999 <= NB[k]["_f1"]]
        only_f = [k for k in keys if NB[k]["_f1"] < 0.999 <= E[k]["_f1"]]
        both = sum(1 for k in keys if E[k]["_f1"] < 0.999 and NB[k]["_f1"] < 0.999)
        why = collections.Counter(error_class(E[k]) for k in only_c)
        why_c = collections.Counter(error_class(NB[k]) for k in only_f)
        res["only one right d%d" % d] = dict(both_wrong=both, only_classifier_right=len(only_c),
                                             only_final_right=len(only_f), final_errors_there=dict(why),
                                             classifier_errors_there=dict(why_c))
        print("  depth %d: both wrong %d; only the classifier right %d (final planner: %s); only the final planner "
              "right %d (classifier: %s)" % (d, both, len(only_c), dict(why.most_common()), len(only_f),
                                            dict(why_c.most_common())))
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
        print("written: %s" % a.out)


if __name__ == "__main__":
    main()
