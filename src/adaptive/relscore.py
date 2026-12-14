#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Learned relation scorer: the relation of a hop is picked from the relations present at the frontier.

It replaces the hand-written relation cues of adaptive/plan.py (cue words, the type pairs of every
family and the default family of a pair). A hop keeps the answer type its sub-query names; its
relation is chosen during execution (executor.execute(..., chooser=...)) among the relation
families that actually connect the current frontier to nodes of that type. A family is a relation
name without the inverse prefix ("inv_indication" -> "indication"), so nothing about the relations
is written by hand: the candidates come from the graph and the word-relation associations are
learned.

Model: log-linear over hashed features of (sub-query words, relation-name tokens, previous answer
type - for a first hop "SEED:" plus the seed's graph type -, answer type): a bias per relation, a bias
per (previous type, type, relation), word x relation
indicators, word x relation-token indicators, and three word-overlap features that let it score
relation names it never saw in training. Trained with a softmax over the candidate families
(Adagrad, L2), the epoch kept by accuracy on the dev hops.

Training hops come from the Study 3 planner's own plans on train questions, aligned with each
question's gold relation path (item["sig"]): a plan is used when its hops name the gold answer
types, and the candidates of hop k are the families present at the frontier reached from the gold
source along the gold path. fit_info.json also scores the hand-written cues on the same dev hops.

  python3 adaptive/relscore.py fit --data DATA --train-datasets biohopr,biohopr3,metaqa \
      --dev-datasets biohopr,biohopr3,metaqa --graph G.npz --metaqa-graph M.npz \
      --train-plans P_TRAIN_1.jsonl P_TRAIN_2.jsonl --dev-plans P_DEV_1.jsonl P_DEV_2.jsonl --out RUN/relscore
  python3 adaptive/relscore.py show --model RUN/relscore/model.npz
"""
import argparse
import collections
import json
import math
import os
import re
import sys
import time
import zlib

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

INV = "inv_"
STOP = {"the", "a", "an", "of", "to", "for", "in", "on", "at", "and", "or", "those", "these", "that", "this",
        "which", "what", "who", "whom", "whose", "is", "are", "was", "were", "be", "been", "by", "with", "from",
        "as", "it", "its", "their", "there", "list", "retrieve", "find", "identify", "name", "get", "return",
        "give", "show", "all", "any", "each", "every"}
_WORD = re.compile(r"[a-z0-9]+")


def family(rel, inv=INV):
    """Relation family: the relation name without the inverse prefix."""
    return rel[len(inv):] if rel.startswith(inv) else rel


def stem(w):
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 5 and w.endswith("ing"):
        return w[:-3]
    if len(w) > 4 and w.endswith("ed"):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def tokens(text):
    """Stemmed words of a text (or of a relation name), stop words and 1-letter tokens dropped."""
    t = re.sub(r"[._/\-]", " ", (text or "").lower())
    return [stem(w) for w in _WORD.findall(t) if len(w) > 1 and w not in STOP]


def _softmax(s):
    s = s - s.max()
    e = np.exp(s)
    return e / e.sum()


class RelationScorer(object):
    VERSION = 1

    def __init__(self, bits=20, use_question=False):
        self.bits = int(bits)
        self.D = 1 << self.bits
        self.use_question = bool(use_question)
        self.W = np.zeros(self.D, dtype=np.float64)
        self.meta = {}
        self._rt = {}

    # ------------------------------------------------------------------ features
    def _h(self, key):
        return zlib.crc32(key.encode("utf-8")) & (self.D - 1)

    def rel_tokens(self, fam):
        t = self._rt.get(fam)
        if t is None:
            t = sorted(set(tokens(fam)))
            self._rt[fam] = t
        return t

    def keys(self, T, prev, target, fam, Q=()):
        """Binary feature keys and dense (key, value) features of one (hop, family) pair."""
        R = self.rel_tokens(fam)
        ks = ["b|" + fam, "tp|%s|%s|%s" % (prev, target, fam)]
        for w in T:
            ks.append("wr|%s|%s" % (w, fam))
            for u in R:
                ks.append("x|%s|%s" % (w, u))
        for w in Q:
            ks.append("qwr|%s|%s" % (w, fam))
            for u in R:
                ks.append("qx|%s|%s" % (w, u))
        ov = len(set(T) & set(R))
        dense = [("ov", float(ov)), ("ovf", ov / float(max(len(R), 1))), ("ov0", 1.0 if ov == 0 else 0.0)]
        return ks, dense

    def example(self, text, prev, target, cands, gold=None, question=None):
        T = sorted(set(tokens(text)))
        Q = sorted(set(tokens(question))) if (self.use_question and question) else []
        idx, val, seg = [], [], []
        for c, fam in enumerate(cands):
            ks, dense = self.keys(T, prev, target, fam, Q)
            idx.extend(self._h(k) for k in ks)
            val.extend([1.0] * len(ks))
            idx.extend(self._h(k) for k, _ in dense)
            val.extend(v for _, v in dense)
            seg.extend([c] * (len(ks) + len(dense)))
        ex = dict(idx=np.asarray(idx, np.int64), val=np.asarray(val, np.float64), seg=np.asarray(seg, np.int64),
                  n=len(cands))
        if gold is not None:
            g = np.zeros(len(cands), dtype=bool)
            for x in gold:
                g[cands.index(x)] = True
            ex["gold"] = g
        return ex

    def _scores(self, ex):
        return np.bincount(ex["seg"], weights=self.W[ex["idx"]] * ex["val"], minlength=ex["n"])

    # ------------------------------------------------------------------ inference
    def rank(self, text, prev, target, fams, question=None):
        """[(family, probability)] best first; ties by family name."""
        fams = sorted(set(fams))
        if not fams:
            return []
        if len(fams) == 1:
            return [(fams[0], 1.0)]
        p = _softmax(self._scores(self.example(text, prev, target, fams, question=question)))
        order = sorted(range(len(fams)), key=lambda i: (-p[i], fams[i]))
        return [(fams[i], float(p[i])) for i in order]

    def predict(self, e):
        return self.rank(e["text"], e["prev"], e["target"], e["cands"], e.get("question"))[0][0]

    def accuracy(self, exs):
        if not exs:
            return None
        return float(np.mean([self.predict(e) in e["gold"] for e in exs]))

    # ------------------------------------------------------------------ training
    def fit(self, train, dev=None, epochs=10, lr=0.3, l2=1e-6, seed=0, verbose=True):
        """train, dev: hops as dicts (text, prev, target, cands, gold[, question]). Hops with one
        candidate carry no signal and are skipped. Returns (history, best epoch)."""
        T = [self.example(e["text"], e["prev"], e["target"], e["cands"], e["gold"], e.get("question"))
             for e in train if len(e["cands"]) > 1]
        dv = [e for e in (dev or []) if len(e["cands"]) > 1]
        if not T:
            raise ValueError("no training hop has more than one candidate relation")
        G2 = np.zeros(self.D, dtype=np.float64)
        rng = np.random.RandomState(seed)
        hist, best = [], (-1.0, None, 0)
        for ep in range(1, epochs + 1):
            t0 = time.time()
            loss = 0.0
            for j in rng.permutation(len(T)):
                ex = T[j]
                p = _softmax(self._scores(ex))
                pg = float(p[ex["gold"]].sum())
                loss -= math.log(max(pg, 1e-12))
                q = np.where(ex["gold"], p / max(pg, 1e-12), 0.0)
                gf = (p - q)[ex["seg"]] * ex["val"]
                u, inv = np.unique(ex["idx"], return_inverse=True)
                g = np.bincount(inv, weights=gf, minlength=len(u)) + l2 * self.W[u]
                G2[u] += g * g
                self.W[u] -= lr * g / (np.sqrt(G2[u]) + 1e-8)
            acc = self.accuracy(dv) if dv else None
            hist.append(dict(epoch=ep, loss=loss / len(T), dev_acc_multi=acc, seconds=round(time.time() - t0, 1)))
            if verbose:
                print("epoch %2d  loss %.4f  dev accuracy (hops with >1 candidate) %s  (%.0fs)" % (
                    ep, loss / len(T), "-" if acc is None else "%.4f" % acc, time.time() - t0), flush=True)
            score = acc if acc is not None else float(ep)
            if score > best[0]:
                best = (score, self.W.copy(), ep)
        self.W = best[1]
        self.meta.update(best_epoch=best[2], n_train_hops=len(train), n_train_multi=len(T))
        return hist, best[2]

    # ------------------------------------------------------------------ inspection
    def top_words(self, exs, n=12):
        """Per family: the words with the largest word x family weight among the words seen with it."""
        seen = collections.defaultdict(set)
        for e in exs:
            T = set(tokens(e["text"]))
            for f in e["cands"]:
                seen[f] |= T
        out = {}
        for f, ws in sorted(seen.items()):
            sc = sorted(((self.W[self._h("wr|%s|%s" % (w, f))], w) for w in ws), reverse=True)
            out[f] = [[w, round(float(s), 3)] for s, w in sc[:n] if s > 0]
        return out

    # ------------------------------------------------------------------ io
    def save(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        nz = np.nonzero(self.W)[0]
        meta = dict(self.meta, version=self.VERSION, bits=self.bits, use_question=self.use_question)
        tmp = path + ".tmp.npz"
        np.savez_compressed(tmp, idx=nz.astype(np.int64), w=self.W[nz],
                            meta=np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8))
        os.replace(tmp, path)

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        meta = json.loads(bytes(z["meta"]).decode("utf-8"))
        s = cls(bits=meta["bits"], use_question=meta.get("use_question", False))
        s.W[z["idx"]] = z["w"]
        s.meta = meta
        return s


# ---------------------------------------------------------------- execution
def seed_prev(G, F, cap=64):
    """'Previous type' of a first hop: SEED plus the graph types of the seed nodes (e.g. 'SEED:drug')."""
    F = np.asarray(F, dtype=np.int64)[:cap]
    return "SEED:" + "|".join(sorted({G.type_of(int(u)) for u in F}))


def make_chooser(G, scorer, topm=1):
    """chooser for executor.execute: the top family (or top m) among those present at the frontier,
    returned as the graph's relation names of that family (both directions)."""
    names_of = collections.defaultdict(list)
    for r in G.rel_names:
        names_of[family(r)].append(r)

    def choose(hop, rel_names, F=None):
        fams = sorted({family(r) for r in rel_names})
        if not fams:
            return None
        prev = hop.ctx.get("prev", "")
        if prev == "SEED" and F is not None:
            prev = seed_prev(G, F)
        ranked = scorer.rank(hop.ctx.get("text", hop.text), prev, hop.target_type, fams, hop.ctx.get("question"))
        pick = [f for f, _ in ranked[:max(1, int(topm))]]
        return sorted({r for f in pick for r in names_of[f]})
    return choose


def hop_candidates(G, F, target):
    """Families of the relations that connect frontier F to nodes of type target."""
    F = np.asarray(F, dtype=np.int64)
    if len(F) == 0:
        return []
    e, _ = G.edges_of(F)
    if len(e) == 0:
        return []
    ok = G.type_mask(target)[G.node_type[G.nbr[e]]]
    return sorted({family(G.rel_names[int(r)]) for r in np.unique(G.rel[e[ok]])})


# ---------------------------------------------------------------- training hops
def build_examples(items, plans, env, family_rels, max_sq=3, with_lexicon=True):
    """Hops of the planner's plans aligned with the gold paths (see the module docstring).
    env: G, lex, matcher, source_pos(item). Returns (hops, Counter of what was skipped)."""
    from adaptive.executor import execute, Hop
    from adaptive.plan import build_plan, parse_subqueries
    stats = collections.Counter()
    out = []
    for it in items:
        sig = it.get("sig")
        if not sig or it.get("program"):
            stats["no gold relation path"] += 1
            continue
        r = plans.get((it.get("dataset"), it["id"])) or plans.get((None, it["id"]))
        if r is None:
            stats["no plan"] += 1
            continue
        sqs = r.get("sub_queries") or parse_subqueries(r.get("text") or "", max_sq)
        hops = build_plan(sqs, env.G, env.lex, env.matcher, relations="off")["hops"]
        if len(hops) != len(sig) or any(h.target_type != t for h, (_, t) in zip(hops, sig)):
            stats["plan types differ from the gold path"] += 1
            continue
        sp = env.source_pos(it)
        if sp is None:
            stats["source not in the graph"] += 1
            continue
        F = np.asarray([sp], dtype=np.int64)
        roles = env.lex.roles(env.G, sp) if with_lexicon else None
        stats["items used"] += 1
        for k, (h, (fam, t)) in enumerate(zip(hops, sig)):
            gold_rels = family_rels.get(fam) or [fam]
            cands = hop_candidates(env.G, F, t)
            gold = sorted({family(x) for x in gold_rels} & set(cands))
            if not gold:
                stats["gold relation not at the frontier"] += 1
                break
            ex = dict(text=h.ctx["text"], prev=seed_prev(env.G, F) if k == 0 else h.ctx["prev"], target=t,
                      cands=cands, gold=gold, question=it.get("question", ""), dataset=it["dataset"],
                      depth=it["depth"], hop=k + 1, id=it["id"])
            if with_lexicon:
                rels, _, how = env.lex.hop_relations(h.ctx["text"], roles if k == 0 else sig[k - 1][1], t)
                ex["lexicon"] = sorted({family(x) for x in rels}) if rels else None
            out.append(ex)
            stats["hops"] += 1
            F = np.asarray(execute(env.G, F, [Hop(t, gold_rels)])["ranked"], dtype=np.int64)
            if len(F) == 0:
                break
    return out, stats


def evaluate_hops(scorer, exs):
    """Accuracy of the scorer and of the hand-written cues on the same hops, overall and by group."""
    def acc(rows):
        return float(np.mean(rows)) if rows else None
    groups = collections.defaultdict(lambda: dict(learned=[], lexicon=[]))
    confusion = collections.Counter()
    for e in exs:
        pred = scorer.predict(e)
        okl = pred in e["gold"]
        lx = e.get("lexicon")
        okx = (lx is not None and set(lx) == set(e["gold"])) if "lexicon" in e else None
        for key in ("all", "multi" if len(e["cands"]) > 1 else "single", e["dataset"],
                    "%s|%s -> %s" % (e["dataset"], e["prev"], e["target"])):
            groups[key]["learned"].append(okl)
            if okx is not None:
                groups[key]["lexicon"].append(okx)
        if not okl:
            confusion["%s -> %s : gold %s, picked %s" % (e["prev"], e["target"], "/".join(e["gold"]), pred)] += 1
    out = {}
    for k, v in sorted(groups.items()):
        out[k] = dict(n=len(v["learned"]), learned=acc(v["learned"]), lexicon=acc(v["lexicon"]))
    return out, confusion.most_common(25)


# ---------------------------------------------------------------- cli
def _hops_of(a, split, datasets, plan_files, envs):
    from adaptive.datasets import FAMILY_RELS, load_items
    from adaptive.run_adaptive import kind_of, load_plans
    plans = {}
    for p in plan_files:
        plans.update(load_plans(p))
    exs, stats = [], collections.Counter()
    for ds in datasets:
        items = load_items(a.data, [ds], split)
        e, st = build_examples(items, plans, envs[kind_of(ds)], FAMILY_RELS, a.max_sq)
        exs += e
        stats.update({"%s %s: %s" % (split, ds, k): v for k, v in st.items()})
    return exs, stats


def cmd_fit(a):
    from adaptive.run_adaptive import Env, kind_of
    t0 = time.time()
    trd = [d.strip() for d in a.train_datasets.split(",") if d.strip()]
    dvd = [d.strip() for d in (a.dev_datasets or a.train_datasets).split(",") if d.strip()]
    envs = {}
    for kind in sorted({kind_of(d) for d in trd + dvd}):
        envs[kind] = Env(kind, a.graph if kind == "primekg" else a.metaqa_graph)
    train, st_tr = _hops_of(a, "train", trd, a.train_plans, envs)
    dev, st_dv = _hops_of(a, "dev", dvd, a.dev_plans, envs) if a.dev_plans else ([], collections.Counter())
    print("training hops: %d (%d with more than one candidate); dev hops: %d (%d)" % (
        len(train), sum(len(e["cands"]) > 1 for e in train), len(dev), sum(len(e["cands"]) > 1 for e in dev)))
    sc = RelationScorer(bits=a.bits, use_question=a.question_features)
    hist, best = sc.fit(train, dev, epochs=a.epochs, lr=a.lr, l2=a.l2, seed=a.seed)
    os.makedirs(a.out, exist_ok=True)
    sc.meta.update(train_datasets=trd, dev_datasets=dvd, train_plans=[os.path.abspath(p) for p in a.train_plans],
                   dev_plans=[os.path.abspath(p) for p in (a.dev_plans or [])], epochs=a.epochs, lr=a.lr, l2=a.l2,
                   seed=a.seed)
    model = os.path.join(a.out, "model.npz")
    sc.save(model)
    ev_dev, conf = evaluate_hops(sc, dev) if dev else ({}, [])
    ev_tr, _ = evaluate_hops(sc, train)
    info = dict(model=os.path.abspath(model), best_epoch=best, history=hist, counts=dict(st_tr + st_dv),
                n_train=len(train), n_dev=len(dev), dev=ev_dev, train=ev_tr, dev_confusions=conf,
                top_words=sc.top_words(train), seconds=round(time.time() - t0, 1))
    with open(os.path.join(a.out, "fit_info.json"), "w") as f:
        json.dump(info, f, indent=1)
    print("\n%-44s %6s %9s %9s" % ("dev hops", "n", "learned", "lexicon"))
    for k, v in ev_dev.items():
        f2 = lambda x: "    -" if x is None else "%.4f" % x
        print("%-44s %6d %9s %9s" % (k[:44], v["n"], f2(v["learned"]), f2(v["lexicon"])))
    print("written: %s  (%.0fs)" % (a.out, time.time() - t0))


def cmd_show(a):
    sc = RelationScorer.load(a.model)
    info_p = os.path.join(os.path.dirname(a.model), "fit_info.json")
    print(json.dumps({k: v for k, v in sc.meta.items()}, indent=1))
    if os.path.exists(info_p):
        with open(info_p) as f:
            info = json.load(f)
        print("\nlearned cue words per relation family (word x family weights):")
        for fam, ws in info.get("top_words", {}).items():
            print("  %-34s %s" % (fam, ", ".join("%s %.2f" % (w, s) for w, s in ws)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd")
    f = sub.add_parser("fit")
    f.add_argument("--data", required=True)
    f.add_argument("--train-datasets", default="biohopr,biohopr3")
    f.add_argument("--dev-datasets", help="default: the training datasets")
    f.add_argument("--graph", help="typed PrimeKG graph (.npz)")
    f.add_argument("--metaqa-graph", help="typed MetaQA graph (.npz)")
    f.add_argument("--train-plans", nargs="+", required=True, help="plans.jsonl of the planner on train questions")
    f.add_argument("--dev-plans", nargs="*", default=[], help="plans.jsonl on dev questions (epoch selection)")
    f.add_argument("--out", required=True)
    f.add_argument("--epochs", type=int, default=10)
    f.add_argument("--lr", type=float, default=0.3)
    f.add_argument("--l2", type=float, default=1e-6)
    f.add_argument("--bits", type=int, default=20, help="feature hashing: 2^bits weights")
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--max-sq", type=int, default=3)
    f.add_argument("--question-features", action="store_true", help="also use the words of the question")
    s = sub.add_parser("show")
    s.add_argument("--model", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "fit":
        cmd_fit(a)
    elif a.cmd == "show":
        cmd_show(a)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
