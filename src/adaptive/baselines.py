# -*- coding: utf-8 -*-
"""Planners without an LLM, for comparison with the trained planner (Python 3.8+, no extra packages).

TemplatePlanner  the question with its topic entity masked is looked up among the training
                 questions' masked forms; an exact match gives that template's gold path.
                 Unseen forms fall back to the classifier. On templated benchmarks (BioHopR,
                 MetaQA) this is the "template leak" baseline: it shows how much of a score
                 needs no language understanding.
NBPlanner        multinomial Naive Bayes over word 1-2-grams of the masked question, predicting
                 the whole path (depth, types, relation families) as one class.

Both find the topic entity with the same matcher the LLM planner's first sub-query goes
through, so seed errors are comparable.
"""
import collections
import math
import re

from .datasets import FAMILY_RELS
from .executor import Hop


def mask_question(q, seed_names):
    out = q
    for nm in sorted([n for n in seed_names if n], key=len, reverse=True):
        out = re.sub(re.escape(nm), " <E> ", out, flags=re.I)
    out = re.sub(r"\[[^\]]*\]", " <E> ", out)
    out = re.sub(r"[^a-z0-9<>/ ]+", " ", out.lower())
    return " ".join(out.split())


def _grams(text):
    w = text.split()
    return w + ["%s %s" % (a, b) for a, b in zip(w, w[1:])]


def sig_key(sig):
    return "|".join("%s>%s" % (f, t) for f, t in sig)


def key_sig(key):
    return [p.split(">") for p in key.split("|")] if key else []


class NBPlanner(object):
    """keyf / unkeyf turn a label (a path, or a program skeleton) into a class key and back."""

    def __init__(self, alpha=0.5, keyf=None, unkeyf=None):
        self.alpha = alpha
        self.keyf, self.unkeyf = keyf or sig_key, unkeyf or key_sig
        self.prior, self.counts, self.totals, self.vocab = {}, {}, {}, set()

    def fit(self, masked, sigs):
        c = collections.Counter(self.keyf(s) for s in sigs)
        n = float(sum(c.values()))
        self.prior = {k: math.log(v / n) for k, v in c.items()}
        self.counts = {k: collections.Counter() for k in c}
        for m, s in zip(masked, sigs):
            g = _grams(m)
            self.counts[self.keyf(s)].update(g)
            self.vocab.update(g)
        self.totals = {k: float(sum(v.values())) for k, v in self.counts.items()}
        return self

    def predict(self, masked):
        g = [x for x in _grams(masked) if x in self.vocab]
        V = float(len(self.vocab))
        best, bk = None, None
        for k, lp in self.prior.items():
            cnt, tot = self.counts[k], self.totals[k]
            s = lp + sum(math.log((cnt.get(x, 0) + self.alpha) / (tot + self.alpha * V)) for x in g)
            if best is None or s > best:
                best, bk = s, k
        return self.unkeyf(bk)


class TemplatePlanner(object):
    """use_lookup: exact masked-template match first; fallback: the classifier for unseen forms
    (fallback=False gives the pure template lookup: no plan for an unseen form)."""

    def __init__(self, use_lookup=True, fallback=True, keyf=None, unkeyf=None):
        self.use_lookup = use_lookup
        self.fallback = fallback
        self.keyf, self.unkeyf = keyf or sig_key, unkeyf or key_sig
        self.table = {}
        self.nb = NBPlanner(keyf=keyf, unkeyf=unkeyf)

    def fit(self, masked, sigs):
        votes = collections.defaultdict(collections.Counter)
        for m, s in zip(masked, sigs):
            votes[m][self.keyf(s)] += 1
        self.table = {m: self.unkeyf(c.most_common(1)[0][0]) for m, c in votes.items()}
        self.nb.fit(masked, sigs)
        return self

    def predict(self, masked):
        if self.use_lookup and masked in self.table:
            return self.table[masked], "template"
        if not self.fallback:
            return [], "no template"
        return self.nb.predict(masked), "classifier"


def question_seeds(question, G, lexicon, matcher):
    if lexicon.name == "metaqa":
        s = matcher.bracketed(question)
        if s:
            return s[:1]
    return matcher.extract(re.sub(r'[?!"]', " ", question), max_e=1)     # as entities_in_order: the question may end with "?"


def fit_template_planner(train_items, G, lexicon, matcher, use_lookup=True, fallback=True):
    masked, sigs = [], []
    for it in train_items:
        if not it.get("sig"):
            continue
        seeds = question_seeds(it["question"], G, lexicon, matcher)
        masked.append(mask_question(it["question"], [G.names[s] for s in seeds] + [it.get("source", "")]))
        sigs.append(it["sig"])
    return TemplatePlanner(use_lookup, fallback).fit(masked, sigs)


def template_plan(planner, item, G, lexicon, matcher):
    seeds = question_seeds(item["question"], G, lexicon, matcher)
    m = mask_question(item["question"], [G.names[s] for s in seeds])
    sig, how = planner.predict(m)
    hops = [Hop(t, FAMILY_RELS.get(f)) for f, t in sig]
    return dict(seeds=seeds, seed_names=[G.names[s] for s in seeds], hops=hops, depth=len(hops),
                notes=["%s plan %s" % (how, sig_key(sig))], sig_pred=sig)


# ---------------------------------------------------------------- programs (generated operation questions)
NUM = re.compile(r"(?<![\w\[])(\d+)(?![\w\]])")


def entities_in_order(question, G, lexicon, matcher, max_e=3):
    """Topic entities of a question in order of appearance (node positions)."""
    if lexicon.name == "metaqa":
        return matcher.bracketed(question)
    # the PrimeKG boundaries were set for plans, which end with a full stop; a question may end with its
    # entity and "?" ("How many genes/proteins are associated with drug XL418?"), so ?, ! and " count as spaces
    found = matcher.extract(re.sub(r'[?!"]', " ", question), max_e=max_e)
    low = question.lower()
    return sorted(found, key=lambda u: (low.find(G.names[u].lower()) if G.names[u].lower() in low else 10 ** 6))


def mask_program_question(q, names):
    out = q
    for nm in sorted([n for n in names if n], key=len, reverse=True):
        out = re.sub(re.escape(nm), " <E> ", out, flags=re.I)
    out = re.sub(r"\[[^\]]*\]", " <E> ", out)
    out = NUM.sub(" <N> ", out)
    out = re.sub(r"[^a-z0-9<>/ ]+", " ", out.lower())
    return " ".join(out.split())


def program_skeleton(program, question):
    """The program with entity names replaced by their order of appearance in the question (slots)
    and numbers by placeholders: the class label of the template planners."""
    low = question.lower()
    ents = []
    for g in program:
        for k in ("seed", "entity"):
            if g.get(k) is not None and g[k] not in ents:
                ents.append(g[k])
    order = sorted(ents, key=lambda nm: low.find(nm.lower()) if nm.lower() in low else 10 ** 6)
    slot = {nm: i for i, nm in enumerate(order)}
    sk = []
    for g in program:
        h = dict(g)
        for k in ("seed", "entity"):
            if h.get(k) is not None:
                h[k] = "E%d" % slot[h[k]]
        if h.get("n") is not None:
            h["n"] = "N"
        if h.get("year") is not None:
            h["year"] = "Y"
        sk.append(h)
    return sk


def _sk_key(sk):
    import json
    return json.dumps(sk, sort_keys=True)


def _sk_unkey(k):
    import json
    return json.loads(k) if k else []


def fit_program_planner(train_items, G, lexicon, matcher, use_lookup=True, fallback=True):
    masked, sks = [], []
    for it in train_items:
        if not it.get("program"):
            continue
        ents = entities_in_order(it["question"], G, lexicon, matcher)
        names = [G.names[u] for u in ents] + [g[k] for g in it["program"] for k in ("seed", "entity") if g.get(k)]
        masked.append(mask_program_question(it["question"], names))
        sks.append(program_skeleton(it["program"], it["question"]))
    return TemplatePlanner(use_lookup, fallback, keyf=_sk_key, unkeyf=_sk_unkey).fit(masked, sks)


def program_plan(planner, item, G, lexicon, matcher, family_rels, relations="cue"):
    """Parsed program (as adaptive/program.parse_program returns) from the predicted skeleton, its
    entity slots filled with the question's entities in order and its numbers from the question."""
    q = item["question"]
    ents = entities_in_order(q, G, lexicon, matcher)
    m = mask_program_question(q, [G.names[u] for u in ents])
    if planner.use_lookup and m in planner.table:
        sk, how = planner.table[m], "template"
    elif planner.fallback:
        sk, how = planner.nb.predict(m), "classifier"
    else:
        sk, how = [], "no template"
    bare = re.sub(r"\[[^\]]*\]", " ", q)
    nums = [int(x) for x in NUM.findall(bare)]
    years = [x for x in nums if 1800 <= x <= 2100]
    small = [x for x in nums if not 1800 <= x <= 2100]
    steps, notes = [], ["%s program" % how]

    def ent(slot):
        i = int(slot[1:])
        return ents[i] if i < len(ents) else None
    for g in sk:
        op = g["op"]
        if op == "hop":
            rels = family_rels.get(g["fam"]) if relations != "off" else None
            hop = Hop(g["type"], rels)
            if g.get("seed") is not None:
                e = ent(g["seed"])
                steps.append(dict(op="hop", src=None, seeds=[e] if e is not None else [], hop=hop, type=g["type"],
                                  fams=[g["fam"]]))
            else:
                steps.append(dict(op="hop", src=g["src"], seeds=[], hop=hop, type=g["type"], fams=[g["fam"]]))
        elif op in ("and", "or", "minus"):
            steps.append(dict(op=op, args=list(g["args"]), type=steps[g["args"][0]]["type"] if steps else None))
        elif op in ("most", "fewest", "more", "fewer"):
            steps.append(dict(op=op, src=g["src"], count_type=g["count_type"],
                              count_rels=family_rels.get(g["count_fam"]) if relations != "off" else None,
                              count_fams=[g["count_fam"]], n=(small[0] if small else None) if op in ("more", "fewer")
                              else None, type=steps[g["src"]]["type"] if steps else None))
        elif op in ("after", "before", "latest", "earliest"):
            steps.append(dict(op=op, src=g["src"], year=(years[0] if years else None) if op in ("after", "before")
                              else None, type=steps[g["src"]]["type"] if steps else None))
        elif op == "count":
            steps.append(dict(op=op, src=g["src"], type=None))
        elif op == "verify":
            steps.append(dict(op=op, src=g["src"], entity=ent(g["entity"]), type=None))
    return dict(chain=False, steps=steps, notes=notes, skeleton=sk)
