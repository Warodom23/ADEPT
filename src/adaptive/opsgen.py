#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Question sets with branches and operations, generated from PrimeKG and from the MetaQA KB (CPU).

Eight question types, the operations of ComplexWebQuestions and KQA Pro on these two graphs:

  conjunction  two constraints on the answer          "Name a drug that can treat disease A and is
                                                        associated with gene/protein B."
  bridge       two constraints on the bridge          "Name a drug that can treat a disease that is
                                                        associated with gene/protein A and has phenotype B."
  difference   a constraint and a negated one         "... that can treat disease A but is not associated with ..."
  union        either of two constraints              "... that can treat disease A or disease B."
  superlative  the most / fewest neighbours, or the latest / earliest release (MetaQA)
  comparative  more / fewer than N neighbours, or released after / before a year (MetaQA)
  count        how many answers a 1- or 2-hop chain has
  verify       whether an entity is an answer of a 1- or 2-hop chain (yes / no, balanced)

Each question has a gold program (adaptive/program.py steps with names and relation families).
Its gold answer is the program executed on the graph with the benchmark's rule for the topic
entities, so planning is the only open part: the gold program scores 1 by construction. Questions
are kept only when every operation does something (an intersection smaller than both branches, a
difference that removes and keeps answers, a unique superlative, a threshold that splits the set)
and set answers have 1-50 members. Wording follows each benchmark: BioHopR's relative clauses for
PrimeKG, MetaQA's lower-case templates with bracketed entities. Split 70/10/20 by the first topic
entity, as the generated 3-hop set.

  python3 adaptive/opsgen.py --kind primekg --graph cache/typed_graph.npz --out s3data
  python3 adaptive/opsgen.py --kind metaqa --graph cache/metaqa_graph.npz --out s3data
"""
import argparse
import collections
import json
import os
import random
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from adaptive.datasets import CLAUSES, FAMILY_RELS, FAMILY_TYPES, NO_TYPE_WORD, _art, _usable_name, summary, \
    write_jsonl                                                                                   # noqa: E402
from adaptive.program import hop_steps, release_years, run_program, steps_from_gold                # noqa: E402

QTYPES = ["conjunction", "bridge", "difference", "union", "superlative", "comparative", "count", "verify"]
DATASET = {"primekg": "bio_ops", "metaqa": "metaqa_ops"}
SEED_RULE = {"primekg": True, "metaqa": "layers"}
MAX_SET = 50

# ---------------------------------------------------------------- PrimeKG wording (BioHopR's)
NEG = {"is related to": "is not related to", "is associated with": "is not associated with", "can treat": "cannot treat",
       "is treated by": "is not treated by", "is a side effect of": "is not a side effect of",
       "has side effect": "does not have side effect", "is a phenotype of": "is not a phenotype of",
       "has phenotype": "does not have phenotype"}
PLURAL_VERB = {"is related to": "are related to", "is associated with": "are associated with", "can treat": "can treat",
               "is treated by": "are treated by", "is a side effect of": "are side effects of",
               "has side effect": "have side effect", "is a phenotype of": "are phenotypes of",
               "has phenotype": "have phenotype"}
PLURAL = {"drug": "drugs", "disease": "diseases", "gene/protein": "genes/proteins",
          "effect/phenotype": "effects/phenotypes", "movie": "movies", "person": "people", "year": "years",
          "language": "languages", "genre": "genres", "tag": "tags"}
# (set type, family) -> counted type and the phrase that counts it; {cmp} = "the most", "more than 3" ...
BIO_COUNT = {("drug", "drug_effect"): ("effect/phenotype", "with {cmp} side effects"),
             ("drug", "drug_protein"): ("gene/protein", "with {cmp} target genes/proteins"),
             ("drug", "indication"): ("disease", "that can treat {cmp} diseases"),
             ("disease", "disease_protein"): ("gene/protein", "with {cmp} associated genes/proteins"),
             ("disease", "disease_phenotype"): ("effect/phenotype", "with {cmp} phenotypes"),
             ("disease", "indication"): ("drug", "treated by {cmp} drugs"),
             ("gene/protein", "disease_protein"): ("disease", "associated with {cmp} diseases"),
             ("gene/protein", "drug_protein"): ("drug", "targeted by {cmp} drugs"),
             ("effect/phenotype", "drug_effect"): ("drug", "that is a side effect of {cmp} drugs",
                                                   "that are side effects of {cmp} drugs"),
             ("effect/phenotype", "disease_phenotype"): ("disease", "that is a phenotype of {cmp} diseases",
                                                         "that are phenotypes of {cmp} diseases")}
# ---------------------------------------------------------------- MetaQA wording (its templates)
MQ_FAMILIES = {"directed_by": ("movie", "person"), "written_by": ("movie", "person"),
               "starred_actors": ("movie", "person"), "release_year": ("movie", "year"),
               "in_language": ("movie", "language"), "has_genre": ("movie", "genre"), "has_tags": ("movie", "tag")}
MQ_MOVIE = {"directed_by": "directed by {e}", "written_by": "written by {e}", "starred_actors": "starring {e}",
            "release_year": "released in {e}", "in_language": "in {e}", "has_genre": "in the genre {e}",
            "has_tags": "about {e}"}
MQ_NOT = {"directed_by": "not directed by {e}", "written_by": "not written by {e}", "starred_actors": "not starring {e}",
          "release_year": "not released in {e}", "in_language": "not in {e}", "has_genre": "not in the genre {e}",
          "has_tags": "not about {e}"}
MQ_PERSON = {"directed_by": "directed {e}", "written_by": "wrote {e}", "starred_actors": "starred in {e}"}
MQ_WH = {"directed_by": "who directed {m}", "written_by": "who wrote {m}", "starred_actors": "who starred in {m}",
         "release_year": "when were {m} released", "in_language": "what languages are {m} in",
         "has_genre": "what genres are {m} in", "has_tags": "what topics are {m} about"}
MQ_COUNT_Q = {"directed_by": "how many movies did {e} direct", "written_by": "how many movies did {e} write",
              "starred_actors": "how many movies did {e} star in", "release_year": "how many movies were released in {e}",
              "in_language": "how many movies are in {e}", "has_genre": "how many movies are in the genre {e}",
              "has_tags": "how many movies are about {e}"}
MQ_COUNT2 = {"directed_by": "how many people directed {m}", "written_by": "how many people wrote {m}",
             "starred_actors": "how many actors starred in {m}", "in_language": "how many languages are {m} in",
             "has_genre": "how many genres are {m} in"}
MQ_VERIFY = {"directed_by": "did {p} direct {m}", "written_by": "did {p} write {m}", "starred_actors": "did {p} star in {m}",
             "release_year": "was {m} released in {p}", "in_language": "is {m} in {p}", "has_genre": "is {m} in the genre {p}",
             "has_tags": "is {m} about {p}"}
MQ_VERIFY2 = {"directed_by": "did {x} direct a movie {c}", "written_by": "did {x} write a movie {c}",
              "starred_actors": "did {x} star in a movie {c}"}
# (set type, family) -> counted type and phrase, MetaQA
MQ_COUNT = {("person", "starred_actors"): ("movie", "who starred in {cmp} movies"),
            ("person", "directed_by"): ("movie", "who directed {cmp} movies"),
            ("person", "written_by"): ("movie", "who wrote {cmp} movies"),
            ("movie", "starred_actors"): ("person", "which one has {cmp} actors", "which ones have {cmp} actors"),
            ("movie", "has_tags"): ("tag", "which one has {cmp} tags", "which ones have {cmp} tags")}
MQ_WEIGHT = {"directed_by": 3, "written_by": 2, "starred_actors": 3, "release_year": 2, "in_language": 1,
             "has_genre": 2, "has_tags": 1}
MQ_ROLE_OF = {"directed_by": "directors", "written_by": "writers", "starred_actors": "actors"}


class Ctx(object):
    def __init__(self, G, kind, seed):
        self.G, self.kind, self.rng = G, kind, random.Random(seed)
        self.rule = SEED_RULE[kind]
        self.fams = dict(FAMILY_TYPES) if kind == "primekg" else dict(MQ_FAMILIES)
        self.name_pos = {}
        for i, nm in enumerate(G.names):
            self.name_pos.setdefault(nm.lower().strip(), i)
        exact = {t: i for i, t in enumerate(G.type_names)}
        self.of_type = {}
        for t in {x for ab in self.fams.values() for x in ab}:
            ids = np.nonzero(G.node_type == exact[t])[0] if t in exact else np.zeros(0, np.int64)
            self.of_type[t] = [int(u) for u in ids if self.usable(int(u))]

    def usable(self, u):
        nm = self.G.names[u]
        if self.kind == "metaqa":
            return 2 <= len(nm) <= 60 and "[" not in nm and "]" not in nm
        return _usable_name(nm)

    def ent(self, u):
        return "[%s]" % self.G.names[u] if self.kind == "metaqa" else self.G.names[u]

    def nb(self, u, fam, t):
        return set(int(x) for x in self.G.neighbors(int(u), t, FAMILY_RELS[fam]).tolist())

    def other(self, fam, t):
        a, b = self.fams[fam]
        return b if t == a else a

    def fams_of(self, t):
        return [f for f, ab in self.fams.items() if t in ab]

    def choose_fam(self, fams):
        """MetaQA: tags (often a person's name) and languages are drawn less often than the other relations."""
        if self.kind != "metaqa":
            return self.rng.choice(fams)
        w = [MQ_WEIGHT.get(f, 1) for f in fams]
        return self.rng.choices(fams, weights=w, k=1)[0]

    def distinct(self, *nodes):
        names = [self.G.names[u].lower().strip() for u in nodes]
        return len(set(names)) == len(names)

    def pick(self, t):
        xs = self.of_type.get(t) or []
        return self.rng.choice(xs) if xs else None

    def gold(self, program):
        steps = steps_from_gold(program, self.G, self.name_pos, FAMILY_RELS)
        r = run_program(self.G, dict(chain=False, steps=steps), exclude_seeds=self.rule)
        if r["kind"] == "set":
            return r["kind"], [self.G.names[u] for u in r["ranked"]]
        return r["kind"], list(r["ranked"])


# ---------------------------------------------------------------- wording helpers
def bio_clause(ctx, t, fam, src, neg=False, plural=False):
    """Clause about an answer of type t reached from entity src through fam ("can treat disease X")."""
    s_type = ctx.other(fam, t)
    verb = ctx.rng.choice(CLAUSES[(t, fam)])
    obj = ctx.ent(src) if verb in NO_TYPE_WORD else "%s %s" % (s_type, ctx.ent(src))
    v = NEG[verb] if neg else (PLURAL_VERB[verb] if plural else verb)
    return "%s %s" % (v, obj)


def bio_chain(ctx, fams, types, src, plural=False):
    """Relative clauses from the answer back to src for a 1- or 2-hop chain (types[-1] = answer)."""
    if len(fams) == 1:
        return bio_clause(ctx, types[0], fams[0], src, plural=plural)
    verb = ctx.rng.choice(CLAUSES[(types[1], fams[1])])
    v = PLURAL_VERB[verb] if plural else verb
    head = v.replace("has ", "has a ", 1).replace("have ", "have a ", 1) if verb in NO_TYPE_WORD \
        else "%s %s" % (v, _art(types[0]))
    return "%s that %s" % (head, bio_clause(ctx, types[0], fams[0], src))


def mq_chain(ctx, fams, types, src):
    """'movies directed by [X]' style phrase for a 1-hop chain to movies (MetaQA)."""
    return "movies " + MQ_MOVIE[fams[0]].format(e=ctx.ent(src))


# ---------------------------------------------------------------- generators
def _two_branches(ctx, t, same_ok=True, tries=40):
    """Two (family, source) constraints on answers of type t, with their answer sets."""
    fams = ctx.fams_of(t)
    for _ in range(tries):
        f1, f2 = ctx.choose_fam(fams), ctx.choose_fam(fams)
        s1 = ctx.pick(ctx.other(f1, t))
        if s1 is None:
            continue
        b1 = ctx.nb(s1, f1, t)
        if not 2 <= len(b1) <= 300:
            continue
        x = ctx.rng.choice(sorted(b1))
        cands = [u for u in ctx.nb(x, f2, ctx.other(f2, t)) if u != s1 and ctx.usable(u)]
        if not cands:
            continue
        s2 = ctx.rng.choice(sorted(cands))
        if (f1 == f2 and not same_ok) or not ctx.distinct(s1, s2):
            continue
        b2 = ctx.nb(s2, f2, t)
        if len(b2) < 2:
            continue
        return f1, s1, b1, f2, s2, b2
    return None


def gen_setop(ctx, op):
    """conjunction / difference / union on answers of one type."""
    types = sorted({x for ab in ctx.fams.values() for x in ab})
    t = ctx.rng.choice(types) if ctx.kind == "primekg" else ("movie" if op != "conjunction" or ctx.rng.random() < .75
                                                               else "person")
    got = _two_branches(ctx, t)
    if got is None:
        return None
    f1, s1, b1, f2, s2, b2 = got
    inter, minus, union = b1 & b2, b1 - b2, b1 | b2
    if op == "conjunction" and not (1 <= len(inter) <= MAX_SET and len(inter) < min(len(b1), len(b2))):
        return None
    if op == "difference" and not (1 <= len(minus) <= MAX_SET and inter):
        return None
    if op == "union" and not (len(union) <= MAX_SET and b1 - b2 and b2 - b1):
        return None
    sop = {"conjunction": "and", "difference": "minus", "union": "or"}[op]
    prog = [dict(op="hop", seed=ctx.G.names[s1], fam=f1, type=t), dict(op="hop", seed=ctx.G.names[s2], fam=f2, type=t),
            dict(op=sop, args=[0, 1])]
    if ctx.kind == "primekg":
        c1 = bio_clause(ctx, t, f1, s1)
        c2 = bio_clause(ctx, t, f2, s2, neg=op == "difference")
        joint = {"conjunction": "and", "difference": "but", "union": "or"}[op]
        q = "Name %s that %s %s %s." % (_art(t), c1, joint, c2)
    elif t == "movie":
        m1, m2 = MQ_MOVIE[f1].format(e=ctx.ent(s1)), MQ_MOVIE[f2].format(e=ctx.ent(s2))
        if op == "difference":
            q = "which movies %s are %s" % (m1, MQ_NOT[f2].format(e=ctx.ent(s2)))
        else:
            q = "which movies are %s %s %s" % (m1, "and" if op == "conjunction" else "or", m2)
    elif f1 == f2:
        q = "who %s" % MQ_PERSON[f1].format(e="both %s and %s" % (ctx.ent(s1), ctx.ent(s2)))
    else:
        q = "who %s and %s" % (MQ_PERSON[f1].format(e=ctx.ent(s1)), MQ_PERSON[f2].format(e=ctx.ent(s2)))
    return dict(question=q, program=prog, source=s1, template="%s:%s:%s+%s" % (op, t, f1, f2))


def gen_bridge(ctx):
    bt = ctx.rng.choice(["drug", "disease", "gene/protein", "effect/phenotype"]) if ctx.kind == "primekg" else "movie"
    got = _two_branches(ctx, bt)
    if got is None:
        return None
    f1, s1, b1, f2, s2, b2 = got
    inter = b1 & b2
    if not (1 <= len(inter) <= 20 and len(inter) < min(len(b1), len(b2))):
        return None
    ft = ctx.choose_fam([f for f in ctx.fams_of(bt) if ctx.kind == "primekg" or f != "has_tags"])
    t = ctx.other(ft, bt)
    ans = set()
    for u in inter:
        ans |= ctx.nb(u, ft, t)
    ans -= {s1, s2}
    if not 1 <= len(ans) <= MAX_SET:
        return None
    prog = [dict(op="hop", seed=ctx.G.names[s1], fam=f1, type=bt), dict(op="hop", seed=ctx.G.names[s2], fam=f2, type=bt),
            dict(op="and", args=[0, 1]), dict(op="hop", src=2, fam=ft, type=t)]
    if ctx.kind == "primekg":
        verb = ctx.rng.choice(CLAUSES[(t, ft)])
        head = verb.replace("has ", "has a ", 1) if verb in NO_TYPE_WORD else "%s %s" % (verb, _art(bt))
        q = "Name %s that %s that %s and %s." % (_art(t), head, bio_clause(ctx, bt, f1, s1), bio_clause(ctx, bt, f2, s2))
    else:
        m = "the movies %s and %s" % (MQ_MOVIE[f1].format(e=ctx.ent(s1)), MQ_MOVIE[f2].format(e=ctx.ent(s2)))
        q = MQ_WH[ft].format(m=m)
    return dict(question=q, program=prog, source=s1, template="bridge:%s>%s:%s+%s" % (bt, t, f1, f2))


def _chain(ctx, t_end=None, two=None, tries=40, lo=1, hi=300, avoid=()):
    """A 1- or 2-hop chain from a usable source to a set of answers (fams, types, source, answers);
    avoid: first-hop families not to use (release years before a filter on release years)."""
    for _ in range(tries):
        two_hop = (ctx.rng.random() < 0.35) if two is None else two
        if ctx.kind == "metaqa":
            f = ctx.choose_fam([x for x in MQ_FAMILIES if x not in avoid])
            if two_hop:
                f2 = ctx.choose_fam(["directed_by", "written_by", "starred_actors", "in_language", "has_genre"])
                fams, types = [f, f2], ["movie", MQ_FAMILIES[f2][1]]
            else:
                fams, types = [f], ["movie"]
        else:
            t1 = t_end if (t_end and not two_hop) else ctx.rng.choice(["drug", "disease", "gene/protein",
                                                                       "effect/phenotype"])
            f1 = ctx.rng.choice(ctx.fams_of(t1))
            fams, types = [f1], [t1]
            if two_hop:
                f2 = ctx.rng.choice([x for x in ctx.fams_of(t1) if x != f1])
                fams, types = [f1, f2], [t1, ctx.other(f2, t1)]
        if t_end and types[-1] != t_end:
            continue
        src = ctx.pick(ctx.other(fams[0], types[0]))
        if src is None:
            continue
        cur = ctx.nb(src, fams[0], types[0])
        if ctx.kind == "metaqa":
            cur.discard(src)
        if len(fams) == 2:
            if not 1 <= len(cur) <= 30:
                continue
            nxt = set()
            for u in cur:
                nxt |= ctx.nb(u, fams[1], types[1])
            nxt.discard(src)
            cur = nxt
        if lo <= len(cur) <= hi:
            return fams, types, src, cur
    return None


def _chain_prog(ctx, fams, types, src):
    prog = [dict(op="hop", seed=ctx.G.names[src], fam=fams[0], type=types[0])]
    if len(fams) == 2:
        prog.append(dict(op="hop", src=0, fam=fams[1], type=types[1]))
    return prog


def _counts(ctx, nodes, fam, ct):
    return {u: len(ctx.nb(u, fam, ct)) for u in nodes}


def _bio_set_phrase(ctx, fams, types, src):
    return "the %s that %s" % (PLURAL[types[-1]], bio_chain(ctx, fams, types, src, plural=True))


def gen_rank(ctx, comparative):
    """superlative (most / fewest / latest / earliest) and comparative (more / fewer than N, after / before Y)."""
    if ctx.kind == "metaqa" and ctx.rng.random() < 0.5:                       # release years
        got = _chain(ctx, two=False, lo=3, hi=60, avoid=("release_year",))
        if got is None:
            return None
        fams, types, src, nodes = got
        years = {u: release_years(ctx.G, u) for u in nodes}
        if sum(1 for y in years.values() if y) < 3:
            return None
        m = mq_chain(ctx, fams, types, src)
        prog = _chain_prog(ctx, fams, types, src)
        if not comparative:
            op = ctx.rng.choice(["latest", "earliest"])
            prog.append(dict(op=op, src=0))
            q = "which movie %s was released %s" % (m[len("movies "):], "most recently" if op == "latest" else "earliest")
        else:
            op = ctx.rng.choice(["after", "before"])
            ys = sorted({y for v in years.values() for y in v})
            if len(ys) < 2:
                return None
            yv = ctx.rng.choice(ys[:-1]) if op == "after" else ctx.rng.choice(ys[1:])
            prog.append(dict(op=op, src=0, year=yv))
            q = "which %s were released %s %d" % (m, op, yv)
        kind = "%s:year" % op
    else:
        table = MQ_COUNT if ctx.kind == "metaqa" else BIO_COUNT
        st, fc = ctx.rng.choice(sorted(table))
        ct, phrase = table[(st, fc)][:2]
        phrase_pl = table[(st, fc)][2] if len(table[(st, fc)]) > 2 else phrase
        if ctx.kind == "metaqa" and st == "person":
            mv = ctx.pick("movie")
            if mv is None:
                return None
            nodes = ctx.nb(mv, fc, "person")
            fams, types, src = [fc], ["person"], mv
        else:
            got = _chain(ctx, t_end=st, lo=3, hi=100)
            if got is None:
                return None
            fams, types, src, nodes = got
        if not 3 <= len(nodes) <= 100:
            return None
        cnt = _counts(ctx, nodes, fc, ct)
        vals = sorted(cnt.values())
        prog = _chain_prog(ctx, fams, types, src)
        if not comparative:
            op = ctx.rng.choice(["most", "fewest"])
            best = vals[-1] if op == "most" else vals[0]
            if best == 0 or sum(1 for v in vals if v == best) != 1 or (op == "fewest" and vals[0] == 0):
                return None
            prog.append(dict(op=op, src=len(prog) - 1, count_fam=fc, count_type=ct))
            cmp = "the " + op
            tail = ("name the one " if ctx.kind == "primekg" else "") + phrase.format(cmp=cmp)
        else:
            op = ctx.rng.choice(["more", "fewer"])
            cands = [v for v in sorted(set(vals)) if (op == "more" and 0 < sum(1 for x in vals if x > v) < len(vals))
                     or (op == "fewer" and 0 < sum(1 for x in vals if x < v) < len(vals))]
            if not cands or (op == "fewer" and vals[0] == 0):
                return None
            n = ctx.rng.choice(cands)
            prog.append(dict(op=op, src=len(prog) - 1, count_fam=fc, count_type=ct, n=n))
            cmp = "%s than %d" % (op, n)
            tail = ("name those " if ctx.kind == "primekg" else "") + phrase_pl.format(cmp=cmp)
        if ctx.kind == "primekg":
            q = "Among %s, %s." % (_bio_set_phrase(ctx, fams, types, src), tail)
        elif st == "person":
            q = "among the %s of %s, %s" % (MQ_ROLE_OF[fc], ctx.ent(src), tail)
        else:
            q = "among the %s, %s" % (mq_chain(ctx, fams, types, src), tail)
        kind = "%s:%s>%s" % (op, st, fc)
    k, gold = ctx.gold(prog)
    if not 1 <= len(gold) <= (MAX_SET if comparative else 3):     # a superlative has one answer, or a tie of 2-3
        return None
    return dict(question=q, program=prog, source=src, template="%s:%s" % ("comparative" if comparative else
                                                                          "superlative", kind))


def gen_count(ctx):
    got = _chain(ctx, lo=1, hi=100)
    if got is None:
        return None
    fams, types, src = got[:3]
    prog = _chain_prog(ctx, fams, types, src) + [dict(op="count", src=len(fams) - 1)]
    if ctx.kind == "primekg":
        q = "How many %s %s?" % (PLURAL[types[-1]], bio_chain(ctx, fams, types, src, plural=True))
    elif len(fams) == 1:
        q = MQ_COUNT_Q[fams[0]].format(e=ctx.ent(src))
    else:
        if fams[1] not in MQ_COUNT2:
            return None
        q = MQ_COUNT2[fams[1]].format(m="the " + mq_chain(ctx, fams[:1], types[:1], src))
    return dict(question=q, program=prog, source=src, template="count:%s" % ">".join(fams))


def gen_verify(ctx):
    got = _chain(ctx, lo=1, hi=200)
    if got is None:
        return None
    fams, types, src, ans = got
    t = types[-1]
    if ctx.rng.random() < 0.5:
        cand = sorted(u for u in ans if ctx.usable(u) and u != src)
        label = "yes"
    else:
        pool = ctx.of_type.get(t) or []
        cand = [ctx.rng.choice(pool) for _ in range(20)] if pool else []
        cand = sorted({u for u in cand if u not in ans and u != src and ctx.G.indptr[u + 1] > ctx.G.indptr[u]})
        label = "no"
    if not cand:
        return None
    b = ctx.rng.choice(cand)
    if not ctx.distinct(b, src):
        return None
    prog = _chain_prog(ctx, fams, types, src) + [dict(op="verify", src=len(fams) - 1, entity=ctx.G.names[b])]
    if ctx.kind == "primekg":
        q = "Is %s %s that %s?" % (ctx.ent(b), _art(t), bio_chain(ctx, fams, types, src))
    elif len(fams) == 1:
        q = MQ_VERIFY[fams[0]].format(p=ctx.ent(src), m=ctx.ent(b))
    else:
        if fams[1] not in MQ_VERIFY2:
            return None
        q = MQ_VERIFY2[fams[1]].format(x=ctx.ent(b), c=MQ_MOVIE[fams[0]].format(e=ctx.ent(src)))
    return dict(question=q, program=prog, source=src, template="verify:%s:%s" % (">".join(fams), label))


def generate(ctx, qtype):
    if qtype in ("conjunction", "difference", "union"):
        return gen_setop(ctx, qtype)
    if qtype == "bridge":
        return gen_bridge(ctx)
    if qtype in ("superlative", "comparative"):
        return gen_rank(ctx, qtype == "comparative")
    if qtype == "count":
        return gen_count(ctx)
    return gen_verify(ctx)


def build(G, kind, per_type=1700, seed=0, frac=(0.7, 0.1, 0.2), verbose=True, max_tries=60):
    """Items of every type, split by first topic entity. Returns (items by split, stats)."""
    ctx = Ctx(G, kind, seed)
    rows, stats, seen = [], collections.Counter(), set()
    for qt in QTYPES:
        got, tries = 0, 0
        while got < per_type and tries < per_type * max_tries:
            tries += 1
            g = generate(ctx, qt)
            if g is None:
                stats["rejected %s" % qt] += 1
                continue
            if g["question"].lower() in seen:
                stats["duplicate %s" % qt] += 1
                continue
            k, gold = ctx.gold(g["program"])
            if not gold or (k == "set" and len(gold) > MAX_SET):
                stats["empty or large gold %s" % qt] += 1
                continue
            seen.add(g["question"].lower())
            rows.append(dict(g, qtype=qt, gold=gold, answer_kind=k))
            got += 1
        stats["kept %s" % qt] = got
        if verbose:
            print("  %-12s %5d kept after %6d tries" % (qt, got, tries))
    rng = random.Random(seed + 1)
    srcs = sorted({r["source"] for r in rows})
    rng.shuffle(srcs)
    n = len(srcs)
    cut1, cut2 = int(frac[0] * n), int((frac[0] + frac[1]) * n)
    split_of = {s: ("train" if i < cut1 else "dev" if i < cut2 else "test") for i, s in enumerate(srcs)}
    out = {"train": [], "dev": [], "test": []}
    pfx = "bo" if kind == "primekg" else "mo"
    for k, r in enumerate(rows):
        sp = split_of[r["source"]]
        gid = "%s-%s-%d" % (pfx, sp, k)
        out[sp].append(dict(id=gid, dataset=DATASET[kind], split=sp, qtype=r["qtype"], depth=hop_steps(r["program"]),
                            question=r["question"], source=G.names[r["source"]],
                            source_type=G.type_of(r["source"]), gold=r["gold"], answer_kind=r["answer_kind"],
                            program=r["program"], sig=None, chain=[], group=gid, template=r["template"]))
    return out, dict(stats)


def ops_summary(items):
    c = collections.Counter((it["split"], it["qtype"]) for it in items)
    return {"%s/%s" % k: v for k, v in sorted(c.items())}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--kind", choices=["primekg", "metaqa"], required=True)
    ap.add_argument("--graph", required=True, help="typed graph (.npz) of PrimeKG or of the MetaQA KB")
    ap.add_argument("--out", default="s3data")
    ap.add_argument("--per-type", type=int, default=1700)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    from adaptive.graph import TypedGraph
    G = TypedGraph.load(a.graph)
    out, st = build(G, a.kind, a.per_type, a.seed)
    name = DATASET[a.kind]
    allit = []
    for split, items in out.items():
        write_jsonl(items, os.path.join(a.out, name, split + ".jsonl"))
        allit += items
    info = dict(counts=ops_summary(allit), depths=summary(allit), stats=st, per_type=a.per_type, seed=a.seed)
    with open(os.path.join(a.out, name, "build_info.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(json.dumps(info["counts"], indent=1))
    print("written: %s" % os.path.join(a.out, name))


if __name__ == "__main__":
    main()
