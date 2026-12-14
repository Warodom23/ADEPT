# -*- coding: utf-8 -*-
"""Plans with branches and operations: steps written as sub-queries (Study 3, Python 3.8+).

A plan is still one JSON list of sub-queries from one LLM call. Each sub-query is one step, and
its result is a set of nodes (with path-count scores), a number or yes/no:

  hop       one typed hop, from the entity the step names (a new branch) or from an earlier step:
            "those drugs" / "them" = the previous step, "the drugs in step 2" = step 2
  and       "Keep the drugs that are in both step 1 and step 2."              intersection
  or        "Combine the drugs of step 1 and step 2."                         union
  minus     "Remove the drugs of step 2 from step 1."                        difference
  most      "Keep the drug among them with the most side effects."           argmax of a neighbour count
  fewest    ... "with the fewest side effects"                               argmin of a neighbour count
  more      "Keep the drugs among them with more than 20 side effects."      neighbour count > N
  fewer     ... "with fewer than 5 side effects"                             neighbour count < N
  after     "Keep the movies among them released after 2005."                release year > Y (MetaQA)
  before    ... "released before 1990"                                       release year < Y
  latest    "Keep the most recent movie among them."                         highest release year
  earliest  "Keep the earliest movie among them."                            lowest release year
  count     "Count them."                                                     number of nodes
  verify    "Check whether Aspirin is among them."                           yes / no

A plan with no operation and no "step N" reference is a chain: parse_program() then returns
plan.build_plan() unchanged and run_program() executes it with executor.execute(), so every
linear result of Study 3 is unchanged.

Gold programs of the generated question sets use the same steps, with names and relation
families instead of node positions and relation names (steps_from_gold).
"""
import re

import numpy as np

from .executor import Hop, execute
from .plan import _as_set, _mask, _target, build_plan

# ---------------------------------------------------------------- cues
STEP_REF = re.compile(r"\bsteps?\s+(\d+)((?:\s*(?:,|and|&)\s*(?:step\s+)?\d+)*)", re.I)
BACKREF = re.compile(r"\b(?:those|these|them|they|their|the previous (?:step|results?|ones?))\b", re.I)
OPS = [   # checked in this order; the first match decides the step's operation
    ("count", re.compile(r"^\W*(?:count|how many)\b|\bcount (?:the|those|them|these|all)\b", re.I)),
    ("verify", re.compile(r"\b(?:check|verify|determine) (?:whether|if)\b", re.I)),
    ("latest", re.compile(r"\b(?:most recent(?:ly)?|latest|newest)\b", re.I)),
    ("earliest", re.compile(r"\b(?:earliest|oldest|least recent)\b", re.I)),
    ("after", re.compile(r"\breleased (?:after|since|later than)\s+(\d{4})\b", re.I)),
    ("before", re.compile(r"\breleased (?:before|earlier than|prior to)\s+(\d{4})\b", re.I)),
    ("and", re.compile(r"\bboth\b|\bin common\b|\bintersect", re.I)),
    ("minus", re.compile(r"\bremove\b|\bexclud\w*|\bexcept\b|\bnot (?:in|among|found in)\b", re.I)),
    ("or", re.compile(r"\bcombine\b|\bunion\b|\beither\b|\bmerge\b", re.I)),
    ("most", re.compile(r"\b(?:the )?(?:most|largest number of|highest number of)\b", re.I)),
    ("fewest", re.compile(r"\b(?:the )?(?:fewest|least|smallest number of|lowest number of)\b", re.I)),
    ("more", re.compile(r"\b(?:more|greater) than (\d+)\b", re.I)),
    ("fewer", re.compile(r"\b(?:fewer|less) than (\d+)\b", re.I)),
]
SET_OPS = ("and", "or", "minus")
COUNT_FILTERS = ("most", "fewest", "more", "fewer")
YEAR_FILTERS = ("after", "before", "latest", "earliest")
FILTERS = COUNT_FILTERS + YEAR_FILTERS


def step_refs(text):
    """1-based step numbers named in a sub-query, in order ("steps 1 and 2", "step 1 and step 3")."""
    out = []
    for m in STEP_REF.finditer(text or ""):
        for x in [m.group(1)] + re.findall(r"\d+", m.group(2) or ""):
            if int(x) not in out:
                out.append(int(x))
    return out


def op_of(text):
    for name, rx in OPS:
        m = rx.search(text or "")
        if m:
            return name, m
    return "hop", None


def is_program(sub_queries):
    """True when some sub-query has an operation or names an earlier step."""
    return any(op_of(s)[0] != "hop" or step_refs(s) for s in sub_queries)


# ---------------------------------------------------------------- parsing
def _seeds_in(text, G, lexicon, matcher, max_e):
    s = matcher.bracketed(text) if lexicon.name == "metaqa" else []
    return s or matcher.extract(text, max_e=max_e)


def _first_type_after(lexicon, text, pos):
    for p, t, _ in lexicon.types_in(text):
        if p >= pos:
            return t
    return None


def parse_program(sub_queries, G, lexicon, matcher, relations="cue", max_e=3):
    """dict(chain=True, plan=build_plan(...)) for chains, else dict(chain=False, steps=[...], notes).

    A step is a dict with "op" and, by operation: src (index of the step it reads), seeds
    (node positions, branch starts), hop (Hop), args (two step indices), count_type,
    count_rels, n, year, entity (node position), type (canonical type of a set result)."""
    sqs = [s.strip() for s in (sub_queries or []) if isinstance(s, str) and s.strip()]
    if not is_program(sqs):
        return dict(chain=True, plan=build_plan(sqs, G, lexicon, matcher, relations=relations, max_e=max_e))
    steps, notes = [], []

    def src_of(k, text):
        refs = [r - 1 for r in step_refs(text) if 0 < r <= k]
        if refs:
            return refs
        return [k - 1] if k > 0 else []

    def rels_for(text, prev, target):
        if relations == "off":
            return None, []
        r, fams, _ = lexicon.hop_relations(text, prev, target)
        return r, fams

    for k, sq in enumerate(sqs):
        op, m = op_of(sq)
        refs = src_of(k, sq)
        if op == "hop":
            explicit = bool(step_refs(sq)) or bool(BACKREF.search(sq))
            seeds = [] if (explicit and k > 0) else _seeds_in(sq, G, lexicon, matcher, max_e)
            if k > 0 and not seeds and not refs:
                notes.append("step %d: no entity and no earlier step" % (k + 1))
            if seeds and not (explicit and k > 0):
                src, prev = None, lexicon.roles(G, seeds[0])
                masked = _mask(sq, [G.names[s] for s in seeds])
            else:
                seeds = []
                src = refs[0] if refs else None
                prev = steps[src]["type"] if src is not None and steps[src].get("type") else {""}
                masked = sq
            found = lexicon.types_in(masked)
            if not found:
                notes.append("step %d names no answer type: %r" % (k + 1, sq))
                steps.append(dict(op="hop", src=src, seeds=seeds, hop=None, type=None, text=sq))
                continue
            target = _target(masked, found)
            rels, fams = rels_for(masked, prev, target)
            if src is None and seeds and len(fams) > 1:
                # a seed that plays several roles (a disease with indication edges also plays effect/phenotype):
                # keep the cued families that fit the seed's own type, when there are any
                own = G.type_of(seeds[0])
                byname = {f["name"]: f for f in lexicon.families}
                fit = [f for f in fams if any(lexicon._compatible(own, x) for p in byname[f]["pairs"] for x in p)]
                if fit and len(fit) < len(fams):
                    fams = fit
                    rels = sorted({r for f in fit for r in byname[f]["rels"]})
            steps.append(dict(op="hop", src=src, seeds=seeds, hop=Hop(target, rels, sq), type=target, fams=fams,
                              text=sq))
        elif op in SET_OPS:
            args = refs[:2] if len(refs) >= 2 else ([k - 2, k - 1] if k >= 2 else refs)
            base = re.search(r"\bfrom\s+step\s+(\d+)", sq, re.I)          # "Remove ... of step 2 from step 1"
            if op == "minus" and base and len(args) == 2 and int(base.group(1)) - 1 in args:
                b = int(base.group(1)) - 1
                args = [b, [x for x in args if x != b][0]]
            t = steps[args[0]]["type"] if args and steps[args[0]].get("type") else None
            steps.append(dict(op=op, args=args, type=t, text=sq))
        elif op in COUNT_FILTERS:
            src = refs[0] if refs else k - 1
            st = steps[src]["type"] if src >= 0 and steps[src].get("type") else None
            ct = _first_type_after(lexicon, sq, m.end() if op in ("more", "fewer") else m.start())
            crels, cfams = rels_for(sq, st or {""}, ct) if ct else (None, [])
            n = int(m.group(1)) if op in ("more", "fewer") else None
            steps.append(dict(op=op, src=src, count_type=ct, count_rels=crels, count_fams=cfams, n=n, type=st,
                              text=sq))
        elif op in YEAR_FILTERS:
            src = refs[0] if refs else k - 1
            st = steps[src]["type"] if src >= 0 and steps[src].get("type") else None
            year = int(m.group(1)) if op in ("after", "before") else None
            steps.append(dict(op=op, src=src, year=year, type=st, text=sq))
        elif op == "count":
            steps.append(dict(op=op, src=refs[0] if refs else k - 1, type=None, text=sq))
        elif op == "verify":
            ent = _seeds_in(sq, G, lexicon, matcher, 1)
            steps.append(dict(op=op, src=refs[0] if refs else k - 1, entity=ent[0] if ent else None, type=None,
                              text=sq))
    return dict(chain=False, steps=steps, notes=notes)


# ---------------------------------------------------------------- execution
def _expand(G, nodes, w, hop, first, votes="paths"):
    """One typed hop from nodes with weights w, exactly as one hop of executor.execute (first: the
    nodes are seeds, every node reached weighs 1)."""
    if len(nodes) == 0:
        return np.zeros(0, np.int64), np.zeros(0)
    starts = G.indptr[nodes]
    lens = G.indptr[nodes + 1] - starts
    tot = int(lens.sum())
    if tot == 0:
        return np.zeros(0, np.int64), np.zeros(0)
    e = np.repeat(starts - np.cumsum(lens) + lens, lens) + np.arange(tot, dtype=np.int64)
    src = np.repeat(nodes, lens)
    wsrc = np.repeat(w, lens)
    dst = G.nbr[e].astype(np.int64)
    ok = G.type_mask(hop.target_type)[G.node_type[dst]]
    if hop.relations:
        ok &= G.rel_mask(hop.relations)[G.rel[e]]
        src, dst, wsrc = src[ok], dst[ok], wsrc[ok]
        if len(src) > 1:
            keep = np.ones(len(src), dtype=bool)
            keep[1:] = (src[1:] != src[:-1]) | (dst[1:] != dst[:-1])
            src, dst, wsrc = src[keep], dst[keep], wsrc[keep]
    else:
        ok &= G.first[e]
        src, dst, wsrc = src[ok], dst[ok], wsrc[ok]
    contrib = np.ones(len(dst)) if (first or votes == "last") else wsrc
    acc = np.bincount(dst, weights=contrib, minlength=G.n)
    out = np.nonzero(acc)[0]
    return out, (np.ones(len(out)) if first else acc[out])


def neighbour_counts(G, nodes, ttype, rels):
    """Distinct neighbours of each node of a type through relations (type-only when rels is None)."""
    out = np.zeros(len(nodes))
    for i, u in enumerate(nodes):
        out[i] = len(G.neighbors(int(u), ttype, rels))
    return out


def release_years(G, u):
    """Release years of a MetaQA movie node (its neighbours through release_year)."""
    ys = []
    for v in G.neighbors(int(u), "year", ["release_year", "inv_release_year"]).tolist():
        try:
            ys.append(int(G.names[v]))
        except ValueError:
            pass
    return ys


def _drop(nodes, score, banned):
    if len(nodes) == 0 or len(banned) == 0:
        return nodes, score
    keep = ~np.isin(nodes, banned)
    return nodes[keep], score[keep]


def run_program(G, parsed, exclude_seeds=False, votes="paths", max_frontier=None):
    """Execute a parsed plan. Returns dict(kind="set"|"count"|"verify", ranked, score, layer_sizes,
    hops, step_sizes, notes). Chains go through executor.execute unchanged. A set result is
    ranked by (-score, name order); a count or yes/no result is a one-element list of strings."""
    if parsed.get("chain"):
        pl = parsed["plan"]
        res = execute(G, pl["seeds"], pl["hops"], votes=votes, max_frontier=max_frontier,
                      exclude_seeds=exclude_seeds)
        return dict(kind="set", ranked=res["ranked"], score=res["score"], layer_sizes=res["layer_sizes"],
                    hops=pl["hops"], step_sizes=res["layer_sizes"][1:], notes=list(pl.get("notes", [])))
    steps = parsed["steps"]
    topic = np.unique(np.asarray([s for st in steps if st["op"] == "hop" for s in st.get("seeds", [])],
                                 dtype=np.int64))
    layers = exclude_seeds == "layers"
    final_rule = exclude_seeds is True
    res, notes = [], list(parsed.get("notes", []))
    empty = (np.zeros(0, np.int64), np.zeros(0))
    last = len(steps) - 1

    def get(i):
        if i is None or i < 0 or i >= len(res) or res[i] is None or res[i][0] == "scalar":
            return empty
        return res[i][1], res[i][2]

    for k, st in enumerate(steps):
        op = st["op"]
        if op == "hop":
            if st.get("hop") is None:
                res.append(("set",) + empty)
                continue
            if st.get("src") is None:
                nodes = np.unique(np.asarray([s for s in st.get("seeds", []) if s is not None], dtype=np.int64))
                out, w = _expand(G, nodes, np.ones(len(nodes)), st["hop"], first=True, votes=votes)
            else:
                nodes, w = get(st["src"])
                out, w = _expand(G, nodes, w, st["hop"], first=False, votes=votes)
            if layers:
                out, w = _drop(out, w, topic)
            res.append(("set", out, w))
        elif op in SET_OPS:
            if len(st.get("args") or []) < 2:
                notes.append("step %d: %s needs two earlier steps" % (k + 1, op))
                res.append(("set",) + empty)
                continue
            (a, wa), (b, wb) = get(st["args"][0]), get(st["args"][1])
            if op == "and":
                m = np.isin(a, b)
                nb = dict(zip(b.tolist(), wb.tolist()))
                out = a[m]
                w = wa[m] * np.asarray([nb[int(u)] for u in out]) if len(out) else np.zeros(0)
            elif op == "minus":
                m = ~np.isin(a, b)
                out, w = a[m], wa[m]
            else:
                acc = {}
                for u, x in list(zip(a.tolist(), wa.tolist())) + list(zip(b.tolist(), wb.tolist())):
                    acc[u] = acc.get(u, 0.0) + x
                out = np.asarray(sorted(acc), dtype=np.int64)
                w = np.asarray([acc[u] for u in out.tolist()])
            res.append(("set", out, w))
        elif op in FILTERS:
            nodes, w = get(st.get("src"))
            if final_rule and k == last:
                nodes, w = _drop(nodes, w, topic)
            if op in COUNT_FILTERS:
                if not st.get("count_type"):
                    notes.append("step %d: no type to count" % (k + 1))
                    res.append(("set",) + empty)
                    continue
                c = neighbour_counts(G, nodes, st["count_type"], st.get("count_rels"))
                if op in ("most", "fewest") and len(c):
                    best = c.max() if op == "most" else c.min()
                    m = c == best
                elif op in ("more", "fewer") and st.get("n") is None:      # e.g. a skeleton filled from a question with no number
                    notes.append("step %d: %s needs a number" % (k + 1, op))
                    m = np.zeros(len(nodes), bool)
                elif op == "more":
                    m = c > st["n"]
                elif op == "fewer":
                    m = c < st["n"]
                else:
                    m = np.zeros(0, bool)
                res.append(("set", nodes[m], c[m]))
            else:
                ys = [release_years(G, u) for u in nodes.tolist()]
                has = np.asarray([bool(y) for y in ys], dtype=bool)
                hi = np.asarray([max(y) if y else 0 for y in ys], dtype=float)
                lo = np.asarray([min(y) if y else 0 for y in ys], dtype=float)
                if op in ("after", "before") and st.get("year") is None:
                    notes.append("step %d: %s needs a year" % (k + 1, op))
                    m = np.zeros(len(nodes), bool)
                elif op == "after":
                    m = has & (hi > st["year"])
                elif op == "before":
                    m = has & (lo < st["year"])
                elif op == "latest":
                    m = has & (hi == (hi[has].max() if has.any() else -1))
                else:
                    m = has & (lo == (lo[has].min() if has.any() else -1))
                res.append(("set", nodes[m], np.ones(int(m.sum()))))      # a filtered set: every member weighs 1
        elif op == "count":
            nodes, _ = get(st.get("src"))
            if final_rule:
                nodes, _ = _drop(nodes, np.zeros(len(nodes)), topic)
            res.append(("scalar", str(int(len(nodes)))))
        elif op == "verify":
            nodes, _ = get(st.get("src"))
            if final_rule:
                nodes, _ = _drop(nodes, np.zeros(len(nodes)), topic)
            ent = st.get("entity")
            res.append(("scalar", "yes" if ent is not None and ent in set(nodes.tolist()) else "no"))
        else:
            notes.append("step %d: unknown operation %r" % (k + 1, op))
            res.append(("set",) + empty)
    hops = [st["hop"] for st in steps if st["op"] == "hop" and st.get("hop") is not None]
    sizes = [int(len(r[1])) if r[0] == "set" else 1 for r in res]
    first_seeds = next((len(st.get("seeds", [])) for st in steps if st["op"] == "hop" and st.get("src") is None), 0)
    if not res:
        return dict(kind="set", ranked=empty[0], score=empty[1], layer_sizes=[first_seeds], hops=hops,
                    step_sizes=[], notes=notes)
    fin = res[-1]
    if fin[0] == "scalar":
        return dict(kind="count" if steps[-1]["op"] == "count" else "verify", ranked=[fin[1]], score=[1.0],
                    layer_sizes=[first_seeds] + sizes, hops=hops, step_sizes=sizes, notes=notes)
    nodes, w = fin[1], fin[2]
    if final_rule:
        nodes, w = _drop(nodes, w, topic)
    if len(nodes):
        o = np.lexsort((G.lex[nodes], -w))
        nodes, w = nodes[o], w[o]
    return dict(kind="set", ranked=nodes, score=w, layer_sizes=[first_seeds] + sizes, hops=hops, step_sizes=sizes,
                notes=notes)


# ---------------------------------------------------------------- gold programs
def steps_from_gold(program, G, name_pos, family_rels):
    """Gold program (names, families) -> steps (node positions, relation names). name_pos maps a
    lower-cased name to a node position; MetaQA names are looked up exactly first."""
    def pos(nm):
        if nm in G.idx:
            return G.idx[nm]
        return name_pos.get(str(nm).lower().strip())
    steps = []
    for g in program:
        op = g["op"]
        if op == "hop":
            hop = Hop(g["type"], family_rels.get(g["fam"]))
            if g.get("seed") is not None:
                p = pos(g["seed"])
                steps.append(dict(op="hop", src=None, seeds=[p] if p is not None else [], hop=hop, type=g["type"],
                                  fams=[g["fam"]]))
            else:
                steps.append(dict(op="hop", src=g["src"], seeds=[], hop=hop, type=g["type"], fams=[g["fam"]]))
        elif op in SET_OPS:
            steps.append(dict(op=op, args=list(g["args"]), type=steps[g["args"][0]]["type"]))
        elif op in COUNT_FILTERS:
            steps.append(dict(op=op, src=g["src"], count_type=g["count_type"],
                              count_rels=family_rels.get(g["count_fam"]), count_fams=[g["count_fam"]],
                              n=g.get("n"), type=steps[g["src"]]["type"]))
        elif op in YEAR_FILTERS:
            steps.append(dict(op=op, src=g["src"], year=g.get("year"), type=steps[g["src"]]["type"]))
        elif op == "count":
            steps.append(dict(op=op, src=g["src"], type=None))
        elif op == "verify":
            steps.append(dict(op=op, src=g["src"], entity=pos(g["entity"]), type=None))
        else:
            raise ValueError("unknown gold operation %r" % op)
    return steps


def hop_steps(program):
    return sum(1 for g in program if g["op"] == "hop")


def _rels_eq(a, b):
    return sorted(set(a or [])) == sorted(set(b or []))


def program_matches(parsed, gold):
    """Exact plan: same operations, sources, seeds, hop types and relations, counted types and
    relations, numbers, years and verified entity."""
    if parsed.get("chain"):
        return False
    steps = parsed["steps"]
    if len(steps) != len(gold):
        return False
    for s, g in zip(steps, gold):
        if s["op"] != g["op"]:
            return False
        op = s["op"]
        if op == "hop":
            if s.get("hop") is None or s["hop"].target_type != g["hop"].target_type:
                return False
            if not _rels_eq(s["hop"].relations, g["hop"].relations):
                return False
            if (s.get("src") is None) != (g.get("src") is None):
                return False
            if g.get("src") is None and set(s.get("seeds") or []) != set(g.get("seeds") or []):
                return False
            if g.get("src") is not None and s["src"] != g["src"]:
                return False
        elif op in SET_OPS:
            a, b = list(s.get("args") or []), list(g.get("args") or [])
            if (sorted(a) if op != "minus" else a) != (sorted(b) if op != "minus" else b):
                return False
        elif op in COUNT_FILTERS:
            if s.get("src") != g.get("src") or s.get("count_type") != g.get("count_type"):
                return False
            if not _rels_eq(s.get("count_rels"), g.get("count_rels")) or s.get("n") != g.get("n"):
                return False
        elif op in YEAR_FILTERS:
            if s.get("src") != g.get("src") or s.get("year") != g.get("year"):
                return False
        elif op == "count":
            if s.get("src") != g.get("src"):
                return False
        elif op == "verify":
            if s.get("src") != g.get("src") or s.get("entity") != g.get("entity"):
                return False
    return True


def describe(steps, G):
    """Short readable form of steps, for records and error analysis."""
    out = []
    for k, s in enumerate(steps):
        op = s["op"]
        if op == "hop":
            h = s.get("hop")
            frm = ("[%s]" % ", ".join(G.names[x] for x in s.get("seeds") or [])) if s.get("src") is None \
                else "#%d" % (s["src"] + 1)
            out.append("%d hop %s -> %s %s" % (k + 1, frm, h.target_type if h else "?",
                                              "/".join(s.get("fams") or []) or "type-only"))
        elif op in SET_OPS:
            out.append("%d %s %s" % (k + 1, op, ",".join("#%d" % (a + 1) for a in s.get("args") or [])))
        elif op in COUNT_FILTERS:
            out.append("%d %s #%d %s%s" % (k + 1, op, (s.get("src") or 0) + 1, s.get("count_type"),
                                           "" if s.get("n") is None else " %d" % s["n"]))
        elif op in YEAR_FILTERS:
            out.append("%d %s #%d%s" % (k + 1, op, (s.get("src") or 0) + 1,
                                        "" if s.get("year") is None else " %d" % s["year"]))
        elif op == "count":
            out.append("%d count #%d" % (k + 1, (s.get("src") or 0) + 1))
        elif op == "verify":
            e = s.get("entity")
            out.append("%d verify %s in #%d" % (k + 1, G.names[e] if e is not None else "?", (s.get("src") or 0) + 1))
    return out


__all__ = ["parse_program", "run_program", "steps_from_gold", "program_matches", "is_program", "step_refs",
           "op_of", "hop_steps", "describe", "neighbour_counts", "release_years", "_as_set"]
