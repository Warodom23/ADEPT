# -*- coding: utf-8 -*-
"""h-hop typed execution with path-count votes: BRACED's bridge vote generalised to any depth.

A plan with h hops is a list of Hop(target_type, relations). Starting from the seed entities,
every hop keeps the neighbours of the current frontier that have the requested type (and,
when given, are reached through one of the requested relations). Each node of a layer gets a
weight:
  layer 1      1 for every node reached (the seed set is a set, as in BRACED);
  layer i > 1  votes="paths": sum of the weights of its predecessors = number of distinct
               paths from layer 1; votes="last": number of distinct predecessors.
The candidates are the last layer ranked by (-weight, id as str). For h = 2 both modes give
exactly BRACED's bridge-vote ranking (make_vote_traversal in common/braced_env.py).

Intermediate frontiers can be capped (max_frontier: keep the best-weighted nodes, ties by
id), which bounds the cost of deep plans. trace=True keeps one best predecessor per node,
so every answer can be shown with a concrete path through the graph.

Seeds and answers follow the benchmark's convention (exclude_seeds):
  False     the seeds may be answers (BRACED as published);
  True      the seeds are removed from the answers (BioHopR and the generated 3-hop set);
  "layers"  the seeds are removed from every layer, so no path returns to a seed (MetaQA: with
            the gold path, this reproduces 99.99% of the 2- and 3-hop test answer sets exactly).

Learned relations (adaptive/relscore.py): a hop built with choose=True has no relations yet. With
chooser=f, execute() calls f(hop, names, frontier) with the names of the relations that connect the
current frontier to nodes of the hop's type, and keeps the edges of the relations f returns (None =
a type-only hop). The choice of every hop is returned in "chosen".
"""
import time

import numpy as np


class Hop(object):
    __slots__ = ("target_type", "relations", "text", "choose", "ctx")

    def __init__(self, target_type, relations=None, text="", choose=False, ctx=None):
        self.target_type = target_type
        self.relations = list(relations) if relations else None
        self.text = text
        self.choose = bool(choose)        # relations picked during execution (learned relations)
        self.ctx = dict(ctx) if ctx else {}   # what the relation scorer reads: masked text, previous type

    def as_dict(self):
        d = dict(target_type=self.target_type, relations=self.relations, text=self.text)
        if self.choose:
            d["choose"] = True
        return d

    def __repr__(self):
        return "Hop(%r, %r%s)" % (self.target_type, self.relations, ", choose" if self.choose else "")


def execute(G, seeds, hops, votes="paths", max_frontier=None, trace=False, exclude_seeds=False, chooser=None):
    """Run a plan on TypedGraph G.

    seeds  node positions (None values are ignored)
    hops   list of Hop
    exclude_seeds  False, True (drop the seeds from the candidates) or "layers" (from every layer)
    chooser  f(hop, relation names at the frontier, frontier) -> relation names or None, for hops with
             choose=True
    Returns dict: ranked (node positions), score (weight of each ranked node), layer_sizes,
    capped (per hop), pred (with trace: one dict per hop, node -> best predecessor), chosen
    (per hop: the relations a chooser picked, else None), seconds.
    """
    t0 = time.time()
    if exclude_seeds not in (False, True, "layers"):
        raise ValueError("exclude_seeds must be False, True or 'layers', not %r" % (exclude_seeds,))
    F = np.unique(np.asarray([s for s in seeds if s is not None], dtype=np.int64))
    S0 = F.copy()
    w = np.ones(len(F), dtype=np.float64)
    sizes, capped, preds, chosen = [int(len(F))], [], [], []
    for i, hop in enumerate(hops):
        if len(F) == 0:
            sizes.append(0)
            capped.append(False)
            preds.append({})
            chosen.append(None)
            continue
        starts = G.indptr[F]
        lens = G.indptr[F + 1] - starts
        tot = int(lens.sum())
        if tot == 0:
            F, w = np.zeros(0, np.int64), np.zeros(0)
            sizes.append(0)
            capped.append(False)
            preds.append({})
            chosen.append(None)
            continue
        e = np.repeat(starts - np.cumsum(lens) + lens, lens) + np.arange(tot, dtype=np.int64)
        src = np.repeat(F, lens)
        wsrc = np.repeat(w, lens)
        dst = G.nbr[e].astype(np.int64)
        ok = G.type_mask(hop.target_type)[G.node_type[dst]]
        rels = hop.relations
        pick = None
        if not rels and getattr(hop, "choose", False) and chooser is not None:
            present = np.unique(G.rel[e[ok]])          # relations from the frontier to nodes of the hop's type
            pick = chooser(hop, [G.rel_names[int(r)] for r in present], F)
            rels = list(pick) if pick else None
        chosen.append(list(pick) if pick else None)
        if rels:
            ok &= G.rel_mask(rels)[G.rel[e]]
            src, dst, wsrc = src[ok], dst[ok], wsrc[ok]
            if len(src) > 1:          # one edge per (node, neighbour) pair after the relation filter
                keep = np.ones(len(src), dtype=bool)
                keep[1:] = (src[1:] != src[:-1]) | (dst[1:] != dst[:-1])
                src, dst, wsrc = src[keep], dst[keep], wsrc[keep]
        else:
            ok &= G.first[e]
            src, dst, wsrc = src[ok], dst[ok], wsrc[ok]
        contrib = np.ones(len(dst)) if (i == 0 or votes == "last") else wsrc
        acc = np.bincount(dst, weights=contrib, minlength=G.n)
        nodes = np.nonzero(acc)[0]
        if exclude_seeds == "layers" and len(nodes) and len(S0):
            nodes = nodes[~np.isin(nodes, S0)]
        wn = acc[nodes]
        last = i == len(hops) - 1
        if i == 0 or (votes == "last" and not last):
            wn = np.ones(len(nodes))
        cap = False
        if max_frontier and not last and len(nodes) > max_frontier:
            o = np.lexsort((G.lex[nodes], -wn))[:max_frontier]
            nodes, wn = np.sort(nodes[o]), None
            cap = True
            wn = (np.ones(len(nodes)) if (i == 0 or votes == "last") else acc[nodes])
        if trace:
            o = np.lexsort((G.lex[src], -wsrc, dst))
            d_s, s_s = dst[o], src[o]
            firstpos = np.ones(len(d_s), dtype=bool)
            firstpos[1:] = d_s[1:] != d_s[:-1]
            preds.append(dict(zip(d_s[firstpos].tolist(), s_s[firstpos].tolist())))
        else:
            preds.append({})
        F, w = nodes, wn
        sizes.append(int(len(F)))
        capped.append(cap)
    if exclude_seeds and len(F):
        keep = ~np.isin(F, S0)
        F, w = F[keep], w[keep]
    if len(F):
        o = np.lexsort((G.lex[F], -w))
        ranked, score = F[o], w[o]
    else:
        ranked, score = np.zeros(0, np.int64), np.zeros(0)
    return dict(ranked=ranked, score=score, layer_sizes=sizes, capped=capped, pred=preds, chosen=chosen,
                seconds=time.time() - t0)


def path_of(res, node, seeds=None):
    """One best path seed -> ... -> node from a trace=True result (list of node positions)."""
    path = [int(node)]
    for p in reversed(res["pred"]):
        prev = p.get(path[-1])
        if prev is None:
            break
        path.append(int(prev))
    return list(reversed(path))


def braced_two_hop(G, seed_positions, bridge_type, target_type):
    """BRACED's bridge-vote traversal (no bridge cap) on TypedGraph: (hop1 set, ranked, votes)."""
    r = execute(G, seed_positions, [Hop(bridge_type), Hop(target_type)], votes="paths")
    F1 = execute(G, seed_positions, [Hop(bridge_type)])["ranked"]
    return set(F1.tolist()), r["ranked"].tolist(), r["score"].tolist()
