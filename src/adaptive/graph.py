# -*- coding: utf-8 -*-
"""Typed adjacency arrays for fast h-hop execution (Python 3.8+, numpy only).

TypedGraph is built once from the notebook's DedupKG object, so the executor walks exactly
the graph BRACED used (canonical ids, merged duplicates, both edge directions), and is then
cached as one .npz file that loads in a few seconds:

    G = TypedGraph.from_dedupkg(kg)          # kg = DedupKG.load(LOOKUPS, RELATIONS)
    G.save("cache/typed_graph.npz")
    G = TypedGraph.load("cache/typed_graph.npz")

Any other knowledge base (MetaQA, a synthetic test graph) goes through from_edges().
Edges are stored per source node, sorted by (neighbour, relation); `first` marks the first
edge of every (node, neighbour) pair, so a query that ignores relations counts each
neighbour once, as DedupKG.get_neighbors() does.
"""
import json
import os

import numpy as np


def _ranges(starts, lens):
    """Concatenation of range(s, s + l) for every (s, l), without a Python loop."""
    lens = np.asarray(lens, dtype=np.int64)
    total = int(lens.sum())
    if total == 0:
        return np.zeros(0, dtype=np.int64)
    offs = np.repeat(np.asarray(starts, dtype=np.int64) - np.cumsum(lens) + lens, lens)
    return offs + np.arange(total, dtype=np.int64)


class TypedGraph(object):
    def __init__(self, ids, names, node_type, type_names, indptr, nbr, rel, rel_names, first=None):
        self.ids = [str(x) for x in ids]
        self.names = [str(x) for x in names]
        self.node_type = np.asarray(node_type, dtype=np.int16)
        self.type_names = [str(x) for x in type_names]
        self.indptr = np.asarray(indptr, dtype=np.int64)
        self.nbr = np.asarray(nbr, dtype=np.int32)
        self.rel = np.asarray(rel, dtype=np.int16)
        self.rel_names = [str(x) for x in rel_names]
        self.n = len(self.ids)
        if first is None:
            first = self._first_mask()
        self.first = np.asarray(first, dtype=bool)
        self.idx = {k: i for i, k in enumerate(self.ids)}
        self.rel_id = {r: i for i, r in enumerate(self.rel_names)}
        # rank of every id in str order: the tie-break of the BRACED vote ranking
        order = sorted(range(self.n), key=lambda i: self.ids[i])
        self.lex = np.empty(self.n, dtype=np.int64)
        self.lex[np.asarray(order, dtype=np.int64)] = np.arange(self.n, dtype=np.int64)
        self._tmask = {}
        self._rmask = {}

    # ------------------------------------------------------------------ construction
    def _first_mask(self):
        src = np.repeat(np.arange(self.n, dtype=np.int64), np.diff(self.indptr))
        f = np.ones(len(self.nbr), dtype=bool)
        if len(self.nbr) > 1:
            f[1:] = (src[1:] != src[:-1]) | (self.nbr[1:] != self.nbr[:-1])
        return f

    @classmethod
    def from_edges(cls, ids, names, types, src, dst, rel_names_per_edge, both_directions=False,
                   inverse_prefix="inv_"):
        """ids/names/types: one entry per node; src, dst: node positions; one relation name per edge.
        With both_directions=True every edge is also stored backwards as inverse_prefix + relation."""
        src = np.asarray(src, dtype=np.int64)
        dst = np.asarray(dst, dtype=np.int64)
        rels = list(rel_names_per_edge)
        if both_directions:
            src, dst = np.concatenate([src, dst]), np.concatenate([dst, src])
            rels = rels + [inverse_prefix + r for r in rels]
        rel_names = sorted(set(rels))
        rid = {r: i for i, r in enumerate(rel_names)}
        rel = np.fromiter((rid[r] for r in rels), dtype=np.int64, count=len(rels))
        type_names = sorted(set(str(t) for t in types))
        tid = {t: i for i, t in enumerate(type_names)}
        node_type = np.fromiter((tid[str(t)] for t in types), dtype=np.int64, count=len(types))
        return cls._pack(ids, names, node_type, type_names, src, dst, rel, rel_names)

    @classmethod
    def _pack(cls, ids, names, node_type, type_names, src, dst, rel, rel_names):
        n = len(ids)
        order = np.lexsort((rel, dst, src))
        src, dst, rel = src[order], dst[order], rel[order]
        # drop exact duplicates (same node, neighbour and relation)
        if len(src) > 1:
            keep = np.ones(len(src), dtype=bool)
            keep[1:] = (src[1:] != src[:-1]) | (dst[1:] != dst[:-1]) | (rel[1:] != rel[:-1])
            src, dst, rel = src[keep], dst[keep], rel[keep]
        indptr = np.zeros(n + 1, dtype=np.int64)
        indptr[1:] = np.cumsum(np.bincount(src, minlength=n))
        return cls(ids, names, node_type, type_names, indptr, dst, rel, rel_names)

    @classmethod
    def from_dedupkg(cls, kg, verbose=True):
        """Copy of DedupKG.merged_relations_by_type with canonical ids as nodes."""
        canon = kg.get_canonical_id
        node_ids = set(canon(e) for e in kg.id_to_name)
        node_ids.update(kg.merged_relations_by_type.keys())
        for d in kg.merged_relations_by_type.values():
            for s in d.values():
                node_ids.update(s)
        ids = sorted(node_ids, key=str)
        pos = {k: i for i, k in enumerate(ids)}
        names = [str(kg.id_to_name.get(k, k)) for k in ids]
        types = [str(kg.id_to_type.get(k, "unknown")) for k in ids]
        rel_names = sorted({r for d in kg.merged_relations_by_type.values() for r in d})
        rid = {r: i for i, r in enumerate(rel_names)}
        chunks_s, chunks_d, chunks_r = [], [], []
        for u, d in kg.merged_relations_by_type.items():
            pu = pos[u]
            for r, s in d.items():
                m = len(s)
                if not m:
                    continue
                chunks_d.append(np.fromiter((pos[v] for v in s), dtype=np.int64, count=m))
                chunks_s.append(np.full(m, pu, dtype=np.int64))
                chunks_r.append(np.full(m, rid[r], dtype=np.int64))
        src = np.concatenate(chunks_s) if chunks_s else np.zeros(0, np.int64)
        dst = np.concatenate(chunks_d) if chunks_d else np.zeros(0, np.int64)
        rel = np.concatenate(chunks_r) if chunks_r else np.zeros(0, np.int64)
        type_names = sorted(set(types))
        tid = {t: i for i, t in enumerate(type_names)}
        node_type = np.array([tid[t] for t in types], dtype=np.int64)
        g = cls._pack(ids, names, node_type, type_names, src, dst, rel, rel_names)
        if verbose:
            print("TypedGraph: %d nodes, %d stored edges, %d relations, %d types"
                  % (g.n, len(g.nbr), len(g.rel_names), len(g.type_names)))
        return g

    # ------------------------------------------------------------------ cache
    def save(self, path):
        d = os.path.dirname(os.path.abspath(path))
        os.makedirs(d, exist_ok=True)
        meta = dict(ids=self.ids, names=self.names, type_names=self.type_names, rel_names=self.rel_names)
        tmp = path + ".tmp.npz"
        np.savez(tmp, node_type=self.node_type, indptr=self.indptr, nbr=self.nbr, rel=self.rel,
                 first=self.first, meta=np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8))
        os.replace(tmp, path)

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        meta = json.loads(bytes(z["meta"]).decode("utf-8"))
        return cls(meta["ids"], meta["names"], z["node_type"], meta["type_names"], z["indptr"], z["nbr"],
                   z["rel"], meta["rel_names"], first=z["first"])

    # ------------------------------------------------------------------ queries
    def type_mask(self, ttype):
        """Node types accepted for a requested type: substring match, as DedupKG does."""
        key = (ttype or "").lower()
        if key not in self._tmask:
            m = np.zeros(len(self.type_names), dtype=bool)
            for i, t in enumerate(self.type_names):
                m[i] = (key in t.lower()) if key else True
            self._tmask[key] = m
        return self._tmask[key]

    def rel_mask(self, relations):
        key = tuple(sorted(set(relations or ())))
        if key not in self._rmask:
            m = np.zeros(len(self.rel_names), dtype=bool)
            for r in key:
                if r in self.rel_id:
                    m[self.rel_id[r]] = True
            self._rmask[key] = m
        return self._rmask[key]

    def node(self, ident):
        """Node position of a canonical id (str) or None."""
        return self.idx.get(str(ident))

    def edges_of(self, nodes):
        """(edge positions, source position of every edge) for an array of node positions."""
        nodes = np.asarray(nodes, dtype=np.int64)
        starts = self.indptr[nodes]
        lens = self.indptr[nodes + 1] - starts
        e = _ranges(starts, lens)
        return e, np.repeat(nodes, lens)

    def neighbors(self, u, ttype=None, relations=None):
        """Sorted neighbour positions of node u, by type and (optionally) relation."""
        e = np.arange(self.indptr[u], self.indptr[u + 1])
        ok = self.type_mask(ttype)[self.node_type[self.nbr[e]]]
        if relations:
            ok &= self.rel_mask(relations)[self.rel[e]]
            return np.unique(self.nbr[e[ok]])
        ok &= self.first[e]
        return self.nbr[e[ok]].astype(np.int64)

    def type_of(self, u):
        return self.type_names[int(self.node_type[u])]

    def relations_between(self, u, v):
        e = np.arange(self.indptr[u], self.indptr[u + 1])
        return sorted(self.rel_names[int(r)] for r in self.rel[e[self.nbr[e] == v]])
