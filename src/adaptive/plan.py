# -*- coding: utf-8 -*-
"""From the planner's text to an executable plan: sub-queries -> seeds + hops (Python 3.8+).

Nothing here reads the dataset's metadata. The depth is the number of sub-queries that name an
answer type; the type of each hop is the first type word of its sub-query; the relations of a
hop come from cue words in the sub-query (for example "treat" -> indication), restricted to the
relation families that can connect the previous type to the requested one. When no cue is
present the hop falls back to the pair's default family, or to a type-only hop (BRACED).

Seeds are found in the first sub-query with the same rule as the BRACED notebook (names of 4+
characters between boundary characters, at most 3, longest first), so a BRACED plan parsed here
gives BRACED's seeds.
"""
import json
import re

# ---------------------------------------------------------------- lexicons
# types: (regex, canonical type); relations: family name, stored relation names, the type pairs
# the family can connect (unordered), cue regex, and whether it is the default for its pairs.
PRIMEKG = dict(
    name="primekg",
    boundary=" (),.;:",
    min_name_len=4,
    types=[
        (r"genes?\s*/\s*proteins?|genes? or proteins?|genes?|proteins?|targets?", "gene/protein"),
        (r"effects?\s*/\s*phenotypes?|side[- ]effects?|adverse (?:effects?|events?|reactions?)|phenotypes?|"
         r"symptoms?|clinical (?:features?|signs?)|effects?", "effect/phenotype"),
        (r"diseases?|disorders?|conditions?|illness(?:es)?|syndromes?|indications?", "disease"),
        (r"drugs?|medications?|medicines?|compounds?|therapeutics?|treatments?", "drug"),
    ],
    relations=[
        dict(name="indication", rels=["indication", "inv_indication"],
             pairs=[("drug", "disease"), ("drug", "effect/phenotype")],
             cues=r"\btreat|\bindicat|\btherap|\bused (?:for|to treat|against)|\bcur(?:e|es|ed|ing)\b|"
                  r"\bdrugs? for\b|\bmedications? for\b|\bprescribed"),
        dict(name="contraindication", rels=["contraindication", "inv_contraindication"],
             pairs=[("drug", "disease"), ("drug", "effect/phenotype")], cues=r"contraindicat"),
        dict(name="off_label", rels=["off-label use", "inv_off-label use"], pairs=[("drug", "disease")],
             cues=r"off[- ]label"),
        dict(name="drug_effect", rels=["drug_effect", "inv_drug_effect"], pairs=[("drug", "effect/phenotype")],
             cues=r"side[- ]effect|adverse|\bcaus", default=True),
        dict(name="drug_protein", rels=["drug_protein", "inv_drug_protein"], pairs=[("drug", "gene/protein")],
             cues=r"\btarget|\bbind|\bact(?:s)? on|\binteract|\bassociat|\blinked|\brelated", default=True),
        dict(name="disease_protein", rels=["disease_protein", "inv_disease_protein"],
             pairs=[("disease", "gene/protein")], cues=r"\bassociat|\blinked|\brelated|\bimplicated",
             default=True),
        dict(name="disease_phenotype", rels=["disease_phenotype_positive", "inv_disease_phenotype_positive"],
             pairs=[("disease", "effect/phenotype")], cues=r"phenotyp|symptom|manifest|\bsigns?\b|feature",
             default=True),
        dict(name="phenotype_protein", rels=["phenotype_protein", "inv_phenotype_protein"],
             pairs=[("effect/phenotype", "gene/protein")], cues=r"\bassociat|\blinked|\brelated", default=True),
        dict(name="disease_disease", rels=["disease_disease", "inv_disease_disease"], pairs=[("disease", "disease")],
             cues=r"subtype|parent|child|related|similar", default=True),
        dict(name="protein_protein", rels=["protein_protein", "inv_protein_protein"],
             pairs=[("gene/protein", "gene/protein")], cues=r"interact", default=True),
        dict(name="drug_drug", rels=["drug_drug", "inv_drug_drug"], pairs=[("drug", "drug")],
             cues=r"interact", default=True),
        dict(name="phenotype_phenotype", rels=["phenotype_phenotype", "inv_phenotype_phenotype"],
             pairs=[("effect/phenotype", "effect/phenotype")], cues=r"subtype|parent|child|related", default=True),
    ],
)

METAQA = dict(
    name="metaqa",
    boundary=" (),.;:[]\"'?!",
    min_name_len=2,
    types=[
        (r"movies?|films?|pictures?", "movie"),
        (r"directors?|screenwriters?|writers?|authors?|actors?|actresses?|stars?|cast members?|people|persons?",
         "person"),
        (r"genres?", "genre"),
        (r"release (?:years?|dates?)|years?", "year"),
        (r"languages?", "language"),
        (r"tags?|topics?|keywords?|subjects?", "tag"),
        (r"ratings?", "rating"),
        (r"votes?", "votes"),
    ],
    relations=[
        dict(name="directed_by", rels=["directed_by", "inv_directed_by"], pairs=[("movie", "person")],
             cues=r"direct"),
        dict(name="written_by", rels=["written_by", "inv_written_by"], pairs=[("movie", "person")],
             cues=r"\bwr[io]te|\bwritten|\bwriters?\b|screenwrit|screenplay|\bauthor"),
        dict(name="starred_actors", rels=["starred_actors", "inv_starred_actors"], pairs=[("movie", "person")],
             cues=r"\bstar|\bact(?:ed|or|ors|ress|resses|s|ing)?\b|\bcast\b|appear"),
        dict(name="has_genre", rels=["has_genre", "inv_has_genre"], pairs=[("movie", "genre")], cues=r"genre",
             default=True),
        dict(name="release_year", rels=["release_year", "inv_release_year"], pairs=[("movie", "year")],
             cues=r"release|\byears?\b", default=True),
        dict(name="in_language", rels=["in_language", "inv_in_language"], pairs=[("movie", "language")],
             cues=r"language", default=True),
        dict(name="has_tags", rels=["has_tags", "inv_has_tags"], pairs=[("movie", "tag")],
             cues=r"\btag|topic|keyword|subject|describ|\babout\b", default=True),
        dict(name="has_imdb_rating", rels=["has_imdb_rating", "inv_has_imdb_rating"], pairs=[("movie", "rating")],
             cues=r"rating|rated", default=True),
        dict(name="has_imdb_votes", rels=["has_imdb_votes", "inv_has_imdb_votes"], pairs=[("movie", "votes")],
             cues=r"votes?", default=True),
    ],
)

LEXICONS = {"primekg": PRIMEKG, "metaqa": METAQA}


class Lexicon(object):
    def __init__(self, spec):
        self.spec = spec
        self.name = spec["name"]
        self.boundary = spec["boundary"]
        self.min_name_len = spec["min_name_len"]
        alts = []
        for k, (rx, t) in enumerate(spec["types"]):
            alts.append("(?P<t%d>\\b(?:%s)\\b)" % (k, rx))
        self.type_rx = re.compile("|".join(alts), re.I)
        self.type_of_group = {"t%d" % k: t for k, (_, t) in enumerate(spec["types"])}
        self.families = []
        for f in spec["relations"]:
            g = dict(f)
            g["cue_rx"] = re.compile(f["cues"], re.I) if f.get("cues") else None
            g["pairset"] = [frozenset(p) for p in f["pairs"]]
            self.families.append(g)

    def types_in(self, text):
        """[(start, canonical type, surface)] in order of appearance."""
        out = []
        for m in self.type_rx.finditer(text or ""):
            for g, t in self.type_of_group.items():
                if m.group(g):
                    out.append((m.start(), t, m.group(g)))
                    break
        return out

    @staticmethod
    def _compatible(node_type, t):
        """A node type (possibly 'person|tag' for MetaQA) offers type t (substring rule of DedupKG)."""
        return bool(node_type) and t.lower() in node_type.lower()

    def families_for(self, prev_types, target):
        """Families that connect any of prev_types (a type or a set of types) to target."""
        if isinstance(prev_types, str):
            prev_types = {prev_types}
        out = []
        for f in self.families:
            for a, b in f["pairs"]:
                if any((self._compatible(p, a) and target == b) or (self._compatible(p, b) and target == a)
                       for p in prev_types):
                    out.append(f)
                    break
        return out

    def hop_relations(self, text, prev_types, target):
        """(relation names or None, family names, how) for one hop."""
        cands = self.families_for(prev_types, target)
        if not cands:
            return None, [], "type-only (no family for %s -> %s)" % ("/".join(sorted(_as_set(prev_types))), target)
        cued = [f for f in cands if f["cue_rx"] is not None and f["cue_rx"].search(text or "")]
        if cued:
            return sorted({r for f in cued for r in f["rels"]}), [f["name"] for f in cued], "cue"
        if len(_as_set(prev_types)) > 1:       # a merged node and no cue: its role is unknown
            return None, [], "type-only (several roles, no cue)"
        dflt = [f for f in cands if f.get("default")]
        if dflt:
            return sorted({r for f in dflt for r in f["rels"]}), [f["name"] for f in dflt], "default"
        return None, [], "type-only (no cue)"

    def roles(self, G, u):
        """Types node u plays in the graph: its own type, plus the side it takes in every family
        it has edges in (a merged disease/phenotype node such as 'anxiety' plays both)."""
        out = {G.type_of(u)}
        e = slice(int(G.indptr[u]), int(G.indptr[u + 1]))
        rels, nbrs = G.rel[e], G.nbr[e]
        for f in self.families:
            m = G.rel_mask(f["rels"])[rels]
            if not m.any():
                continue
            ntypes = {G.type_names[int(t)] for t in set(G.node_type[nbrs[m]].tolist())}
            for a, b in f["pairs"]:
                if any(self._compatible(nt, b) for nt in ntypes):
                    out.add(a)
                if any(self._compatible(nt, a) for nt in ntypes):
                    out.add(b)
        return out


def _as_set(x):
    return {x} if isinstance(x, str) else set(x)


# ---------------------------------------------------------------- plan text
def parse_subqueries(text, max_sq=3):
    """The notebook's parser: the JSON list in the completion, sub_query strings, at most max_sq."""
    try:
        seg = text[text.find("["):text.rfind("]") + 1]
        arr = json.loads(seg)
        sqs = [d.get("sub_query", "").strip() for d in arr if isinstance(d, dict)]
        return [s for s in sqs if s][:max_sq]
    except Exception:
        return []


# ---------------------------------------------------------------- seeds
class SeedMatcher(object):
    """Entity names of the graph matched in text, exactly as extract_entities() in the notebook."""

    def __init__(self, G, lexicon, use_ac=True, short_fallback=True, skip_type_words=True, maximal=True):
        self.G = G
        self.short_fallback = short_fallback
        # maximal: drop a name found inside a longer name that was also found ("glaucoma" inside
        # "primary congenital glaucoma (disease)"); BRACED kept up to 3 of them (maximal=False)
        self.maximal = maximal
        # nodes named like an answer type ("Disease", "phenotype") are never seeds in Study 3;
        # BRACED's matcher kept them (skip_type_words=False reproduces it)
        tw = re.compile(r"^(?:%s)$" % "|".join("(?:%s)" % rx for rx, _ in lexicon.spec["types"]), re.I)
        skip = (lambda k: bool(tw.match(k))) if skip_type_words else (lambda k: False)
        self.short = {}
        for i, nm in enumerate(G.names):
            k = nm.lower().strip()
            if 1 <= len(k) < lexicon.min_name_len and not skip(k):
                self.short.setdefault(k, i)
        self.boundary = set(lexicon.boundary)
        self.min_len = lexicon.min_name_len
        self.by_name = {}
        for i, nm in enumerate(G.names):
            k = nm.lower()
            if len(k) >= self.min_len and not skip(k.strip()):
                self.by_name.setdefault(k, i)
        self.A = None
        if use_ac:
            try:
                import ahocorasick
                A = ahocorasick.Automaton()
                for k, i in self.by_name.items():
                    A.add_word(k, (k, i))
                A.make_automaton()
                self.A = A
            except Exception:
                self.A = None
        self.max_name = max((len(k) for k in self.by_name), default=0)

    def extract(self, text, max_e=3):
        t = " " + (text or "").lower() + " "
        hits = {}                               # node -> (length, start) of its longest match
        spans = []                              # every accepted match: (start, end, node)
        if self.A is not None:
            for end, (name, i) in self.A.iter(t):
                start = end - len(name) + 1
                if t[start - 1] in self.boundary and t[end + 1] in self.boundary:
                    spans.append((start, end, i))
        else:                                   # same matches, found by enumerating boundaries
            B = self.boundary
            starts = [k for k in range(1, len(t)) if t[k - 1] in B]
            for end in range(1, len(t) - 1):
                if t[end + 1] not in B:
                    continue
                for s in starts:
                    if s > end or end - s + 1 > self.max_name:
                        continue
                    i = self.by_name.get(t[s:end + 1])
                    if i is not None:
                        spans.append((s, end, i))
        if self.maximal and spans:
            spans = [(s, e, i) for s, e, i in spans
                     if not any(s2 <= s and e <= e2 and (e2 - s2) > (e - s) for s2, e2, _ in spans)]
        for s, e, i in spans:
            hits[i] = max(hits.get(i, 0), e - s + 1)
        out = [i for i, _ in sorted(hits.items(), key=lambda kv: -kv[1])][:max_e]
        if not out and self.short_fallback and self.short:
            # names shorter than the matcher's minimum (gene symbols such as F11 or MB): tokens with a
            # capital letter or a digit after the first word, looked up exactly
            toks = re.finditer(r"(?<![\w/-])([A-Za-z0-9][A-Za-z0-9-]{0,2})(?![\w/-])", text or "")
            for m in toks:
                tok = m.group(1)
                if m.start() == 0 or not re.search(r"[A-Z0-9]", tok[1:] + (tok[0] if tok[0].isdigit() else "")):
                    continue
                i = self.short.get(tok.lower())
                if i is not None and i not in out:
                    out.append(i)
            out = out[:max_e]
        return out

    def bracketed(self, text):
        """MetaQA: entities written as [name] are looked up exactly."""
        out = []
        for m in re.finditer(r"\[([^\]]+)\]", text or ""):
            k = self.G.idx.get(m.group(1).strip())          # exact name first (MetaQA names are exact)
            if k is None:
                k = self.by_name.get(m.group(1).lower().strip())
            if k is not None and k not in out:
                out.append(k)
        return out


_VERB = re.compile(r"\b(?:list|retrieve|find|identify|name|get|return|give|show|which|what|collect|select)\b", re.I)


def _target(text, found):
    """The answer type of a sub-query: the first type word after its leading verb (else the first)."""
    m = _VERB.search(text or "")
    if m:
        for pos, t, _ in found:
            if pos >= m.end():
                return t
    return found[0][1]


def _mask(text, names):
    out = text
    for nm in sorted(names, key=len, reverse=True):
        if nm:
            out = re.sub(re.escape(nm), " ", out, flags=re.I)
    return out


def build_plan(sub_queries, G, lexicon, matcher, relations="cue", seeds=None, max_e=3):
    """Seeds and hops from sub-queries.

    relations: "cue" (cue words and pair defaults), "off" (type-only hops, as BRACED), "learned"
    (no relations yet: each hop is marked choose=True and its relations are picked during execution
    by adaptive/relscore.py from the relations present at the frontier; the lexicon's cue words,
    type pairs and defaults are not used).
    seeds: node positions to use instead of matching the first sub-query (oracle-seed runs).
    Every hop keeps in hop.ctx the text the relation scorer reads (the sub-query, with the seed
    names masked in the first one) and the previous answer type ("SEED" for the first hop).
    Returns dict(seeds, hops=[Hop], depth, notes).
    """
    from .executor import Hop
    if relations not in ("cue", "off", "learned"):
        raise ValueError("relations must be 'cue', 'off' or 'learned', not %r" % (relations,))
    notes = []
    sqs = [s for s in (sub_queries or []) if isinstance(s, str) and s.strip()]
    if seeds is None:
        seeds = []
        if sqs:
            if lexicon.name == "metaqa":
                seeds = matcher.bracketed(sqs[0])
            if not seeds:
                seeds = matcher.extract(sqs[0], max_e=max_e)
    seed_names = [G.names[s] for s in seeds]
    prev = lexicon.roles(G, seeds[0]) if seeds else {""}
    hops = []
    for k, sq in enumerate(sqs):
        masked = _mask(sq, seed_names) if k == 0 else sq
        found = lexicon.types_in(masked)
        if not found:
            notes.append("sub-query %d names no answer type: %r" % (k + 1, sq))
            continue
        target = _target(masked, found)
        ctx = dict(text=masked, prev=hops[-1].target_type if hops else "SEED")
        if relations == "off":
            rels, fams, how = None, [], "type-only (relations off)"
        elif relations == "learned":
            rels, fams, how = None, [], "learned (picked at execution)"
        else:
            rels, fams, how = lexicon.hop_relations(masked, prev, target)
        hops.append(Hop(target, rels, sq, choose=relations == "learned", ctx=ctx))
        notes.append("hop %d: %s -> %s, %s%s" % (len(hops), "/".join(sorted(_as_set(prev))) or "?", target, how,
                                                  (" " + "+".join(fams)) if fams else ""))
        prev = target
    return dict(seeds=list(seeds), seed_names=seed_names, hops=hops, depth=len(hops), notes=notes)
