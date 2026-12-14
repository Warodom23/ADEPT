#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Training targets for the variable-depth planner (Study 3; CPU).

Every item's gold path (sig: one [relation family, answer type] per hop) becomes a JSON plan
with one sub-query per hop, in the format BRACED's planner already uses:

    [{"sub_query": "List the diseases associated with CCDC63."},
     {"sub_query": "Retrieve the drugs that treat those diseases."}]

The wording is drawn from several phrasings per hop so that the planner learns the pattern and
not one string, and each sub-query names the answer type plus a relation cue. A target is kept
only if adaptive/plan.py parses it back into exactly the gold path (types and relation
families) with the item's source as the seed, so every training plan is executable.

  python3 adaptive/targets.py --data s3data --graph cache/typed_graph.npz --out s3data/sft \
      --mix biohopr:2:3000,biohopr:1:all,biohopr3:3:all,biohopr3:2:800,biohopr3:1:400,metaqa:1:2500,metaqa:2:2500,metaqa:3:2500
"""
import argparse
import collections
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from adaptive.plan import LEXICONS, Lexicon, build_plan       # noqa: E402
from adaptive.datasets import FAMILY_RELS, read_jsonl, write_jsonl  # noqa: E402

SYS = ("You are a knowledge-graph reasoning planner. Break the question into 1 to 3 sub-queries, one for "
       "each hop from the entity named in the question to the answer. Each sub-query names the type of "
       "entity it retrieves and how it is related to the previous one. Output ONLY JSON: "
       "[{\"sub_query\": \"...\"}].")

PLURAL = {"drug": "drugs", "disease": "diseases", "gene/protein": "genes/proteins",
          "effect/phenotype": "effects/phenotypes", "movie": "movies", "person": "people", "genre": "genres",
          "year": "years", "language": "languages", "tag": "tags", "rating": "ratings", "votes": "votes"}
# (family, answer type) -> phrasings; {ref} is the source name (hop 1) or "those <previous type>"
PHRASES = {
    ("drug_protein", "gene/protein"): ["genes/proteins associated with {ref}", "genes/proteins targeted by {ref}",
                                       "target genes/proteins of {ref}"],
    ("drug_protein", "drug"): ["drugs associated with {ref}", "drugs that target {ref}", "drugs that bind {ref}"],
    ("disease_protein", "gene/protein"): ["genes/proteins associated with {ref}", "genes/proteins related to {ref}",
                                          "genes/proteins implicated in {ref}"],
    ("disease_protein", "disease"): ["diseases associated with {ref}", "diseases related to {ref}",
                                     "diseases linked to {ref}"],
    ("indication", "disease"): ["diseases treated by {ref}", "diseases that {ref} can treat",
                                "indications of {ref}"],
    ("indication", "drug"): ["drugs that treat {ref}", "drugs used to treat {ref}", "drugs indicated for {ref}"],
    ("drug_effect", "effect/phenotype"): ["side effects of {ref}", "adverse effects of {ref}",
                                          "effects/phenotypes caused by {ref}"],
    ("drug_effect", "drug"): ["drugs with side effect {ref}", "drugs that have {ref} as a side effect",
                              "drugs that cause {ref}"],
    ("disease_phenotype", "effect/phenotype"): ["phenotypes of {ref}", "effects/phenotypes of {ref}",
                                                "symptoms of {ref}"],
    ("disease_phenotype", "disease"): ["diseases that have phenotype {ref}", "diseases with phenotype {ref}",
                                       "diseases whose symptoms include {ref}"],
    ("directed_by", "person"): ["directors of {ref}", "people who directed {ref}"],
    ("directed_by", "movie"): ["movies directed by {ref}", "films directed by {ref}"],
    ("written_by", "person"): ["writers of {ref}", "screenwriters of {ref}", "people who wrote {ref}"],
    ("written_by", "movie"): ["movies written by {ref}", "films written by {ref}"],
    ("starred_actors", "person"): ["actors in {ref}", "actors who starred in {ref}", "cast members of {ref}"],
    ("starred_actors", "movie"): ["movies starring {ref}", "movies that {ref} acted in", "films starring {ref}"],
    ("has_genre", "genre"): ["genres of {ref}"],
    ("has_genre", "movie"): ["movies of genre {ref}", "movies in the genre {ref}"],
    ("release_year", "year"): ["release years of {ref}", "years in which {ref} were released"],
    ("release_year", "movie"): ["movies released in {ref}", "movies with release year {ref}"],
    ("in_language", "language"): ["languages of {ref}", "languages spoken in {ref}"],
    ("in_language", "movie"): ["movies in the language {ref}", "movies whose language is {ref}"],
    ("has_tags", "tag"): ["tags of {ref}", "topics tagged on {ref}"],
    ("has_tags", "movie"): ["movies tagged {ref}", "movies about {ref}"],
    ("has_imdb_rating", "rating"): ["IMDb ratings of {ref}"],
    ("has_imdb_rating", "movie"): ["movies rated {ref}"],
    ("has_imdb_votes", "votes"): ["IMDb votes of {ref}"],
    ("has_imdb_votes", "movie"): ["movies with votes {ref}"],
}
VERBS = ["List the", "Retrieve the", "Find the", "Identify the"]

# ---------------------------------------------------------------- plans with operations (E5)
SYS_OPS = ("You are a knowledge-graph reasoning planner. Break the question into steps, one sub-query per step. "
           "A step either retrieves entities of one type related to an entity named in it, or related to earlier "
           "steps (\"those drugs\" = the previous step, \"the drugs in step 2\" = step 2), or combines earlier steps: "
           "keep those in both steps, combine the steps, remove one step from another, keep the one with the most or "
           "fewest of something, keep those with more or fewer than N, keep those released after or before a year, "
           "keep the most recent or earliest, count them, or check whether an entity is among them. Each retrieval "
           "names the type it retrieves and how it is related. Output ONLY JSON: [{\"sub_query\": \"...\"}].")
SINGULAR = {"drug": "drug", "disease": "disease", "gene/protein": "gene/protein", "effect/phenotype": "effect/phenotype",
            "movie": "movie", "person": "person", "year": "year", "language": "language", "genre": "genre", "tag": "tag"}
# (set type, counted family) -> phrase for one kept node and for several; {cmp} = "the most", "more than 3" ...
PLAN_COUNT = {("drug", "drug_effect"): ("with {cmp} side effects", "with {cmp} side effects"),
              ("drug", "drug_protein"): ("with {cmp} target genes/proteins", "with {cmp} target genes/proteins"),
              ("drug", "indication"): ("that treats {cmp} diseases", "that treat {cmp} diseases"),
              ("disease", "disease_protein"): ("with {cmp} associated genes/proteins",
                                              "with {cmp} associated genes/proteins"),
              ("disease", "disease_phenotype"): ("with {cmp} phenotypes", "with {cmp} phenotypes"),
              ("disease", "indication"): ("treated by {cmp} drugs", "treated by {cmp} drugs"),
              ("gene/protein", "disease_protein"): ("associated with {cmp} diseases", "associated with {cmp} diseases"),
              ("gene/protein", "drug_protein"): ("targeted by {cmp} drugs", "targeted by {cmp} drugs"),
              ("effect/phenotype", "drug_effect"): ("that is a side effect of {cmp} drugs",
                                                    "that are side effects of {cmp} drugs"),
              ("effect/phenotype", "disease_phenotype"): ("that is a phenotype of {cmp} diseases",
                                                          "that are phenotypes of {cmp} diseases"),
              ("person", "starred_actors"): ("who starred in {cmp} movies", "who starred in {cmp} movies"),
              ("person", "directed_by"): ("who directed {cmp} movies", "who directed {cmp} movies"),
              ("person", "written_by"): ("who wrote {cmp} movies", "who wrote {cmp} movies"),
              ("movie", "starred_actors"): ("with {cmp} actors", "with {cmp} actors"),
              ("movie", "has_tags"): ("with {cmp} tags", "with {cmp} tags")}


def _plural(t):
    return PLURAL.get(t, t + "s")


def program_types(program):
    """Canonical type of every gold step's set result (None for a count or yes/no)."""
    out = []
    for g in program:
        if g["op"] == "hop":
            out.append(g["type"])
        elif g["op"] in ("and", "or", "minus"):
            out.append(out[g["args"][0]])
        elif g["op"] in ("count", "verify"):
            out.append(None)
        else:
            out.append(out[g["src"]])
    return out


def make_program_target(item, rng):
    """JSON plan with one sub-query per step of the item's gold program, or None when a step has no phrasing."""
    prog = item.get("program")
    if not prog:
        return None
    mq = item["dataset"].startswith("metaqa")
    ent = (lambda nm: "[%s]" % nm) if mq else (lambda nm: nm)
    types = program_types(prog)
    sqs = []
    for k, g in enumerate(prog):
        op = g["op"]
        src = g.get("src")
        if src is not None:
            ref = ("those " + _plural(types[src])) if src == k - 1 else "the %s in step %d" % (_plural(types[src]), src + 1)
            them = "them" if src == k - 1 else "the %s in step %d" % (_plural(types[src]), src + 1)
        if op == "hop":
            opts = PHRASES.get((g["fam"], g["type"]))
            if not opts:
                return None
            r = ent(g["seed"]) if g.get("seed") is not None else ref
            sqs.append("%s %s." % (rng.choice(VERBS), rng.choice(opts).format(ref=r)))
        elif op in ("and", "or", "minus"):
            i, j = g["args"][0] + 1, g["args"][1] + 1
            P = _plural(types[k])
            sqs.append(rng.choice({
                "and": ["Keep the %s that are in both step %d and step %d." % (P, i, j),
                        "Keep the %s found in both step %d and step %d." % (P, i, j)],
                "or": ["Combine the %s of step %d and step %d." % (P, i, j),
                       "Combine the %s from step %d and step %d." % (P, i, j)],
                "minus": ["Remove the %s of step %d from step %d." % (P, j, i),
                          "Keep the %s of step %d that are not in step %d." % (P, i, j)]}[op]))
        elif op in ("most", "fewest", "more", "fewer"):
            ph = PLAN_COUNT.get((types[src], g["count_fam"]))
            if not ph:
                return None
            if op in ("most", "fewest"):
                sqs.append("Keep the %s among %s %s." % (SINGULAR.get(types[src], types[src]), them,
                                                        ph[0].format(cmp="the " + op)))
            else:
                sqs.append("Keep the %s among %s %s." % (_plural(types[src]), them,
                                                        ph[1].format(cmp="%s than %d" % (op, g["n"]))))
        elif op in ("after", "before"):
            sqs.append("Keep the %s among %s released %s %d." % (_plural(types[src]), them, op, g["year"]))
        elif op in ("latest", "earliest"):
            word = rng.choice(["most recent", "latest"]) if op == "latest" else "earliest"
            sqs.append("Keep the %s %s among %s." % (word, SINGULAR.get(types[src], types[src]), them))
        elif op == "count":
            sqs.append(rng.choice(["Count %s." % them, "Count %s." % ref]) if src == k - 1 else "Count %s." % them)
        elif op == "verify":
            sqs.append("Check whether %s is among %s." % (ent(g["entity"]), them if src != k - 1 else
                                                          rng.choice(["them", ref])))
        else:
            return None
    return json.dumps([{"sub_query": s} for s in sqs], ensure_ascii=False)


def check_program_target(target, item, G, lex, matcher, name_pos):
    """True when the target parses into exactly the item's gold program."""
    from adaptive.program import parse_program, program_matches, steps_from_gold
    sqs = [d["sub_query"] for d in json.loads(target)]
    gold = steps_from_gold(item["program"], G, name_pos, FAMILY_RELS)
    parsed = parse_program(sqs, G, lex, matcher, relations="cue")
    return program_matches(parsed, gold), parsed


def lexicon_for(dataset):
    return Lexicon(LEXICONS["metaqa" if dataset.startswith("metaqa") else "primekg"])


def ref_of(item, k, sig):
    if k == 0:
        return "[%s]" % item["source"] if item["dataset"].startswith("metaqa") else item["source"]
    return "those " + PLURAL.get(sig[k - 1][1], sig[k - 1][1] + "s")


def make_target(item, rng, phrase_ok=None):
    """JSON plan for an item, or None when no phrasing exists for one of its hops."""
    sig = item.get("sig")
    if not sig:
        return None
    sqs = []
    for k, (fam, t) in enumerate(sig):
        opts = PHRASES.get((fam, t))
        if not opts:
            return None
        if phrase_ok is not None:
            opts = [o for o in opts if phrase_ok.get((fam, t, o), True)]
            if not opts:
                return None
        o = rng.choice(opts)
        sqs.append("%s %s." % (rng.choice(VERBS), o.format(ref=ref_of(item, k, sig))))
    return json.dumps([{"sub_query": s} for s in sqs], ensure_ascii=False)


def check_target(target, item, G, lex, matcher, seed_pos):
    """True when the target parses into the item's gold path from the item's source."""
    sqs = [d["sub_query"] for d in json.loads(target)]
    pl = build_plan(sqs, G, lex, matcher, relations="cue", seeds=[seed_pos] if seed_pos is not None else None)
    if seed_pos is None or len(pl["hops"]) != len(item["sig"]):
        return False, pl
    for h, (fam, t) in zip(pl["hops"], item["sig"]):
        if h.target_type != t or not set(FAMILY_RELS[fam]) <= set(h.relations or []):
            return False, pl
    # the planner's own seed matching must find the source too
    found = build_plan(sqs[:1], G, lex, matcher, relations="cue")["seeds"]
    return seed_pos in found, pl


def parse_mix(spec):
    """'biohopr:2:3000,bio_ops:conjunction:1000' -> [(dataset, depth or question type, n or None)]."""
    out = []
    for part in spec.split(","):
        ds, d, n = part.split(":")
        out.append((ds, int(d) if d.isdigit() else d, None if n == "all" else int(n)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True, help="folder written by adaptive/datasets.py")
    ap.add_argument("--graph", required=True, help="typed graph of PrimeKG (.npz)")
    ap.add_argument("--metaqa-graph", help="typed graph of the MetaQA KB (.npz), when metaqa is in the mix")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mix", default="biohopr:2:3000,biohopr:1:all,biohopr3:3:all,biohopr3:2:800,biohopr3:1:400,"
                                     "metaqa:1:2500,metaqa:2:2500,metaqa:3:2500")
    ap.add_argument("--dev-per-group", type=int, default=150, help="dev items per (dataset, depth) for checks")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ops-prompt", action="store_true", help="the planner prompt with operations (E5)")
    a = ap.parse_args(argv)
    from adaptive.graph import TypedGraph
    from adaptive.plan import SeedMatcher
    rng = random.Random(a.seed)
    graphs = {"primekg": TypedGraph.load(a.graph)}
    if a.metaqa_graph:
        graphs["metaqa"] = TypedGraph.load(a.metaqa_graph)
    lexs, matchers = {}, {}
    stats = collections.Counter()
    out = {"train": [], "dev": []}
    for ds, depth, n in parse_mix(a.mix):
        kind = "metaqa" if ds.startswith("metaqa") else "primekg"
        if kind not in graphs:
            print("skip %s (no --metaqa-graph)" % ds)
            continue
        G = graphs[kind]
        if kind not in lexs:
            lexs[kind] = Lexicon(LEXICONS[kind])
            matchers[kind] = SeedMatcher(G, lexs[kind])
        pos = {}
        for i, nm in enumerate(G.names):
            pos.setdefault(nm.lower().strip(), i)
        for split in ("train", "dev"):
            p = os.path.join(a.data, ds, split + ".jsonl")
            if not os.path.exists(p):
                print("skip %s (missing)" % p)
                continue
            ops = not isinstance(depth, int)
            tag = depth if ops else "d%d" % depth
            items = [it for it in read_jsonl(p) if (it.get("qtype") == depth and it.get("program")) or
                     (not ops and it["depth"] == depth and it.get("sig"))]
            rng.shuffle(items)
            want = n if split == "train" else a.dev_per_group
            kept = 0
            for it in items:
                if want is not None and kept >= want:
                    break
                sp = pos.get(it["source"].lower().strip()) if kind == "primekg" else G.idx.get(it["source"])
                tgt = None
                for _ in range(4):                  # a few phrasings until one parses back exactly
                    t = make_program_target(it, rng) if ops else make_target(it, rng)
                    if t is None:
                        break
                    ok, _ = (check_program_target(t, it, G, lexs[kind], matchers[kind], pos) if ops else
                             check_target(t, it, G, lexs[kind], matchers[kind], sp))
                    if ok:
                        tgt = t
                        break
                    stats["rejected phrasing %s %s" % (ds, tag)] += 1
                if tgt is None:
                    stats["no valid target %s %s" % (ds, tag)] += 1
                    continue
                out[split].append(dict(id=it["id"], dataset=ds, depth=it["depth"], qtype=it.get("qtype"),
                                       question=it["question"], target=tgt))
                kept += 1
            stats["%s %s %s" % (split, ds, tag)] = kept
    for split in out:
        rng.shuffle(out[split])
        write_jsonl(out[split], os.path.join(a.out, "sft_%s.jsonl" % split))
    info = dict(system_prompt=SYS_OPS if a.ops_prompt else SYS, mix=a.mix, stats=dict(stats))
    with open(os.path.join(a.out, "sft_info.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(json.dumps(info, indent=1))
    print("written: %s (%d train, %d dev)" % (a.out, len(out["train"]), len(out["dev"])))


if __name__ == "__main__":
    main()
