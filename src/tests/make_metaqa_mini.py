#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A small MetaQA in the official layout, for tests (answers are computed from its own KB).

  kb.txt                         subject|relation|object
  N-hop/vanilla/qa_<split>.txt   question with [topic entity] <TAB> answer|answer
  N-hop/qa_<split>_qtype.txt     one question type per line, e.g. actor_to_movie_to_director
"""
import argparse
import collections
import os
import random

PEOPLE = ["Ada Mills", "Ben Okafor", "Chen Wei", "Dara Novak", "Eli Sato", "Fay Lund", "Gus Ortiz", "Hana Ito",
          "Ivo Petrov", "Jae Kim", "Kai Moreau", "Lea Brandt"]
GENRES = ["Drama", "Comedy", "Thriller", "Western"]
LANGS = ["English", "French", "Hindi"]
TAGS = ["space", "heist", "friendship", "ada mills"]          # a tag can share a name with a person
TITLES = ["Blue Harbor", "Night Ledger", "Paper Kites", "Iron Valley", "The Quiet Mile", "Glass Orchard",
          "Red Signal", "Low Tide", "Summer Static", "North Window", "Up", "Salt Road", "Velvet Hour", "Tin Crown"]

ONE = {"movie_to_director": ("who directed [{e}]", [("directed_by", "f")]),
       "director_to_movie": ("what movies did [{e}] direct", [("directed_by", "b")]),
       "movie_to_writer": ("who wrote [{e}]", [("written_by", "f")]),
       "writer_to_movie": ("what films did [{e}] write", [("written_by", "b")]),
       "movie_to_actor": ("who acted in [{e}]", [("starred_actors", "f")]),
       "actor_to_movie": ("what films did [{e}] act in", [("starred_actors", "b")]),
       "movie_to_genre": ("what genre is [{e}]", [("has_genre", "f")]),
       "movie_to_language": ("what language is [{e}] in", [("in_language", "f")]),
       "movie_to_year": ("when was [{e}] released", [("release_year", "f")]),
       "tag_to_movie": ("which movies are about [{e}]", [("has_tags", "b")]),
       "movie_to_tags": ("what topics is [{e}] about", [("has_tags", "f")])}
TWO = {"actor_to_movie_to_director": ("who directed the movies [{e}] acted in",
                                      [("starred_actors", "b"), ("directed_by", "f")]),
       "movie_to_director_to_movie": ("which movies share the director of [{e}]",
                                      [("directed_by", "f"), ("directed_by", "b")]),
       "writer_to_movie_to_genre": ("what genres are the films written by [{e}]",
                                    [("written_by", "b"), ("has_genre", "f")]),
       "movie_to_actor_to_movie": ("which films share actors with [{e}]",
                                   [("starred_actors", "f"), ("starred_actors", "b")])}
THREE = {"movie_to_director_to_movie_to_actor": ("who acted in the movies directed by the director of [{e}]",
                                                 [("directed_by", "f"), ("directed_by", "b"), ("starred_actors", "f")]),
         "actor_to_movie_to_writer_to_movie": ("what movies were written by the writers of the films [{e}] starred in",
                                               [("starred_actors", "b"), ("written_by", "f"), ("written_by", "b")]),
         "movie_to_actor_to_movie_to_language": ("what languages are the films that share actors with [{e}] in",
                                                 [("starred_actors", "f"), ("starred_actors", "b"), ("in_language", "f")])}


def build_kb(rng):
    kb = []
    for t in TITLES:
        kb.append((t, "directed_by", rng.choice(PEOPLE[:6])))
        for w in rng.sample(PEOPLE[3:9], 2):
            kb.append((t, "written_by", w))
        for a in rng.sample(PEOPLE, 3):
            kb.append((t, "starred_actors", a))
        kb.append((t, "has_genre", rng.choice(GENRES)))
        kb.append((t, "in_language", rng.choice(LANGS)))
        kb.append((t, "release_year", str(rng.randint(1990, 1999))))
        for g in rng.sample(TAGS, 2):
            kb.append((t, "has_tags", g))
    return sorted(set(kb))


def walk(kb, start, path):
    fw, bw = collections.defaultdict(set), collections.defaultdict(set)
    for s, r, o in kb:
        fw[(s, r)].add(o)
        bw[(o, r)].add(s)
    cur = {start}
    for r, d in path:
        nxt = set()
        for x in cur:
            nxt |= fw[(x, r)] if d == "f" else bw[(x, r)]
        cur = nxt - {start}            # as in MetaQA: no path returns to the topic entity
    return sorted(cur)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    rng = random.Random(a.seed)
    kb = build_kb(rng)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "kb.txt"), "w") as f:
        for s, r, o in kb:
            f.write("%s|%s|%s\n" % (s, r, o))
    starts = {"movie": TITLES, "director": sorted({o for s, r, o in kb if r == "directed_by"}),
              "writer": sorted({o for s, r, o in kb if r == "written_by"}),
              "actor": sorted({o for s, r, o in kb if r == "starred_actors"}), "tag": TAGS}
    for h, table in ((1, ONE), (2, TWO), (3, THREE)):
        d = os.path.join(a.out, "%d-hop" % h)
        os.makedirs(os.path.join(d, "vanilla"), exist_ok=True)
        for split, n in (("train", 40), ("dev", 12), ("test", 16)):
            qa, qt = [], []
            while len(qa) < n:
                qtype = rng.choice(sorted(table))
                tmpl, path = table[qtype]
                e = rng.choice(starts[qtype.split("_to_")[0]])
                ans = walk(kb, e, path)
                if not ans:
                    continue
                qa.append("%s\t%s" % (tmpl.format(e=e), "|".join(ans)))
                qt.append(qtype)
            with open(os.path.join(d, "vanilla", "qa_%s.txt" % split), "w") as f:
                f.write("\n".join(qa) + "\n")
            with open(os.path.join(d, "qa_%s_qtype.txt" % split), "w") as f:
                f.write("\n".join(qt) + "\n")
    print("written: %s (%d triples)" % (a.out, len(kb)))


if __name__ == "__main__":
    main()
