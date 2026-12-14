#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unit tests of the Study 3 code on small synthetic graphs (CPU, numpy only, ~10 seconds).

  python3 tests/test_adaptive.py

Checks the executor against brute force and against BRACED's own vote traversal, the plan
parser (types, relation cues, seeds), the adaptive-K model, the SFT targets, the template
baseline and the MetaQA loader.
"""
import collections
import contextlib
import io
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from adaptive.graph import TypedGraph                                          # noqa: E402
from adaptive.executor import execute, Hop, braced_two_hop, path_of            # noqa: E402
from adaptive.plan import LEXICONS, Lexicon, SeedMatcher, build_plan, parse_subqueries   # noqa: E402
from adaptive import kselect as KS                                             # noqa: E402
from adaptive import datasets as D                                             # noqa: E402
from adaptive import baselines as BL                                           # noqa: E402
from adaptive.targets import make_target, check_target                         # noqa: E402
from common.braced_env import make_vote_traversal                              # noqa: E402

FAILS = []


def check(cond, msg):
    print(("ok    " if cond else "FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


# ---------------------------------------------------------------- a random PrimeKG-like graph
FAM_PAIRS = [("drug_protein", "drug", "gene/protein"), ("disease_protein", "disease", "gene/protein"),
             ("indication", "drug", "disease"), ("contraindication", "drug", "disease"),
             ("drug_effect", "drug", "effect/phenotype"), ("disease_phenotype_positive", "disease", "effect/phenotype"),
             ("protein_protein", "gene/protein", "gene/protein")]


def random_graph(rng, n=80, m=420):
    types = ["drug", "disease", "gene/protein", "effect/phenotype"]
    ty = [types[i % 4] for i in range(n)]
    ids = [str(rng.randint(0, 10 ** 6) * 1000 + i) for i in range(n)]           # str order != numeric order
    names = ["node%03d" % i for i in range(n)]
    src, dst, rel = [], [], []
    by_t = {t: [i for i in range(n) if ty[i] == t] for t in types}
    for _ in range(m):
        r, a, b = rng.choice(FAM_PAIRS)
        u, v = rng.choice(by_t[a]), rng.choice(by_t[b])
        if u != v:
            src.append(u)
            dst.append(v)
            rel.append(r)
    G = TypedGraph.from_edges(ids, names, ty, src, dst, rel, both_directions=True)
    adj = {}
    for u, v, r in zip(src, dst, rel):
        adj.setdefault(u, set()).add((v, r))
        adj.setdefault(v, set()).add((u, "inv_" + r))
    return G, adj, ty, ids


def brute_nbrs(adj, ty, u, t, rels=None):
    return {v for v, r in adj.get(u, ()) if (t is None or t in ty[v]) and (rels is None or r in rels)}


def test_executor():
    rng = random.Random(0)
    G, adj, ty, ids = random_graph(rng)
    pos_of = {k: i for i, k in enumerate(ids)}

    def typed_neighbors(eid, t):
        return [ids[v] for v in brute_nbrs(adj, ty, pos_of[eid], t)]
    vote = make_vote_traversal(typed_neighbors)
    same = 0
    for _ in range(60):
        seeds = rng.sample(range(G.n), rng.randint(1, 3))
        bt, tt = rng.choice(["drug", "disease", "gene/protein"]), rng.choice(["drug", "disease", "effect/phenotype"])
        h1, ranked, votes = vote([ids[s] for s in seeds], bt, tt)
        g1, gr, gv = braced_two_hop(G, [G.node(ids[s]) for s in seeds], bt, tt)
        ok = [G.ids[u] for u in gr] == ranked and [int(x) for x in gv] == [votes[u] for u in ranked] and \
            {G.ids[u] for u in g1} == set(h1)
        same += ok
    check(same == 60, "executor = BRACED's bridge-vote traversal on 60 random plans (%d identical)" % same)
    # three hops: path counts and last-hop counts against brute force
    good = 0
    for _ in range(40):
        seeds = rng.sample(range(G.n), rng.randint(1, 2))
        tys = [rng.choice(["drug", "disease", "gene/protein", "effect/phenotype"]) for _ in range(3)]
        rels = [None, ["indication", "inv_indication", "drug_protein", "inv_drug_protein"], None]
        L1 = set()
        for s in seeds:
            L1 |= brute_nbrs(adj, ty, s, tys[0], rels[0])
        w2 = {}
        for b in L1:
            for v in brute_nbrs(adj, ty, b, tys[1], set(rels[1])):
                w2[v] = w2.get(v, 0) + 1
        w3p, w3l = {}, {}
        for b, wb in w2.items():
            for v in brute_nbrs(adj, ty, b, tys[2], rels[2]):
                w3p[v] = w3p.get(v, 0) + wb
                w3l[v] = w3l.get(v, 0) + 1
        hops = [Hop(tys[0], rels[0]), Hop(tys[1], rels[1]), Hop(tys[2], rels[2])]
        rp = execute(G, seeds, hops, votes="paths")
        rl = execute(G, seeds, hops, votes="last")
        okp = dict(zip(rp["ranked"].tolist(), rp["score"].tolist())) == {k: float(v) for k, v in w3p.items()}
        okl = dict(zip(rl["ranked"].tolist(), rl["score"].tolist())) == {k: float(v) for k, v in w3l.items()}
        order = sorted(w3p, key=lambda v: (-w3p[v], G.ids[v]))
        good += okp and okl and rp["ranked"].tolist() == order
    check(good == 40, "3-hop path-count and last-hop votes = brute force on 40 plans (%d)" % good)
    # exclude seeds, frontier cap, trace
    s = [0]
    hops = [Hop("gene/protein"), Hop("drug"), Hop("disease")]
    r = execute(G, s + [1], hops, exclude_seeds=True, trace=True)
    check(not set(r["ranked"].tolist()) & {0, 1}, "exclude_seeds removes the seeds from the answers")
    # exclude_seeds="layers": no path returns to a seed (MetaQA's convention)
    Gm = TypedGraph.from_edges(["m0", "m1", "p", "y0", "y1"], ["M0", "M1", "P", "1990", "1991"],
                               ["movie", "movie", "person", "year", "year"], [0, 1, 0, 1], [2, 2, 3, 4],
                               ["written_by", "written_by", "release_year", "release_year"], both_directions=True)
    hm = [Hop("person", ["written_by"]), Hop("movie", ["inv_written_by"]), Hop("year", ["release_year"])]
    years = lambda rule: sorted(Gm.names[u] for u in execute(Gm, [0], hm, exclude_seeds=rule)["ranked"])
    check(years(True) == ["1990", "1991"] and years("layers") == ["1991"],
          "exclude_seeds='layers' stops paths from returning to the seed (%s / %s)" % (years(True), years("layers")))
    try:
        execute(Gm, [0], hm, exclude_seeds="all")
        check(False, "an unknown exclude_seeds value is refused")
    except ValueError:
        check(True, "an unknown exclude_seeds value is refused")
    okp = True
    for u in r["ranked"][:10]:
        p = path_of(r, u)
        okp &= len(p) == 4 and p[0] in (0, 1)
        for a, b in zip(p, p[1:]):
            okp &= b in brute_nbrs(adj, ty, a, None)
    check(okp, "traced paths start at a seed and follow graph edges")
    rc = execute(G, [0, 1, 2], [Hop("gene/protein"), Hop("drug"), Hop("disease")], max_frontier=3)
    check(all(x <= 3 for x in rc["layer_sizes"][1:3]) or not any(rc["capped"]), "max_frontier caps the frontiers")
    tmp = tempfile.mkdtemp()
    G.save(os.path.join(tmp, "g.npz"))
    G2 = TypedGraph.load(os.path.join(tmp, "g.npz"))
    r2 = execute(G2, [0, 1], hops)
    r1 = execute(G, [0, 1], hops)
    check(r1["ranked"].tolist() == r2["ranked"].tolist() and G2.ids == G.ids, "graph .npz round trip")
    shutil.rmtree(tmp)


# ---------------------------------------------------------------- plan parsing
def named_graph():
    nodes = [("Aspirin", "drug"), ("headache", "disease"), ("migraine", "disease"), ("PTGS2", "gene/protein"),
             ("PTGS1", "gene/protein"), ("nausea", "effect/phenotype"), ("F11", "gene/protein"),
             ("Disease", "effect/phenotype"), ("anxiety", "effect/phenotype"), ("Ibuprofen", "drug"),
             ("BDNF", "gene/protein")]
    E = [(0, 1, "indication"), (9, 2, "indication"), (0, 2, "contraindication"), (0, 3, "drug_protein"),
         (9, 4, "drug_protein"), (1, 3, "disease_protein"), (2, 4, "disease_protein"), (0, 5, "drug_effect"),
         (9, 5, "drug_effect"), (6, 1, "disease_protein"), (8, 10, "disease_protein"), (8, 3, "phenotype_protein"),
         (1, 5, "disease_phenotype_positive")]
    ids = [str(100 + i) for i in range(len(nodes))]
    G = TypedGraph.from_edges(ids, [n for n, _ in nodes], [t for _, t in nodes], [a for a, _, _ in E],
                              [b for _, b, _ in E], [r for _, _, r in E], both_directions=True)
    return G


def hops_of(pl):
    return [(h.target_type, tuple(sorted({r.replace("inv_", "") for r in (h.relations or [])}))) for h in pl["hops"]]


def test_plan():
    G = named_graph()
    lex = Lexicon(LEXICONS["primekg"])
    mt = SeedMatcher(G, lex)
    nm = lambda pl: [G.names[s] for s in pl["seeds"]]
    pl = build_plan(["List the diseases treated by Aspirin.", "Retrieve the genes/proteins associated with those "
                                                              "diseases."], G, lex, mt)
    check(nm(pl) == ["Aspirin"] and hops_of(pl) == [("disease", ("indication",)), ("gene/protein", ("disease_protein",))],
          "two hops with cue words: %s %s" % (nm(pl), hops_of(pl)))
    pl = build_plan(["List drugs with side effect nausea.", "Which disease corresponds to those drugs?"], G, lex, mt)
    check(hops_of(pl) == [("drug", ("drug_effect",)), ("disease", ())],
          "BRACED-style plan: side-effect cue, then a type-only hop: %s" % hops_of(pl))
    pl = build_plan(["List the diseases related to F11."], G, lex, mt)
    check(nm(pl) == ["F11"] and hops_of(pl) == [("disease", ("disease_protein",))],
          "short symbol F11 found by the fallback: %s %s" % (nm(pl), hops_of(pl)))
    pl = build_plan(["List genes/proteins for Disease."], G, lex, mt)
    check(pl["seeds"] == [], "a node named like a type ('Disease') is not a seed")
    mt_b = SeedMatcher(G, lex, short_fallback=False, skip_type_words=False)
    check([G.names[s] for s in mt_b.extract("List genes/proteins for Disease.")] == ["Disease"],
          "BRACED's matcher (fallbacks off) still matches 'Disease'")
    pl = build_plan(["List the genes/proteins implicated in anxiety."], G, lex, mt)
    check(hops_of(pl) == [("gene/protein", ("disease_protein",))],
          "merged phenotype/disease node: cue picks its disease role: %s" % hops_of(pl))
    pl = build_plan(["List the genes/proteins linked to anxiety."], G, lex, mt)
    check(hops_of(pl)[0][1] in (("disease_protein", "phenotype_protein"),),
          "merged node with a cue shared by both roles: both families: %s" % hops_of(pl))
    pl = build_plan(["List the drugs that treat headache.", "Find the side effects of those drugs.",
                     "Identify the diseases that have phenotype those effects/phenotypes."], G, lex, mt)
    check(pl["depth"] == 3 and hops_of(pl) == [("drug", ("indication",)), ("effect/phenotype", ("drug_effect",)),
                                              ("disease", ("disease_phenotype_positive",))],
          "three hops: %s" % hops_of(pl))
    pl = build_plan(["List the drugs that treat headache."], G, lex, mt, relations="off")
    check(hops_of(pl) == [("drug", ())], "relations off gives type-only hops")
    mt2 = SeedMatcher(G, lex, use_ac=False)
    texts = ["List the diseases treated by Aspirin and Ibuprofen.", "Find PTGS2, PTGS1 (BDNF).", "headache; migraine:"]
    check(all(mt.extract(t) == mt2.extract(t) for t in texts), "Aho-Corasick and plain matching agree")
    check(parse_subqueries('blah [{"sub_query": "List A."}, {"sub_query": " "}, {"x": 1}] end') == ["List A."],
          "the notebook's JSON plan parser")


# ---------------------------------------------------------------- adaptive K
def synthetic_records(rng, n):
    recs = []
    for i in range(n):
        pool = rng.choice([3, 8, 20, 60, 200])
        levels = sorted({rng.randint(1, 6) for _ in range(3)}, reverse=True)
        score = sorted([rng.choice(levels) for _ in range(pool)], reverse=True)
        top = score[0]
        gold = ["c%d" % k for k, s in enumerate(score) if (s == top and rng.random() < 0.9) or rng.random() < 0.05]
        recs.append(dict(idx=i, question="q%d" % i, gold=gold or ["c0"], ranked=["c%d" % k for k in range(pool)],
                         score=score, layer_sizes=[1, rng.randint(1, 5), pool], depth=2,
                         hops=[dict(target_type="gene/protein"), dict(target_type="disease")]))
    return recs


def test_kselect():
    rng = random.Random(1)
    tmp = tempfile.mkdtemp()
    for name, n in (("train", 400), ("dev", 120), ("test", 200)):
        with open(os.path.join(tmp, name + ".json"), "w") as f:
            json.dump(synthetic_records(rng, n), f)
    out = subprocess.run([sys.executable, os.path.join(ROOT, "adaptive", "kselect.py"), "fit", "--train",
                          os.path.join(tmp, "train.json"), "--dev", os.path.join(tmp, "dev.json"), "--out",
                          os.path.join(tmp, "k"), "--l2", "1", "--alpha", "0.5", "--beta-mult", "1"],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    check(out.returncode == 0, "kselect fit runs")
    out = subprocess.run([sys.executable, os.path.join(ROOT, "adaptive", "kselect.py"), "eval", "--model",
                          os.path.join(tmp, "k", "kmodel.json"), "--records", os.path.join(tmp, "test.json"),
                          "--out", os.path.join(tmp, "e"), "--boot", "200"],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    check(out.returncode == 0, "kselect eval runs")
    if out.returncode == 0:
        with open(os.path.join(tmp, "e", "kcut_summary.json")) as f:
            t = {r["method"]: r["macro_f1"] for r in json.load(f)["table"]}
        check(t["adaptive_expected_f1"] > t["fixed_K25"] and t["adaptive_expected_f1"] <= t["oracle_K"] + 1e-9,
              "adaptive K beats K = 25 and stays below the oracle (%.3f / %.3f / %.3f)" % (
                  t["fixed_K25"], t["adaptive_expected_f1"], t["oracle_K"]))
    m = KS.KModel.load(os.path.join(tmp, "k", "kmodel.json"))
    r = KS.norm_record(synthetic_records(random.Random(5), 1)[0])
    check(m.cut(r)[0] == KS.KModel.from_json(m.to_json()).cut(r)[0], "K model file round trip")
    k, ef = KS.expected_f1_cut(np.array([0.9, 0.9, 0.1, 0.05]))
    check(k == 2, "expected-F1 cut keeps the two likely answers (K=%d)" % k)
    shutil.rmtree(tmp)


# ---------------------------------------------------------------- targets, baselines, MetaQA
def test_metaqa_and_targets():
    tmp = tempfile.mkdtemp()
    subprocess.check_call([sys.executable, os.path.join(ROOT, "tests", "make_metaqa_mini.py"), "--out",
                           os.path.join(tmp, "MetaQA")], stdout=subprocess.DEVNULL)
    out, _ = D.metaqa_items(os.path.join(tmp, "MetaQA"))
    G = D.metaqa_graph(os.path.join(tmp, "MetaQA", "kb.txt"))
    check(all(it["sig"] for s in out.values() for it in s), "every MetaQA qtype maps to a relation path")
    from adaptive.run_adaptive import SEED_RULE
    f1, f1_ans = [], []
    for it in out["test"]:
        hops = [Hop(t, D.FAMILY_RELS[f]) for f, t in it["sig"]]
        for rule, acc in ((SEED_RULE["metaqa"], f1), (True, f1_ans)):
            r = execute(G, [G.idx[it["source"]]], hops, exclude_seeds=rule)
            acc.append({G.names[u].lower() for u in r["ranked"]} == {g.lower() for g in it["gold"]})
    check(all(f1), "gold MetaQA paths reproduce the answers exactly (%d/%d)" % (sum(f1), len(f1)))
    check(sum(f1_ans) < len(f1_ans), "removing the topic entity from the answers only is not enough (%d/%d)" % (
        sum(f1_ans), len(f1_ans)))
    lex = Lexicon(LEXICONS["metaqa"])
    mt = SeedMatcher(G, lex)
    rng = random.Random(0)
    okt = 0
    for it in out["train"]:
        t = make_target(it, rng)
        ok, _ = check_target(t, it, G, lex, mt, G.idx[it["source"]])
        okt += ok
    check(okt == len(out["train"]), "MetaQA SFT targets parse back into their gold paths (%d/%d)" % (
        okt, len(out["train"])))
    tp = BL.fit_template_planner(out["train"], G, lex, mt)
    good = sum(BL.template_plan(tp, it, G, lex, mt)["sig_pred"] == it["sig"] for it in out["test"])
    check(good == len(out["test"]), "template baseline recovers MetaQA's paths (%d/%d)" % (good, len(out["test"])))
    # worked examples of the prompted baseline for MetaQA questions come from MetaQA's training questions
    import types
    from adaptive import planner as PL
    for split, rows in out.items():
        D.write_jsonl(rows, os.path.join(tmp, "data", "metaqa", split + ".jsonl"))
    G.save(os.path.join(tmp, "mg.npz"))
    ns = types.SimpleNamespace(fewshot=3, sft=os.path.join(tmp, "sft"), data=os.path.join(tmp, "data"),
                               metaqa_graph=os.path.join(tmp, "mg.npz"))
    ex = PL.fewshot_examples(ns, "metaqa")
    check([len(json.loads(t)) for _, t in ex] == [1, 2, 3] and all("[" in q for q, _ in ex),
          "MetaQA worked examples: one per depth, from MetaQA's own questions")
    # MetaQA's vanilla and NTM questions share ids: plans and paired comparisons match by (dataset, id)
    from adaptive import run_adaptive as RA
    from adaptive import compare as CMP
    D.write_jsonl([dict(it, dataset="metaqa_ntm") for it in out["test"]],
                  os.path.join(tmp, "data", "metaqa_ntm", "test.jsonl"))
    rng = random.Random(0)
    pf = os.path.join(tmp, "plans_shared_ids.jsonl")
    D.write_jsonl([dict(id=it["id"], dataset="metaqa", text=make_target(it, rng) or "[]") for it in out["test"]] +
                  [dict(id=it["id"], dataset="metaqa_ntm", text="[]") for it in out["test"]], pf)
    with contextlib.redirect_stdout(io.StringIO()):
        RA.main(["--data", os.path.join(tmp, "data"), "--datasets", "metaqa,metaqa_ntm", "--split", "test",
                 "--metaqa-graph", os.path.join(tmp, "mg.npz"), "--planner", "plans:" + pf,
                 "--out", os.path.join(tmp, "run_shared_ids")])
    rp = os.path.join(tmp, "run_shared_ids", "records_test.json")
    recs = json.load(open(rp))
    check(all(r["plan_exact"] for r in recs if r["dataset"] == "metaqa") and
          not any(r["plan_exact"] for r in recs if r["dataset"] == "metaqa_ntm"),
          "questions that share an id are executed with their own dataset's plan")
    check(len(CMP.rows_of(rp, "all")) == len(recs) == 2 * len(out["test"]),
          "paired comparisons keep both datasets when ids are shared")
    # study3.py refuses to mix planners in one folder
    sys.path.insert(0, os.path.join(ROOT, "lab"))
    from adaptive import study3 as S3
    P = dict(out=tmp, sft=os.path.join(tmp, "sft"), planner=os.path.join(tmp, "planner"))
    os.makedirs(os.path.join(P["planner"], "best"))
    open(os.path.join(P["planner"], "best", "adapter_config.json"), "w").close()

    def refused(mix, joint, para):
        os.makedirs(P["sft"], exist_ok=True)
        with open(os.path.join(P["sft"], "sft_info.json"), "w") as f:
            json.dump(dict(mix=mix), f)
        try:
            S3.check_folder(types.SimpleNamespace(joint=joint, para_train=para), P)
            return False
        except SystemExit:
            return True
    para_mix = S3.MIX_BIO + "," + S3.MIX_PARA
    check(not refused(para_mix, False, True) and refused(para_mix, True, True) and refused(para_mix, False, False)
          and refused(para_mix + "," + S3.MIX_MQA, False, True) and not refused(para_mix + "," + S3.MIX_MQA, True, True),
          "study3.py stops when --joint / --para-train do not match the planner's data in --out")
    ns = lambda **k: types.SimpleNamespace(**dict(dict(joint=True, max_steps=None, patience=0, dev_n=0, seed=None,
                                                       eval_every=None, ops=False), **k))
    Pq = dict(sft="s", graph="g", planner="p", mgraph="m", metaqa=True)
    cmd0 = S3.train_steps(ns(), dict(backbone="b"), Pq)[0].cmd
    cmd1 = S3.train_steps(ns(seed=2), dict(backbone="b"), Pq)[0].cmd
    check("--seed" not in cmd0 and cmd1[cmd1.index("--seed") + 1] == "2" and cmd1[cmd1.index("--patience") + 1] == "0"
          and cmd1[cmd1.index("--dev-n") + 1] == "0", "study3.py passes --seed, --patience and --dev-n to planner training")
    # PrimeKG-style items on the named graph
    Gp = named_graph()
    lexp = Lexicon(LEXICONS["primekg"])
    mtp = SeedMatcher(Gp, lexp)
    it = dict(dataset="biohopr3", source="Aspirin", sig=[["indication", "disease"], ["disease_protein", "gene/protein"],
                                                         ["drug_protein", "drug"]])
    okp = sum(check_target(make_target(it, rng), it, Gp, lexp, mtp, Gp.idx["100"])[0] for _ in range(20))
    check(okp == 20, "3-hop PrimeKG targets parse back (%d/20)" % okp)
    q = D.render("drug", ["indication", "disease_protein", "drug_protein"], ["disease", "gene/protein", "drug"],
                 "Aspirin", random.Random(0))
    check(q.startswith("Name a drug that is associated with a gene/protein that is") and q.endswith("drug Aspirin."),
          "3-hop question wording: %s" % q)
    shutil.rmtree(tmp)


def test_error_analysis():
    from adaptive import error_analysis as EA
    cnt = EA.type_counter("primekg")
    sig = [["disease_phenotype", "disease"], ["disease_protein", "gene/protein"], ["drug_protein", "drug"]]
    orig = "Name a drug that is associated with a gene/protein that is related to a disease that has phenotype Astasia."
    check(EA.dropped_types(orig, "Identify a medication linked to a gene or protein involved in causing Astasia.", sig,
                           cnt) == ["disease"], "a paraphrase that loses the disease hop is flagged")
    check(EA.dropped_types(orig, "Which drugs are linked to genes tied to a disorder showing Astasia?", sig, cnt) == [],
          "a paraphrase that keeps every hop type under synonyms is not flagged")
    cm = EA.type_counter("metaqa")
    check(EA.dropped_types("which movies share the screenwriter with [X]", "which films share with [X]",
                           [["written_by", "person"], ["written_by", "movie"]], cm) == ["person"],
          "MetaQA: the dropped screenwriter hop is flagged; entity names in brackets do not count")
    check(EA.role_case("When were the films directed by [B] released", "when were the films written by [B] released",
                       "written_by") == "replaced by another role's word"
          and EA.role_case("which acted in [B] films", "who acted in the films written by [B]", "written_by")
          == "no role word left"
          and EA.role_case("films penned by [B]", "films written by [B]", "starred_actors") == "original lacks it too"
          and EA.role_case("who wrote [B]", "who wrote [B]", "written_by") == "role word kept",
          "person-role words: kept, replaced, gone, absent from the original")
    base = dict(depth=2, depth_pred=2, seed_ok=True, plan_exact=False, sig=[["starred_actors", "movie"],
                ["directed_by", "person"]], hops=[dict(target_type="movie", families=["starred_actors"]),
                                                  dict(target_type="person", families=["written_by"])])
    check(EA.error_class(dict(base, _f1=0.0)) == "relation" and EA.error_class(dict(base, _f1=1.0)) == "correct"
          and EA.error_class(dict(base, _f1=0.0, depth_pred=1)) == "depth"
          and EA.error_class(dict(base, _f1=0.5, plan_exact=True)) == "exact plan, F1 < 1",
          "error classes follow the pipeline order")


def test_latency():
    from adaptive import latency as LT
    rows = [dict(id="q%03d" % i, dataset=ds, depth=d) for ds in ("biohopr", "biohopr3") for d in (1, 2)
            for i in range(10)] + [dict(id="r%03d" % i, dataset="biohopr3", depth=3) for i in range(7)]
    got = LT.pick(rows, 12)
    per = {}
    for it in got:
        per[(it["dataset"], it["depth"])] = per.get((it["dataset"], it["depth"]), 0) + 1
    check(len(got) == 12 and per[("biohopr", 1)] == 3 and per[("biohopr", 2)] == 3 and per[("biohopr3", 3)] == 2
          and len(set(id(x) for x in got)) == 12 and LT.pick(rows, 12) == got,
          "sample: evenly spread over (dataset, depth), remainder to the first groups")
    check([it["id"] for it in LT.pick([dict(id="a%d" % i, dataset="x", depth=1) for i in range(9)], 3)] ==
          ["a0", "a3", "a6"], "sample: evenly spaced by id within a group")
    G = named_graph()
    lex = Lexicon(LEXICONS["primekg"])

    class E(object):
        pass
    env = E()
    env.G, env.lex, env.matcher, env.kind = G, lex, SeedMatcher(G, lex), "primekg"
    plan = lambda it: (json.dumps([{"sub_query": "List the diseases treated by Aspirin."}]), 30, 12)
    it = dict(id="x1", dataset="biohopr", depth=1, question="Name a disease that is treated by drug Aspirin.",
              gold=["headache"])
    r = LT.request(plan, dict(relations="cue", cut="top25"), it, env, None, 3)
    check(r["depth_pred"] == 1 and r["k"] == 25 and r["f1"] == 1.0 and r["n_new"] == 12 and r["n_candidates"] == 1
          and abs(r["total_ms"] - (r["plan_ms"] + r["graph_ms"])) < 0.01, "one timed request: plan, hops, answers, F1")
    S = LT.summarize([dict(r, total_ms=float(v), graph_ms=1.0) for v in range(1, 101)])
    check(S["n"] == 100 and abs(S["median_ms"] - 50.5) < 1e-9 and abs(S["p95_ms"] - 95.05) < 1e-9 and S["max_ms"] == 100
          and S["calls"] == 1.0, "latency summary: median, p95, max")


def ops_graph():
    """named_graph() plus a second target of Aspirin and a 2005/2010 MetaQA-style corner (movies, years)."""
    nodes = [("Aspirin", "drug"), ("headache", "disease"), ("migraine", "disease"), ("PTGS2", "gene/protein"),
             ("PTGS1", "gene/protein"), ("nausea", "effect/phenotype"), ("F11", "gene/protein"), ("Ibuprofen", "drug"),
             ("Naproxen", "drug")]
    E = [(0, 1, "indication"), (7, 2, "indication"), (8, 1, "indication"), (0, 3, "drug_protein"),
         (0, 6, "drug_protein"), (7, 4, "drug_protein"), (8, 4, "drug_protein"), (1, 3, "disease_protein"),
         (2, 4, "disease_protein"), (0, 5, "drug_effect"), (7, 5, "drug_effect"), (1, 5, "disease_phenotype_positive")]
    ids = [str(200 + i) for i in range(len(nodes))]
    return TypedGraph.from_edges(ids, [n for n, _ in nodes], [t for _, t in nodes], [a for a, _, _ in E],
                                 [b for _, b, _ in E], [r for _, _, r in E], both_directions=True)


def movie_graph():
    nodes = [("Ada Mills", "person"), ("Ben Okafor", "person"), ("Blue Harbor", "movie"), ("Night Ledger", "movie"),
             ("Paper Kites", "movie"), ("2001", "year"), ("2007", "year"), ("2012", "year"), ("French", "language")]
    E = [(2, 0, "directed_by"), (3, 0, "directed_by"), (4, 0, "directed_by"), (3, 1, "starred_actors"),
         (4, 1, "starred_actors"), (2, 5, "release_year"), (3, 6, "release_year"), (4, 7, "release_year"),
         (4, 8, "in_language")]
    return TypedGraph.from_edges([n for n, _ in nodes], [n for n, _ in nodes], [t for _, t in nodes],
                                 [a for a, _, _ in E], [b for _, b, _ in E], [r for _, _, r in E], both_directions=True)


def test_program():
    from adaptive import program as PG
    rng = random.Random(7)
    # 1) a chain run step by step equals executor.execute (scores and order)
    G, adj, ty, ids = random_graph(rng)
    types = ["drug", "disease", "gene/protein", "effect/phenotype"]
    same = 0
    for trial in range(60):
        seeds = rng.sample(range(G.n), rng.randint(1, 3))
        hops = []
        for _ in range(rng.randint(1, 3)):
            fam = rng.choice(FAM_PAIRS)
            hops.append(Hop(rng.choice(types), [fam[0], "inv_" + fam[0]] if rng.random() < 0.7 else None))
        steps = [dict(op="hop", src=None if i == 0 else i - 1, seeds=seeds if i == 0 else [], hop=h, type=h.target_type)
                 for i, h in enumerate(hops)]
        r1 = PG.run_program(G, dict(chain=False, steps=steps))
        r0 = execute(G, seeds, hops)
        same += list(r1["ranked"]) == list(r0["ranked"]) and np.allclose(r1["score"], r0["score"])
    check(same == 60, "a chain executed step by step equals executor.execute (%d/60)" % same)
    # 2) set operations, counts and membership against brute force
    ok = 0
    for trial in range(60):
        a, b = rng.sample(range(G.n), 2)
        t = rng.choice(types)
        sa, sb = brute_nbrs(adj, ty, a, t), brute_nbrs(adj, ty, b, t)
        steps = [dict(op="hop", src=None, seeds=[a], hop=Hop(t), type=t),
                 dict(op="hop", src=None, seeds=[b], hop=Hop(t), type=t)]
        got = {}
        for op in ("and", "or", "minus"):
            r = PG.run_program(G, dict(chain=False, steps=steps + [dict(op=op, args=[0, 1], type=t)]))
            got[op] = set(r["ranked"].tolist())
        ct = rng.choice(types)
        cnt = {u: len(brute_nbrs(adj, ty, u, ct)) for u in sa}
        r = PG.run_program(G, dict(chain=False, steps=steps[:1] + [dict(op="most", src=0, count_type=ct,
                                                                         count_rels=None, type=t)]))
        best = {u for u, c in cnt.items() if cnt and c == max(cnt.values())}
        r2 = PG.run_program(G, dict(chain=False, steps=steps[:1] + [dict(op="more", src=0, n=1, count_type=ct,
                                                                          count_rels=None, type=t)]))
        r3 = PG.run_program(G, dict(chain=False, steps=steps[:1] + [dict(op="count", src=0)]))
        v = rng.randrange(G.n)
        r4 = PG.run_program(G, dict(chain=False, steps=steps[:1] + [dict(op="verify", src=0, entity=v)]))
        ok += (got["and"] == sa & sb and got["or"] == sa | sb and got["minus"] == sa - sb
               and set(r["ranked"].tolist()) == best and set(r2["ranked"].tolist()) == {u for u, c in cnt.items() if c > 1}
               and r3["ranked"] == [str(len(sa))] and r4["ranked"] == ["yes" if v in sa else "no"])
    check(ok == 60, "and / or / minus / most / more / count / verify = brute force (%d/60)" % ok)
    # a skeleton filled from a question without its number (a missed template on a paraphrase): empty, not a crash
    t = types[0]
    base = [dict(op="hop", src=None, seeds=[0], hop=Hop(t), type=t)]
    r5 = PG.run_program(G, dict(chain=False, steps=base + [dict(op="fewer", src=0, n=None, count_type=t,
                                                                 count_rels=None, type=t)]))
    r6 = PG.run_program(G, dict(chain=False, steps=base + [dict(op="after", src=0, year=None, type=t)]))
    check(len(r5["ranked"]) == 0 and "needs a number" in " ".join(r5["notes"]) and len(r6["ranked"]) == 0
          and "needs a year" in " ".join(r6["notes"]), "a comparison with no number or year returns nothing")
    # the template planners read entities from the question itself, which may end with the entity and "?"
    Gn = named_graph()
    lexn = Lexicon(LEXICONS["primekg"])
    mtn = SeedMatcher(Gn, lexn)
    got = lambda q: [Gn.names[u] for u in BL.entities_in_order(q, Gn, lexn, mtn)]
    check(got("How many diseases are treated by drug Aspirin?") == ["Aspirin"]
          and got("Is migraine a disease that is treated by drug Ibuprofen?") == ["migraine", "Ibuprofen"]
          and got('Which drug treats "headache"!') == ["headache"]
          and [Gn.names[u] for u in BL.question_seeds("Which disease is treated by Aspirin?", Gn, lexn, mtn)] == ["Aspirin"],
          "question entities found before ?, ! and quotation marks, in order of appearance")
    # 3) parsing canonical sub-queries, then execution (PrimeKG lexicon)
    G = ops_graph()
    lex = Lexicon(LEXICONS["primekg"])
    mt = SeedMatcher(G, lex)
    run = lambda sqs, rule=True: PG.run_program(G, PG.parse_program(sqs, G, lex, mt), exclude_seeds=rule)
    names = lambda r: sorted(G.names[u] for u in r["ranked"]) if r["kind"] == "set" else r["ranked"]
    conj = ["Retrieve the drugs that treat headache.", "Retrieve the drugs that target PTGS2.",
            "Keep the drugs that are in both step 1 and step 2."]
    cases = [
        (conj, ["Aspirin"]),
        (["Retrieve the drugs that treat headache.", "Retrieve the drugs that target PTGS1.",
          "Remove the drugs of step 2 from step 1."], ["Aspirin"]),
        (["Retrieve the drugs that treat headache.", "Retrieve the drugs that treat migraine.",
          "Combine the drugs of step 1 and step 2."], ["Aspirin", "Ibuprofen", "Naproxen"]),
        (["Retrieve the drugs that treat headache.", "Keep the drug among them with the most target genes/proteins."],
         ["Aspirin"]),
        (["Retrieve the drugs that treat headache.", "Keep the drug among them with the fewest target genes/proteins."],
         ["Naproxen"]),
        (["Retrieve the drugs that treat headache.", "Keep the drugs among them with more than 1 target genes/proteins."],
         ["Aspirin"]),
        (["Retrieve the drugs with side effect nausea.", "Count them."], ["2"]),
        (["Retrieve the drugs that treat headache.", "Check whether Ibuprofen is among them."], ["no"]),
        (["Retrieve the drugs that treat headache.", "Check whether Naproxen is among them."], ["yes"]),
        (["Retrieve the diseases associated with PTGS2.", "Retrieve the diseases that have phenotype nausea.",
          "Keep the diseases that are in both step 1 and step 2.", "List the drugs that treat those diseases."],
         ["Aspirin", "Naproxen"]),
        (["Retrieve the drugs that treat headache.", "Retrieve the drugs that target PTGS1.",
          "Keep the drugs of step 1 that are not in step 2."], ["Aspirin"]),
    ]
    good = [names(run(sqs)) == want for sqs, want in cases]
    check(all(good), "canonical program plans parse and execute: %s" % good)
    pc = PG.parse_program(["List the diseases treated by Aspirin.", "Retrieve the genes/proteins associated with "
                                                                    "those diseases."], G, lex, mt)
    rc = PG.run_program(G, pc, exclude_seeds=True)
    r0 = execute(G, pc["plan"]["seeds"], pc["plan"]["hops"], exclude_seeds=True) if pc["chain"] else None
    check(pc["chain"] and list(rc["ranked"]) == list(r0["ranked"]), "a chain plan stays a chain (build_plan, execute)")
    from adaptive.datasets import FAMILY_RELS
    gold = PG.steps_from_gold([dict(op="hop", seed="headache", fam="indication", type="drug"),
                               dict(op="hop", seed="PTGS2", fam="drug_protein", type="drug"),
                               dict(op="and", args=[0, 1])], G, {n.lower(): i for i, n in enumerate(G.names)},
                              FAMILY_RELS)
    pp = PG.parse_program(conj, G, lex, mt)
    pw = PG.parse_program(conj[:1] + ["Retrieve the drugs that target PTGS1."] + conj[2:], G, lex, mt)
    check(PG.program_matches(pp, gold) and not PG.program_matches(pw, gold),
          "exact program: the gold conjunction matches, a wrong second entity does not")
    # 4) MetaQA year filters and the topic entity rule
    M = movie_graph()
    lxm = Lexicon(LEXICONS["metaqa"])
    mtm = SeedMatcher(M, lxm)
    runm = lambda sqs: PG.run_program(M, PG.parse_program(sqs, M, lxm, mtm), exclude_seeds="layers")
    nm = lambda r: sorted(M.names[u] for u in r["ranked"])
    d = "Retrieve the movies directed by [Ada Mills]."
    yr = [nm(runm([d, "Keep the most recent movie among them."])), nm(runm([d, "Keep the earliest movie among them."])),
          nm(runm([d, "Keep the movies among them released after 2005."])),
          nm(runm([d, "Keep the movies among them released before 2010."])),
          nm(runm([d, "Retrieve the movies starring [Ben Okafor].", "Keep the movies that are in both step 1 and step 2.",
                   "Keep the earliest movie among them."]))]
    check(yr == [["Paper Kites"], ["Blue Harbor"], ["Night Ledger", "Paper Kites"], ["Blue Harbor", "Night Ledger"],
                 ["Night Ledger"]], "MetaQA year filters: %s" % yr)
    rp = runm([d, "List the actors who starred in those movies."])
    check(nm(rp) == ["Ben Okafor"], "chain through a program-free plan keeps the MetaQA rule: %s" % nm(rp))


def test_opsgen():
    """Generated operation questions on a synthetic PrimeKG-like graph: every type appears, gold = the gold
    program executed, every plan target parses back into its program, the program baselines run."""
    from adaptive import opsgen as O
    from adaptive import program as PG
    from adaptive.datasets import FAMILY_RELS
    from adaptive.targets import make_program_target, check_program_target
    rng = random.Random(5)
    fams = [("drug_protein", "drug", "gene/protein"), ("disease_protein", "disease", "gene/protein"),
            ("indication", "drug", "disease"), ("drug_effect", "drug", "effect/phenotype"),
            ("disease_phenotype_positive", "disease", "effect/phenotype")]
    types = ["drug", "disease", "gene/protein", "effect/phenotype"]
    n = 600
    ty = [types[i % 4] for i in range(n)]
    names = ["%s item %d" % (t.split("/")[0], i) for i, t in enumerate(ty)]
    by = {t: [i for i in range(n) if ty[i] == t] for t in types}
    src, dst, rel = [], [], []
    for _ in range(4500):
        r, a, b = rng.choice(fams)
        src.append(rng.choice(by[a]))
        dst.append(rng.choice(by[b]))
        rel.append(r)
    G = TypedGraph.from_edges([str(i) for i in range(n)], names, ty, src, dst, rel, both_directions=True)
    out, st = O.build(G, "primekg", per_type=25, seed=1, verbose=False)
    items = out["train"] + out["dev"] + out["test"]
    check({it["qtype"] for it in items} == set(O.QTYPES) and all(st["kept %s" % q] == 25 for q in O.QTYPES),
          "every question type is generated: %s" % {q: st.get("kept %s" % q) for q in O.QTYPES})
    pos = {nm.lower(): i for i, nm in enumerate(G.names)}
    lex = Lexicon(LEXICONS["primekg"])
    mt = SeedMatcher(G, lex)
    same = sum(O.Ctx(G, "primekg", 0).gold(it["program"])[1] == it["gold"] for it in items)
    check(same == len(items), "gold = the gold program executed (%d/%d)" % (same, len(items)))
    r2 = random.Random(0)
    back = sum(check_program_target(make_program_target(it, r2), it, G, lex, mt, pos)[0] for it in items)
    check(back == len(items), "every plan target parses back into its gold program (%d/%d)" % (back, len(items)))
    srcs = {sp: {it["source"] for it in out[sp]} for sp in out}
    check(not (srcs["train"] & srcs["test"]) and not (srcs["dev"] & srcs["test"]), "no first topic entity shared "
                                                                                  "between train and test")
    kinds = {(it["qtype"], it["answer_kind"]) for it in items}
    check(("count", "count") in kinds and ("verify", "verify") in kinds and ("union", "set") in kinds,
          "answer kinds: sets, counts and yes/no")
    pp = BL.fit_program_planner(out["train"], G, lex, mt)
    ok = 0
    for it in out["test"]:
        parsed = BL.program_plan(pp, it, G, lex, mt, FAMILY_RELS)
        r = PG.run_program(G, parsed, exclude_seeds=True)
        ok += r["kind"] in ("set", "count", "verify")
    check(ok == len(out["test"]), "the program baselines plan and run every test question (%d)" % ok)


# ---------------------------------------------------------------- learned relations (relscore.py)
REL_PHRASES = {
    ("indication", "disease"): ["diseases treated by {ref}", "diseases that {ref} can treat", "indications of {ref}"],
    ("indication", "drug"): ["drugs that treat {ref}", "drugs indicated for {ref}", "drugs used to treat {ref}"],
    ("contraindication", "disease"): ["diseases in which {ref} is contraindicated",
                                      "diseases where {ref} must be avoided"],
    ("contraindication", "drug"): ["drugs contraindicated in {ref}", "drugs to avoid in {ref}"],
    ("drug_effect", "effect/phenotype"): ["side effects of {ref}", "adverse effects of {ref}"],
    ("drug_effect", "drug"): ["drugs with side effect {ref}", "drugs that cause {ref}"],
    ("disease_protein", "gene/protein"): ["genes/proteins associated with {ref}", "genes/proteins implicated in {ref}"],
    ("disease_protein", "disease"): ["diseases associated with {ref}", "diseases linked to {ref}"],
    ("drug_protein", "gene/protein"): ["genes/proteins targeted by {ref}", "target genes/proteins of {ref}"],
    ("drug_protein", "drug"): ["drugs that target {ref}", "drugs that bind {ref}"],
    ("disease_phenotype_positive", "effect/phenotype"): ["phenotypes of {ref}", "symptoms of {ref}"],
    ("disease_phenotype_positive", "disease"): ["diseases with phenotype {ref}", "diseases whose symptoms include {ref}"],
}
REL_PLURAL = {"drug": "drugs", "disease": "diseases", "gene/protein": "genes/proteins",
              "effect/phenotype": "effects/phenotypes"}


def relscore_world(seed=1, n_items=640):
    """A PrimeKG-like graph where drug-disease and disease-phenotype hops are ambiguous, items with gold
    relation paths, and 'planner' sub-queries drawn from REL_PHRASES (some outside the hand-written cues)."""
    rng = random.Random(seed)
    kinds = [("drug", "Medix", 30), ("disease", "Morbus", 40), ("gene/protein", "Prot", 50),
             ("effect/phenotype", "Signa", 30)]
    names, types = [], []
    by_t = {}
    for t, pre, n in kinds:
        by_t[t] = list(range(len(names), len(names) + n))
        names += ["%s%02d" % (pre, i) for i in range(n)]
        types += [t] * n
    spec = [("indication", "drug", "disease", 2), ("contraindication", "drug", "disease", 2),
            ("off-label use", "drug", "disease", 1), ("drug_effect", "drug", "effect/phenotype", 2),
            ("drug_protein", "drug", "gene/protein", 2), ("disease_protein", "disease", "gene/protein", 2),
            ("disease_phenotype_positive", "disease", "effect/phenotype", 2),
            ("disease_phenotype_negative", "disease", "effect/phenotype", 1)]
    src, dst, rel = [], [], []
    for r, a, b, per in spec:
        for u in by_t[a]:
            for v in rng.sample(by_t[b], per):
                src.append(u)
                dst.append(v)
                rel.append(r)
    ids = ["n%04d" % i for i in range(len(names))]
    G = TypedGraph.from_edges(ids, names, types, src, dst, rel, both_directions=True)
    fams = sorted({r for r, _, _, _ in spec})
    frels = {f: [f, "inv_" + f] for f in fams}
    steps = {}                                         # type -> [(family, next type)] with phrases
    for (f, t) in REL_PHRASES:
        for r, a, b, _ in spec:
            if r == f:
                frm = a if t == b else b
                steps.setdefault(frm, []).append((f, t))
    items, plans = [], {}
    k = 0
    while len(items) < n_items:
        t0 = rng.choice(["drug", "disease"])
        s = rng.choice(by_t[t0])
        sig, cur = [], t0
        for _ in range(rng.choice([1, 2])):
            f, t = rng.choice(steps[cur])
            sig.append([f, t])
            cur = t
        r = execute(G, [s], [Hop(t, frels[f]) for f, t in sig], exclude_seeds=True)
        gold = [G.names[u] for u in r["ranked"]]
        if not gold:
            continue
        sqs = []
        for j, (f, t) in enumerate(sig):
            ref = names[s] if j == 0 else "those " + REL_PLURAL[sig[j - 1][1]]
            sqs.append("%s %s." % (rng.choice(["List the", "Find the", "Retrieve the"]),
                                   rng.choice(REL_PHRASES[(f, t)]).format(ref=ref)))
        split = "train" if k < n_items * 0.65 else ("dev" if k < n_items * 0.8 else "test")
        it = dict(id="syn-%d" % k, dataset="biohopr3", split=split, depth=len(sig), question=" ".join(sqs),
                  source=names[s], source_type=t0, gold=gold, sig=sig, chain=[], group="syn-%d" % k)
        items.append(it)
        plans[("biohopr3", it["id"])] = dict(id=it["id"], dataset="biohopr3", sub_queries=sqs)
        k += 1
    return G, items, plans, frels


def test_relscore():
    import types as _types
    from adaptive import relscore as RS
    G, items, plans, frels = relscore_world()
    lex = Lexicon(LEXICONS["primekg"])
    mt = SeedMatcher(G, lex)
    pos = {nm.lower(): i for i, nm in enumerate(G.names)}
    env = _types.SimpleNamespace(G=G, lex=lex, matcher=mt, source_pos=lambda it: pos.get(it["source"].lower()))
    split = lambda s: [it for it in items if it["split"] == s]
    tr, st = RS.build_examples(split("train"), plans, env, frels)
    dv, _ = RS.build_examples(split("dev"), plans, env, frels)
    check(st["items used"] == len(split("train")) and all(set(e["gold"]) <= set(e["cands"]) for e in tr),
          "training hops aligned with every gold path (%d hops from %d items)" % (len(tr), st["items used"]))
    check(any(set(e["cands"]) >= {"indication", "contraindication"} for e in tr),
          "candidates come from the frontier: drug-disease hops offer indication and contraindication")
    sc = RS.RelationScorer(bits=18)
    with contextlib.redirect_stdout(io.StringIO()):
        sc.fit(tr, dv, epochs=8, seed=0)
    ev, _ = RS.evaluate_hops(sc, dv)
    check(ev["multi"]["learned"] >= 0.97, "learned relations on ambiguous dev hops: %.3f (hand-written cues %.3f)" % (
        ev["multi"]["learned"], ev["multi"]["lexicon"]))
    avoid = [e for e in dv if "avoid" in e["text"]]
    check(avoid and all(sc.predict(e) == "contraindication" for e in avoid) and
          not any(e["lexicon"] == ["contraindication"] for e in avoid),
          "a wording outside the hand-written cues ('to avoid in') is learned (%d hops)" % len(avoid))
    # execution with the chooser = execution along the gold path
    choose = RS.make_chooser(G, sc)
    same = n = 0
    for it in split("test"):
        pl = build_plan(plans[("biohopr3", it["id"])]["sub_queries"], G, lex, mt, relations="learned")
        r = execute(G, pl["seeds"], pl["hops"], exclude_seeds=True, chooser=choose)
        rg = execute(G, [pos[it["source"].lower()]], [Hop(t, frels[f]) for f, t in it["sig"]], exclude_seeds=True)
        same += r["ranked"].tolist() == rg["ranked"].tolist()
        n += 1
    check(same >= 0.95 * n, "learned-relation plans return the gold path's answers on %d of %d test items" % (same, n))
    pl = build_plan(["List the diseases treated by Medix03.", "Find the genes/proteins associated with those diseases."],
                    G, lex, mt, relations="learned")
    check(all(h.choose and h.relations is None for h in pl["hops"]) and "Medix03" not in pl["hops"][0].ctx["text"]
          and pl["hops"][1].ctx["prev"] == "disease", "build_plan(relations='learned'): hops to choose, seed masked")
    r = execute(G, pl["seeds"], pl["hops"], chooser=choose)
    check([sorted({RS.family(x) for x in c}) for c in r["chosen"]] == [["indication"], ["disease_protein"]],
          "execute() records the relation picked at every hop: %s" % r["chosen"])
    try:
        build_plan(["List the drugs."], G, lex, mt, relations="lexicon")
        check(False, "an unknown relations mode is refused")
    except ValueError:
        check(True, "an unknown relations mode is refused")
    tmp = tempfile.mkdtemp()
    sc.save(os.path.join(tmp, "m.npz"))
    sc2 = RS.RelationScorer.load(os.path.join(tmp, "m.npz"))
    check(all(sc.rank(e["text"], e["prev"], e["target"], e["cands"]) == sc2.rank(e["text"], e["prev"], e["target"],
                                                                                    e["cands"]) for e in dv),
          "scorer save/load round trip")
    # unseen relation names: only the word-overlap features carry over
    rr = random.Random(3)
    words = ["alpha%s" % c for c in "bcdfghjklmnpqrstvwxz"] + ["beta%s" % c for c in "bcdfghjklmnpqrstvwxz"]
    syn = []
    for i in range(300):
        w, o = rr.sample(words, 2)
        g, d = "rel_%s_%d" % (w, i), "rel_%s_%d" % (o, i + 1000)
        syn.append(dict(text="find the %s of it" % w, prev="SEED", target="", cands=sorted([g, d]), gold=[g]))
    so = RS.RelationScorer(bits=16)
    with contextlib.redirect_stdout(io.StringIO()):
        so.fit(syn[:250], syn[250:], epochs=5)
    new = [dict(text="find the gamma%d of it" % i, prev="SEED", target="", cands=sorted(["rel_gamma%d_x" % i,
           "rel_delta%d_y" % i]), gold=["rel_gamma%d_x" % i]) for i in range(30)]
    check(so.accuracy(new) == 1.0, "relation names never seen in training are scored by word overlap (%.2f)" %
          so.accuracy(new))
    # end to end: relscore.py fit from a data folder, then run_adaptive.py --relations learned
    from adaptive import run_adaptive as RA
    G.save(os.path.join(tmp, "g.npz"))
    for s in ("train", "dev", "test"):
        D.write_jsonl(split(s), os.path.join(tmp, "data", "biohopr3", s + ".jsonl"))
        D.write_jsonl([plans[("biohopr3", it["id"])] for it in split(s)], os.path.join(tmp, "plans_%s.jsonl" % s))
    import adaptive.datasets as _D
    keep = dict(_D.FAMILY_RELS)
    _D.FAMILY_RELS.update(frels)                  # the synthetic families (FAMILY_RELS keys are the lexicon's)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            RS.main(["fit", "--data", os.path.join(tmp, "data"), "--train-datasets", "biohopr3", "--graph",
                     os.path.join(tmp, "g.npz"), "--train-plans", os.path.join(tmp, "plans_train.jsonl"),
                     "--dev-plans", os.path.join(tmp, "plans_dev.jsonl"), "--out", os.path.join(tmp, "rs"),
                     "--bits", "18", "--epochs", "6"])
            m = RA.main(["--data", os.path.join(tmp, "data"), "--datasets", "biohopr3", "--split", "test", "--graph",
                         os.path.join(tmp, "g.npz"), "--planner", "plans:" + os.path.join(tmp, "plans_test.jsonl"),
                         "--relations", "learned", "--relscorer", os.path.join(tmp, "rs", "model.npz"),
                         "--out", os.path.join(tmp, "run")])
        info = json.load(open(os.path.join(tmp, "rs", "fit_info.json")))
        recs = json.load(open(os.path.join(tmp, "run", "records_test.json")))
        check(info["dev"]["multi"]["learned"] >= 0.95 and info["dev"]["multi"]["lexicon"] < info["dev"]["multi"]["learned"],
              "relscore.py fit: dev accuracy %.3f, hand-written cues on the same hops %.3f" % (
                  info["dev"]["multi"]["learned"], info["dev"]["multi"]["lexicon"]))
        check(m["relations"] == "learned" and all(h.get("choose") and h["relations"] for r in recs for h in r["hops"])
              and np.mean([r["plan_exact"] for r in recs]) >= 0.95,
              "run_adaptive.py --relations learned: chosen relations recorded, exact paths %.3f" % np.mean(
                  [r["plan_exact"] for r in recs]))
        refused = 0
        for extra in ([], ["--relscorer", os.path.join(tmp, "rs", "model.npz"), "--planner", "oracle"]):
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    RA.main(["--data", os.path.join(tmp, "data"), "--datasets", "biohopr3", "--split", "test", "--graph",
                             os.path.join(tmp, "g.npz"), "--planner", "plans:" + os.path.join(tmp, "plans_test.jsonl"),
                             "--relations", "learned", "--out", os.path.join(tmp, "run2")] + extra)
            except SystemExit:
                refused += 1
        check(refused == 2, "learned relations are refused without a scorer or with a planner that has no sub-queries")
    finally:
        _D.FAMILY_RELS.clear()
        _D.FAMILY_RELS.update(keep)
    # study3.py relscore steps
    sys.path.insert(0, os.path.join(ROOT, "lab"))
    from adaptive import study3 as S3
    P = dict(out=tmp, data="d", graph="g.npz", mgraph="m.npz", metaqa=True, runs=os.path.join(tmp, "runs"),
             plans=os.path.join(tmp, "plans"))
    st3 = S3.relscore_steps(_types.SimpleNamespace(joint=True, ops=False), dict(config_path="c.json"), P)
    names = [s.name for s in st3]
    fit = st3[0].cmd
    check(names[0].startswith("relation scorer fit") and "K model (learned)" in names and
          "compare metaqa_learned_vs_cue" in names and "compare learned_vs_off_all" in names and
          sum(1 for x in fit if x.endswith(".jsonl") and "_train_" in os.path.basename(x)) == 2 and
          fit[fit.index("--metaqa-graph") + 1] == "m.npz",
          "study3.py relscore: fit on the train plans of both graphs, K model, test runs, comparisons (%d steps)" % len(st3))
    shutil.rmtree(tmp)


# ---------------------------------------------------------------- WebQSP / CWQ (fbdata.py)
def rog_rows():
    """Rows in the RoG release format (id, question, answer, q_entity, a_entity, graph)."""
    noise = [["P!nk", "freebase.valuenotation.is_reviewed", "Gender"]]
    return {
        "train": [
            dict(id="WebQTrn-0", question="what is the name of justin bieber brother", answer=["Jaxon Bieber"],
                 q_entity=["Justin Bieber"], a_entity=["Jaxon Bieber"],
                 graph=[["Justin Bieber", "people.person.sibling_s", "m.0gxnnwc"],
                        ["m.0gxnnwc", "people.sibling_relationship.sibling", "Jaxon Bieber"],
                        ["m.0gxnnwc", "people.sibling_relationship.sibling", "Justin Bieber"],
                        ["Justin Bieber", "people.person.gender", "Male"]] + noise),
            dict(id="WebQTrn-1", question="what country is paris the capital of", answer=["France"],
                 q_entity=["Paris"], a_entity=["France"],
                 graph=[["France", "location.country.capital", "Paris"], ["France", "location.location.contains",
                                                                         "Lyon"]] + noise)],
        "validation": [
            dict(id="WebQTrn-2", question="when was barack obama born", answer=["1961-08-04"],
                 q_entity=["Barack Obama"], a_entity=["1961-08-04"],
                 graph=[["Barack Obama", "people.person.date_of_birth", "1961-08-04"]])],
        "test": [
            dict(id="WebQTest-0", question="who directed the film that starred a and b", answer=["Dir X", "Dir Y"],
                 q_entity=["Actor A", "Actor B"], a_entity=["Dir X", "Dir Y"],
                 graph=[["Film F", "film.film.starring", "m.0aaa"], ["m.0aaa", "film.performance.actor", "Actor A"],
                        ["Film F", "film.film.directed_by", "Dir X"], ["Film G", "film.film.directed_by", "Dir Y"],
                        ["Film G", "film.film.starring", "m.0bbb"], ["m.0bbb", "film.performance.actor", "Actor B"]]),
            dict(id="WebQTest-1", question="what does nobody know", answer=["Lost Answer"], q_entity=["Somebody"],
                 a_entity=["Lost Answer"], graph=[["Somebody", "people.person.gender", "Male"]])],
    }


def test_fbdata():
    from adaptive import fbdata as FB
    tmp = tempfile.mkdtemp()
    src = os.path.join(tmp, "RoG-webqsp")
    for split, rows in rog_rows().items():
        D.write_jsonl(rows, os.path.join(src, split + ".jsonl"))
    with contextlib.redirect_stdout(io.StringIO()):
        FB.main(["convert", "--name", "webqsp", "--src", src, "--out", os.path.join(tmp, "data")])
        FB.main(["stats", "--data", os.path.join(tmp, "data"), "--name", "webqsp"])
    tr = D.read_jsonl(os.path.join(tmp, "data", "webqsp", "train.jsonl"))
    te = D.read_jsonl(os.path.join(tmp, "data", "webqsp", "test.jsonl"))
    dv = D.read_jsonl(os.path.join(tmp, "data", "webqsp", "dev.jsonl"))
    b = tr[0]
    check(b["depth"] == 2 and sorted(map(tuple, b["paths"])) == [
        ("inv_people.sibling_relationship.sibling", "people.sibling_relationship.sibling"),
        ("people.person.sibling_s", "people.sibling_relationship.sibling")] and b["cvt_on_path"],
          "paths through a CVT node: depth 2, both relation sequences that reach the answer: %s" % b["paths"])
    check(tr[1]["paths"] == [["inv_location.country.capital"]] and tr[1]["depth"] == 1,
          "an edge walked backwards is written inv_<relation>: %s" % tr[1]["paths"])
    check(dv[0]["answer_kinds"] == ["literal"] and dv[0]["split"] == "dev", "a date answer is a literal; "
                                                                            "validation -> dev")
    check(te[0]["depth"] == 3 and sorted(map(tuple, te[0]["paths"])) == [
        ("inv_film.performance.actor", "inv_film.film.starring", "film.film.directed_by")] and te[0]["sources"] ==
          ["Actor A", "Actor B"], "two topic entities: shortest paths from either: %s" % te[0]["paths"])
    check(te[1]["depth"] == 0 and te[1]["paths"] == [] and te[1]["answers_in_graph"] == 0,
          "an answer missing from the subgraph has no path")
    trip = FB.load_graph(os.path.join(tmp, "data"), "webqsp", "train", "WebQTrn-0")
    check(trip is not None and len(trip) == 5, "the triples of every question are kept (graphs_<split>.jsonl.gz)")
    st = json.load(open(os.path.join(tmp, "data", "webqsp", "stats.json")))
    s = st["splits"]
    check(s["train"]["shortest_path_depth"] == {"1": 0.5, "2": 0.5} and s["test"]["answer_in_graph_share"] == 0.5 and
          s["test"]["multi_answer_share"] == 0.5 and s["test"]["questions_with_a_path_relation_unseen_in_train"] == 1.0
          and s["train"]["cvt_on_shortest_path"] == 0.5,
          "profile: depth shares, answers in the subgraph, multi-answer share, relations unseen in training, CVT share")
    check(os.path.exists(os.path.join(tmp, "data", "webqsp", "stats.md")), "profile also written as a Markdown table")
    sys.path.insert(0, os.path.join(ROOT, "lab"))
    import types as _types
    from adaptive import study3 as S3
    P = dict(data=os.path.join(tmp, "s3data"))
    st3 = S3.fbdata_steps(_types.SimpleNamespace(fb_src=os.path.join(tmp, "rog")), dict(), P)
    check([s.name for s in st3] == ["download WebQSP and CWQ subgraphs (RoG release)", "data webqsp", "profile webqsp",
                                    "data cwq", "profile cwq"] and st3[0].outputs[0].endswith("DOWNLOAD_OK"),
          "study3.py fbdata: download once, then convert and profile each dataset")
    shutil.rmtree(tmp)


# ---------------------------------------------------------------- E7 pilot (fbqa.py)
def fb_rows(n_per_type=60, seed=0):
    """RoG-format rows over a synthetic Freebase-like world: a birth place (direct), a sibling and a film
    through CVT nodes, a capital walked backwards, and a 2-hop chain (birth place -> containing country);
    every subgraph also carries distractor relations."""
    rng = random.Random(seed)
    rows = {"train": [], "validation": [], "test": []}
    wordings = {
        "birth": ["where was {e} born", "what city was {e} born in", "where is the birthplace of {e}"],
        "sibling": ["who is the brother of {e}", "what is the name of {e} sister", "who are the siblings of {e}"],
        "film": ["what movies did {e} play in", "what films has {e} acted in", "which movie did {e} star in"],
        "capital": ["what country is {e} the capital of", "{e} is the capital of what country",
                    "which nation has {e} as its capital"],
        "chain": ["what country was {e} born in", "in which country was {e} born", "what nation is {e} from by birth"],
    }
    k = 0
    for typ, ws in wordings.items():
        for i in range(n_per_type):
            k += 1
            P, city, ctry = "Person %s %d" % (typ, i), "City %s %d" % (typ, i), "Country %s %d" % (typ, i)
            g = [[P, "people.person.gender", "Male" if i % 2 else "Female"],
                 [P, "common.topic.notable_types", "Person"],
                 [P, "people.person.place_of_birth", city],
                 [city, "location.location.containedby", ctry],
                 ["Other place %d" % i, "location.location.containedby", ctry],
                 [P, "people.person.profession", "Actor"]]
            sib, film = "Sibling of %s %d" % (typ, i), "Film %s %d" % (typ, i)
            g += [[P, "people.person.sibling_s", "m.0sib%s%d" % (typ, i)],
                  ["m.0sib%s%d" % (typ, i), "people.sibling_relationship.sibling", sib],
                  ["m.0sib%s%d" % (typ, i), "people.sibling_relationship.sibling", P],
                  [P, "film.actor.film", "m.0perf%s%d" % (typ, i)],
                  ["m.0perf%s%d" % (typ, i), "film.performance.film", film],
                  ["m.0perf%s%d" % (typ, i), "film.performance.character", "Character %d" % i]]
            if typ == "capital":
                topic, ans = city, [ctry]
                g += [[ctry, "location.country.capital", city], [ctry, "location.country.official_language", "Lang"]]
            else:
                topic = P
                ans = {"birth": [city], "sibling": [sib], "film": [film], "chain": [ctry]}[typ]
            split = ["train", "train", "train", "validation", "test"][i % 5]
            rows[split].append(dict(id="Syn-%s-%d" % (typ, i), question=rng.choice(ws).format(e=topic.lower()),
                                    answer=ans, q_entity=[topic], a_entity=ans, graph=g))
    conj_w = ["which country borders {a} and has {l} as official language", "what country next to {a} speaks {l}",
              "name the country that borders {a} and whose language is {l}"]
    for i in range(n_per_type):
        A, Lg = "Country conj %d" % i, "Language conj %d" % i
        g = [[A, "common.topic.notable_types", "Country"], [Lg, "common.topic.notable_types", "Human Language"]]
        for k in range(4):
            c, cvt = "Neighbour %d-%d" % (i, k), "m.0adj%d%d" % (i, k)
            g += [[A, "location.location.adjoin_s", cvt], [cvt, "location.adjoining_relationship.adjoins", c],
                  [c, "location.country.official_language", Lg if k == 0 else "Other language %d" % k]]
        for k in range(2):
            g.append(["Far country %d-%d" % (i, k), "location.country.official_language", Lg])
        split = ["train", "train", "train", "validation", "test"][i % 5]
        rows[split].append(dict(id="Syn-conj-%d" % i, question=rng.choice(conj_w).format(a=A.lower(), l=Lg.lower()),
                                answer=["Neighbour %d-0" % i], q_entity=[A, Lg], a_entity=["Neighbour %d-0" % i], graph=g))
    rows["test"].append(dict(id="Syn-lost", question="what does nobody know", answer=["Lost"], q_entity=["Nobody"],
                             a_entity=["Lost"], graph=[["Nobody", "people.person.gender", "Male"]]))
    return rows


def test_fbqa():
    from adaptive import fbdata as FB
    from adaptive import fbqa as FQ
    tmp = tempfile.mkdtemp()
    g = FQ.SemGraph([["A", "people.person.sibling_s", "m.0x"], ["m.0x", "people.sibling_relationship.sibling", "B"],
                     ["m.0x", "people.sibling_relationship.sibling", "A"], ["A", "people.person.gender", "Male"],
                     ["C", "location.country.capital", "A"]])
    a, b = g.find("A"), g.find("B")
    sem = g.sem(a)
    check(sem.get("people.person.sibling_s|people.sibling_relationship.sibling") == [b] and
          "people.person.sibling_s" not in sem and sem.get("inv_location.country.capital") == [g.find("C")],
          "a hop through a CVT node is one semantic hop r1|r2 that never returns to the source: %s" % sorted(sem))
    d, seqs, reached = g.shortest([a], [b])
    check(d == 1 and ["people.person.sibling_s|people.sibling_relationship.sibling"] in seqs and reached == ["B"],
          "shortest semantic path through a CVT has depth 1 (both ways into the CVT are kept): %s" % seqs)
    check(FQ.rog_hit(["The United States of America"], ["united states of america"]) == 1.0 and
          FQ.rog_hit(["France"], ["Germany"]) == 0.0, "RoG-style hit: SQuAD normalisation, substring of the list")
    check(FQ.hop_text(dict(question="Where was Justin Bieber born?", sources=["Justin Bieber"])) ==
          "qwwhere where was <e> born", "scorer text: wh marker plus the masked question")
    src = os.path.join(tmp, "src")
    for split, rows in fb_rows().items():
        D.write_jsonl(rows, os.path.join(src, split + ".jsonl"))
    data = os.path.join(tmp, "data")
    rd = os.path.join(tmp, "runs", "fb_webqsp")
    with contextlib.redirect_stdout(io.StringIO()):
        FB.main(["convert", "--name", "webqsp", "--src", src, "--out", data])
        FQ.main(["gold", "--data", data, "--name", "webqsp"])
    sg = {r["id"]: r for r in D.read_jsonl(os.path.join(data, "webqsp", "semgold_train.jsonl"))}
    check(sg["Syn-sibling-0"]["sem_depth"] == 1 and sg["Syn-sibling-0"]["raw_depth"] == 2 and
          ["people.person.sibling_s|people.sibling_relationship.sibling"] in sg["Syn-sibling-0"]["sem_paths"] and
          sg["Syn-chain-0"]["sem_depth"] == 2 and sg["Syn-chain-0"]["sem_paths"] == [
              ["people.person.place_of_birth", "location.location.containedby"]] and
          ["inv_location.country.capital"] in sg["Syn-capital-0"]["sem_paths"],
          "semantic gold: CVT pairs fold to depth 1, chains stay at depth 2, backward edges are inv_")
    with contextlib.redirect_stdout(io.StringIO()):
        FQ.main(["fit", "--data", data, "--name", "webqsp", "--out", os.path.join(rd, "relscore"), "--epochs", "6",
                 "--bits", "18"])
        FQ.main(["depth", "--data", data, "--name", "webqsp", "--out", os.path.join(rd, "depth")])
        for split in ("dev", "test"):
            FQ.main(["run", "--data", data, "--name", "webqsp", "--split", split, "--runs-dir", rd, "--scorer",
                     os.path.join(rd, "relscore", "model.npz"), "--depth-file",
                     os.path.join(rd, "depth", "depth_%s.json" % split)])
        FQ.main(["report", "--data", data, "--name", "webqsp", "--runs-dir", rd, "--boot", "200"])
    fit = json.load(open(os.path.join(rd, "relscore", "fit_info.json")))
    check(fit["dev"]["all"]["acc"] >= 0.95, "learned relations on dev hops of the synthetic world: %s" % fit["dev"])
    dinfo = json.load(open(os.path.join(rd, "depth", "depth_info.json")))
    check(dinfo["splits"]["test"]["accuracy"] >= 0.9, "depth classifier on the synthetic wordings: %s" % dinfo)
    met = json.load(open(os.path.join(rd, "metrics_test.json")))
    R = met["runs"]
    check(R["oracle"]["depth 2"]["macro_f1"] == 1.0 and R["oracle"]["all"]["macro_r"] >= 0.98 *
          met["ceilings"]["all"]["hit"], "oracle paths reach the gold of every reachable question")
    check(R["scorer@gold"]["all"]["macro_f1"] >= 0.95 * R["oracle"]["all"]["macro_f1"] and
          R["scorer@gold"]["all"]["rel1_acc"] >= 0.95, "scorer with gold depth close to the oracle: %s / %s" % (
              R["scorer@gold"]["all"]["macro_f1"], R["oracle"]["all"]["macro_f1"]))
    check(R["scorer@1"]["depth 2"]["macro_f1"] < 0.5 and R["scorer@nb"]["depth 2"]["macro_f1"] >= 0.9,
          "a fixed depth of 1 misses the chains; the classifier's depth answers them")
    check(met["ceilings"]["all"]["hit"] < 1.0 and met["ceilings"]["depth none"]["n"] == 1,
          "ceilings: the question whose answer is not in its subgraph")
    recs = FQ.read_records(os.path.join(rd, "records_scorer_gold_test.jsonl.gz"))
    r0 = [r for r in recs if r["id"] == "Syn-capital-4"][0]
    check(r0["relations"][0][0] == "inv_location.country.capital" and r0["hit1"] == 1.0 and r0["f1"] == 1.0,
          "records keep the chosen relations, Hits@1 and F1: %s" % r0["relations"])
    rep = open(os.path.join(rd, "FB_PILOT_webqsp.md")).read()
    check("Paired bootstrap" in rep and "SubgraphRAG" in rep and "scorer@nb" in rep,
          "report: runs, ceilings, paired bootstrap and published comparators")
    sys.path.insert(0, os.path.join(ROOT, "lab"))
    import types as _types
    from adaptive import study3 as S3
    st = S3.fbpilot_steps(_types.SimpleNamespace(fb_datasets="webqsp"), dict(),
                          dict(data=data, runs=os.path.join(tmp, "runs")))
    check([s.name for s in st] == ["fb gold webqsp", "fb relation scorer webqsp", "fb depth classifier webqsp",
                                   "fb runs webqsp dev", "fb runs webqsp test", "fb report webqsp (always rebuilt)"]
          and all(s.done() for s in st[:5]), "study3.py fbpilot: six steps, done once their outputs exist")
    # ---- GPU stage: planner targets, SFT mix, sub-query scorer, runs with plans
    check(FQ.verbalize("people.person.place_of_birth", "X") == "place of birth of X" and
          FQ.verbalize("inv_location.country.capital", "Paris") == "country whose capital is Paris" and
          FQ.verbalize("people.person.sibling_s|people.sibling_relationship.sibling", "X") ==
          "sibling of X through sibling relationship", "verbalised sub-queries: forward, backward, through a CVT")
    with contextlib.redirect_stdout(io.StringIO()):
        FQ.main(["targets", "--data", data, "--name", "webqsp"])
    tg = {r["id"]: r for r in D.read_jsonl(os.path.join(data, "webqsp", "sft_fb_train.jsonl"))}
    t_cap = [d["sub_query"] for d in json.loads(tg["Syn-capital-0"]["target"])]
    t_chain = [d["sub_query"] for d in json.loads(tg["Syn-chain-0"]["target"])]
    check(len(t_cap) == 1 and t_cap[0].endswith("country whose capital is City capital 0.") and len(t_chain) == 2 and
          t_chain[0].endswith("place of birth of Person chain 0.") and t_chain[1].endswith("containedby of those."),
          "planner targets: one sub-query per semantic hop, the gold path closest to the wording: %s %s" % (
              t_cap, t_chain))
    base = os.path.join(tmp, "e4b")
    D.write_jsonl([dict(id="b%d" % i, dataset="biohopr" if i % 2 else "metaqa", depth=1 + i % 3, question="q%d" % i,
                        target="[]") for i in range(40)], os.path.join(base, "data", "sft", "sft_train.jsonl"))
    D.write_jsonl([dict(id="d%d" % i, dataset="biohopr", depth=1, question="q", target="[]") for i in range(10)],
                  os.path.join(base, "data", "sft", "sft_dev.jsonl"))
    with contextlib.redirect_stdout(io.StringIO()):
        FQ.main(["mix", "--data", data, "--datasets", "webqsp", "--base-sft", os.path.join(base, "data", "sft"),
                 "--out", os.path.join(data, "sft_fb"), "--cap-train", "20", "--replay-train", "12", "--replay-dev", "4"])
    mx = D.read_jsonl(os.path.join(data, "sft_fb", "sft_train.jsonl"))
    cnt = collections.Counter((r["dataset"], r["depth"]) for r in mx)
    check(cnt[("webqsp", 1)] == 20 and cnt[("webqsp", 2)] == 20 and sum(v for k, v in cnt.items() if k[0] != "webqsp")
          == 12, "SFT mix: Freebase targets capped per depth plus an E4b replay sample: %s" % dict(cnt))
    with contextlib.redirect_stdout(io.StringIO()):
        FQ.main(["fit", "--data", data, "--name", "webqsp", "--out", os.path.join(rd, "relscore_sq"), "--epochs", "4",
                 "--bits", "18", "--text", "subquery"])
    fsq = json.load(open(os.path.join(rd, "relscore_sq", "fit_info.json")))
    check(fsq["dev"]["all"]["acc"] >= 0.95, "sub-query scorer on dev hops: %s" % fsq["dev"]["all"])
    plans = []
    for it, tr in FQ.iter_split(data, "webqsp", "test"):
        gs = FQ.load_semgold(data, "webqsp", "test")[it["id"]]
        g = FQ.SemGraph(tr)
        S = FQ.seeds_of(g, it)
        sqs = ["Find the %s." % x for x in FQ.gold_plan(g, S, it, gs["sem_paths"])[1]] if gs["sem_paths"] else \
            ["Find the answer of %s." % it["question"]]
        plans.append(dict(id=it["id"], dataset="webqsp", depth=it["depth"], question=it["question"],
                          text=json.dumps([{"sub_query": x} for x in sqs]), sub_queries=sqs))
    D.write_jsonl(plans, os.path.join(tmp, "plans_test.jsonl"))
    with contextlib.redirect_stdout(io.StringIO()):
        FQ.main(["run", "--data", data, "--name", "webqsp", "--split", "test", "--runs-dir", rd, "--scorer",
                 os.path.join(rd, "relscore", "model.npz"), "--scorer-sq", os.path.join(rd, "relscore_sq", "model.npz"),
                 "--plans", os.path.join(tmp, "plans_test.jsonl"), "--runs", "scorer@plan", "scorer@plan-sq"])
        FQ.main(["report", "--data", data, "--name", "webqsp", "--runs-dir", rd, "--boot", "200"])
    met2 = json.load(open(os.path.join(rd, "metrics_test.json")))["runs"]
    check(set(met2) >= {"oracle", "scorer@gold", "scorer@nb", "scorer@plan", "scorer@plan-sq"} and
          met2["scorer@plan"]["all"]["depth_acc"] == 1.0 and
          abs(met2["scorer@plan"]["all"]["macro_f1"] - met2["scorer@gold"]["all"]["macro_f1"]) < 1e-9 and
          met2["scorer@plan-sq"]["all"]["macro_f1"] >= 0.95 * met2["oracle"]["all"]["macro_f1"],
          "runs with plans join the earlier runs; a perfect planner = gold depth; sub-query scorer near the oracle")
    with contextlib.redirect_stdout(io.StringIO()):
        FQ.main(["run", "--data", data, "--name", "webqsp", "--split", "test", "--runs-dir", rd, "--scorer",
                 os.path.join(rd, "relscore", "model.npz"), "--scorer-sq", os.path.join(rd, "relscore_sq", "model.npz"),
                 "--depth-file", os.path.join(rd, "depth", "depth_test.json"), "--plans",
                 os.path.join(tmp, "plans_test.jsonl"), "--runs"] + list(FQ.MORE_RUNS))
        FQ.main(["report", "--data", data, "--name", "webqsp", "--runs-dir", rd, "--boot", "200"])
    def recs_of(run):
        return {r["id"]: r for r in FQ.read_records(os.path.join(rd, "records_%s_test.jsonl.gz" % run.replace("@", "_")))}
    rb, conj = recs_of("scorer@nb"), recs_of("scorer@nb+and")
    cids = [i for i in rb if i.startswith("Syn-conj")]
    f_base = sum(rb[i]["f1"] for i in cids) / len(cids)
    f_conj = sum(conj[i]["f1"] for i in cids) / len(cids)
    others = [i for i in rb if not i.startswith("Syn-conj")]
    check(cids and f_base <= 0.5 and f_conj == 1.0 and all(conj[i]["f1"] == rb[i]["f1"] for i in others) and
          all(len(conj[i]["constraints"]) == 1 for i in cids),
          "conjunction: the other topic entity's relation intersects the answers (F1 %.3f -> %.3f); single-entity "
          "questions unchanged" % (f_base, f_conj))
    mix = recs_of("scorer@plan-mix")
    met3 = json.load(open(os.path.join(rd, "metrics_test.json")))["runs"]
    check(set(FQ.MORE_RUNS) <= set(met3) and met3["scorer@plan-mix"]["all"]["rel1_acc"] >= 0.95 and
          len(mix) == len(rb) and "scorer@plan-mix+and vs scorer@plan-mix" in open(os.path.join(
              rd, "FB_PILOT_webqsp.md")).read(), "combined scorers and conjunction runs join the metrics and the report")
    from adaptive.planner import PlanChecker
    pc = PlanChecker(None)
    rows = [dict(dataset="webqsp", depth=1, target=json.dumps([{"sub_query": "Find the place of birth of X."}])),
            dict(dataset="cwq", depth=2, target=json.dumps([{"sub_query": "List the a of X."}, {"sub_query": "Find the b of those."}]))]
    sc_ = pc.score(rows, [json.dumps([{"sub_query": "Identify the place of birth of X."}]),
                          json.dumps([{"sub_query": "Find the a of X."}])])
    check(sc_["webqsp/d1"]["plan_ok"] == 1.0 and sc_["cwq/d2"]["depth_ok"] == 0.0 and sc_["all"]["json_ok"] == 1.0,
          "planner dev check on Freebase rows: depth by sub-query count, plans equal apart from the verb")
    os.makedirs(os.path.join(base, "planner", "best"))
    open(os.path.join(base, "planner", "best", "adapter_config.json"), "w").write("{}")
    st2 = S3.fbplan_steps(_types.SimpleNamespace(fb_datasets="webqsp", fb_base=base, max_steps=None, patience=0,
                                                 dev_n=400, seed=None, eval_every=None),
                          dict(backbone="Qwen/Qwen2.5-7B-Instruct"),
                          dict(data=data, runs=os.path.join(tmp, "runs"), out=tmp, plans=os.path.join(tmp, "plans")))
    names2 = [x.name for x in st2]
    check(names2 == ["fb planner targets webqsp", "fb planner data (Freebase + E4b replay)", "fb planner SFT (from E4b)",
                     "fb plans webqsp dev", "fb plans webqsp test", "fb relation scorer (sub-queries) webqsp",
                     "fb runs webqsp dev with plans", "fb runs webqsp test with plans",
                     "fb runs webqsp dev combined and conjunction", "fb runs webqsp test combined and conjunction",
                     "fb report webqsp (always rebuilt)"]
          and [x.gpu for x in st2] == [False, False, True, True, True, False, False, False, False, False, False] and
          "--init-adapter" in st2[2].cmd and "0" == st2[2].cmd[st2[2].cmd.index("--patience") + 1],
          "study3.py fbplan: targets, mix, planner SFT from E4b and plans on GPU, then CPU runs: %s" % names2)
    shutil.rmtree(tmp)


# ---------------------------------------------------------------- E8: GRPO (grpo.py)
def test_grpo():
    """The outcome reward and the prompts from the SFT data; the GRPO loop with a stand-in policy (no GPU); and,
    when torch is installed, the real policy on a tiny random model."""
    import types as _types
    from adaptive import grpo as GR
    tmp = tempfile.mkdtemp()
    subprocess.check_call([sys.executable, os.path.join(ROOT, "tests", "make_metaqa_mini.py"), "--out",
                           os.path.join(tmp, "MetaQA")], stdout=subprocess.DEVNULL)
    out, _ = D.metaqa_items(os.path.join(tmp, "MetaQA"))
    G = D.metaqa_graph(os.path.join(tmp, "MetaQA", "kb.txt"))
    G.save(os.path.join(tmp, "mg.npz"))
    data = os.path.join(tmp, "data")
    for split, rows in out.items():
        D.write_jsonl(rows, os.path.join(data, "metaqa", split + ".jsonl"))
    D.write_jsonl([dict(it, dataset="metaqa_ntm") for it in out["train"]], os.path.join(data, "metaqa_ntm", "train.jsonl"))
    rng = random.Random(0)
    sft = {s: [dict(id=it["id"], dataset="metaqa", depth=it["depth"], question=it["question"],
                    target=make_target(it, rng)) for it in out[s]] for s in ("train", "dev")}
    extra = [dict(sft["train"][0], dataset="metaqa_ntm"), dict(sft["train"][0], id="no-such-id")]
    D.write_jsonl(sft["train"] + extra, os.path.join(data, "sft", "sft_train.jsonl"))
    D.write_jsonl(sft["dev"], os.path.join(data, "sft", "sft_dev.jsonl"))
    common = ["--data", data, "--sft", os.path.join(data, "sft"), "--graph", os.path.join(tmp, "none.npz"),
              "--metaqa-graph", os.path.join(tmp, "mg.npz")]
    with contextlib.redirect_stdout(io.StringIO()):
        chk = GR.main(["check"] + common + ["--out", os.path.join(tmp, "check.json")])
    tr = chk["train"]
    check(tr["rows"] == len(sft["train"]) and tr["stats"].get("excluded: metaqa_ntm") == 1 and
          tr["stats"].get("skipped: no gold answers") == 1,
          "grpo prompts: SFT questions with gold answers, NTM rows excluded (%s)" % tr["stats"])
    check(all(v["mean"] == 1.0 for v in tr["gold_target_reward"].values()) and tr["non_plan_reward"] == 0.0 and
          os.path.exists(os.path.join(tmp, "check.json")),
          "outcome reward: every gold target earns F1 = 1 (%s), a completion without a plan 0" % {
              g: v["mean"] for g, v in tr["gold_target_reward"].items()})
    rw = GR.Rewarder(os.path.join(tmp, "none.npz"), os.path.join(tmp, "mg.npz"))
    it2 = next(it for it in out["test"] if it["depth"] == 2)
    t2 = make_target(it2, rng)
    one = json.dumps(json.loads(t2)[:1])                    # first hop only: a wrong, shallower plan
    f_full, _ = rw.score(it2, t2)
    f_one, info_one = rw.score(it2, one)
    check(f_full == 1.0 and f_one < 1.0 and info_one["depth"] == 1, "a plan that stops a hop early earns F1 %.3f" % f_one)

    # the loop with a stand-in policy: half of the sampled plans are gold, half empty, except one-hop questions
    # (all gold: no reward variance, skipped); greedy plans are empty at update 0 and gold afterwards
    qdepth = {r["question"]: r["depth"] for r in sft["train"] + sft["dev"]}
    qtarget = {r["question"]: r["target"] for r in sft["train"] + sft["dev"]}
    calls = []

    class FakePolicy(object):
        def __init__(self, a):
            self.a, self.checks = a, 0

        def prompt(self, q):
            return "Q: " + q

        def sample(self, prompts, g, temp, top_p, max_new):
            out_ = []
            for p in prompts:
                q = p[3:]
                out_.append([(qtarget[q], [1, 2, 3]) if (qdepth[q] == 1 or j % 2 == 0) else ("[]", [4])
                             for j in range(g)])
            return out_

        def update(self, prompt, comps, adv):
            calls.append((prompt, len(comps), list(adv)))
            return 0.1, 1.0

        def greedy(self, prompts):
            self.checks += 1
            return ["[]" if self.checks == 1 else qtarget[p[3:]] for p in prompts]

        def save(self, path):
            os.makedirs(path, exist_ok=True)
            with open(os.path.join(path, "adapter_config.json"), "w") as f:
                f.write("{}")
    keep = GR.Policy
    GR.Policy = FakePolicy
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            sm = GR.main(["train"] + common + ["--out", os.path.join(tmp, "grpo"), "--tiny-test", "x", "--group", "4",
                                               "--q-batch", "3", "--ckpt-every", "5", "--patience", "2"])
            calls_plain = list(calls)
            del calls[:]
            sm_std = GR.main(["train"] + common + ["--out", os.path.join(tmp, "grpo_std"), "--tiny-test", "x",
                                                   "--group", "4", "--std-norm", "--max-updates", "3"])
    finally:
        GR.Policy = keep
    rows = D.read_jsonl(os.path.join(tmp, "grpo", "groups.jsonl"))
    hist = json.load(open(os.path.join(tmp, "grpo", "history.json")))
    check(sm["stop"].startswith("no dev gain") and sm["updates"] == 15 and sm["best_update"] == 5 and
          [round(h["macro_f1"], 3) for h in hist] == [0.0, 1.0, 1.0, 1.0],
          "grpo loop: dev checks at updates 0/5/10/15, best at the first gain, stop after 2 checks without gain")
    check(len(calls_plain) == 15 and all(abs(sum(c[2])) < 1e-9 and sorted(set(c[2])) == [-0.5, 0.5] for c in calls_plain),
          "advantages = reward - group mean, no std normalisation (as BRACED): +-0.5 for rewards 1/0/1/0")
    check(len(rows) == sm["rollouts"] and all(r["skipped"] == (r["depth"] == 1) for r in rows) and
          sum(not r["skipped"] for r in rows) == 15 and sm["skip_by_dataset"]["metaqa"]["skipped"] ==
          sum(r["skipped"] for r in rows),
          "groups without reward variance (one-hop, all gold) are skipped and logged (%d of %d)" % (
              sm["skipped"], sm["rollouts"]))
    best = json.load(open(os.path.join(tmp, "grpo", "best", "dev_metrics.json")))
    check(best["macro_f1"] == 1.0 and best["updates"] == 5 and os.path.exists(os.path.join(tmp, "grpo", "last",
                                                                                            "adapter_config.json"))
          and os.path.exists(os.path.join(tmp, "grpo", "ckpt_15", "adapter_config.json")),
          "best/ holds the best dev check; ckpt_<update>/ and last/ are saved")
    check(sm_std["updates"] == 3 and all(np.allclose(sorted(set(c[2])), [-1.0, 1.0], atol=1e-4) for c in calls),
          "--std-norm divides by the group's std (classic GRPO): +-1")

    # study3.py grpo steps and the report section
    sys.path.insert(0, os.path.join(ROOT, "lab"))
    from adaptive import study3 as S3
    base = os.path.join(tmp, "e4b")
    for f in ("planner/best/adapter_config.json", "data/sft/sft_train.jsonl", "data/metaqa/test.jsonl",
              "kmodel_cue/kmodel.json", "relscore/model.npz", "kmodel_learned/kmodel.json"):
        p = os.path.join(base, f)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "w").close()
    P = S3.paths(_types.SimpleNamespace(out=base, metaqa_root=None), dict(config_path=os.path.join(base, "c.json")))
    ns = _types.SimpleNamespace(joint=True, ops=False, grpo_updates=None, grpo_rollouts=3000, seed=None)
    st = S3.grpo_steps(ns, dict(config_path="c.json", backbone="b"), P)
    names = [s.name for s in st]
    trc = st[1].cmd
    check(names[0].startswith("grpo reward check") and st[1].gpu and
          trc[trc.index("--init-adapter") + 1] == os.path.join(base, "planner", "best") and
          trc[trc.index("--max-rollouts") + 1] == "3000" and "--max-updates" not in trc and
          "plans grpo test metaqa+metaqa_ntm" in names and "run grpo learned test metaqa+metaqa_ntm" in names and
          "compare metaqa_grpo_vs_classifier" in names and "compare grpo_learned_vs_s3_learned_all" in names and
          names[-1].startswith("report"),
          "study3.py grpo: reward check, training from E4b, test plans, runs, comparisons (%d steps)" % len(st))
    os.makedirs(os.path.join(base, "planner_grpo"), exist_ok=True)
    shutil.copy(os.path.join(tmp, "grpo", "run_summary.json"), os.path.join(base, "planner_grpo", "run_summary.json"))
    with contextlib.redirect_stdout(io.StringIO()):
        S3.report(None, {}, P)
    rep = open(P["report"]).read()
    check("## GRPO training (E8, outcome-only reward)" in rep and "| best (update 5) | 1.0000" in rep,
          "the report adds the GRPO training summary")
    os.remove(os.path.join(base, "planner", "best", "adapter_config.json"))
    try:
        S3.grpo_steps(ns, dict(config_path="c.json", backbone="b"), P)
        check(False, "study3.py grpo refuses a folder without the SFT planner")
    except SystemExit:
        check(True, "study3.py grpo refuses a folder without the SFT planner")

    # the real policy on a tiny random model (only where torch is installed)
    try:
        import torch
    except ImportError:
        print("skip  GRPO policy on a tiny model (torch not installed)")
        shutil.rmtree(tmp)
        return
    corpus = os.path.join(data, "sft", "sft_train.jsonl")
    a = _types.SimpleNamespace(tiny_test=corpus, backbone="x", no_4bit=True, init_adapter=None, lora_r=4,
                               lora_alpha=8, lora_dropout=0.1, lr=1e-2, weight_decay=0.0, clip=1.0, system="study3",
                               gen_batch=8, max_new=12)
    with contextlib.redirect_stdout(io.StringIO()):
        pol = GR.Policy(a)
    prompts = [pol.prompt(r["question"]) for r in sft["dev"][:2]]
    torch.manual_seed(0)
    groups = pol.sample(prompts, 3, 1.3, 0.95, 12)
    eos = pol.tok.eos_token_id
    check(pol.n_dropout_off > 0 and len(groups) == 2 and all(len(g) == 3 for g in groups) and
          all(len(ids) <= 12 and eos not in ids[:-1] for g in groups for _, ids in g),
          "policy: LoRA dropout off, 3 sampled completions per prompt, each cut at the end-of-turn token")
    comps = [ids for _, ids in groups[0]] + [[]]
    p_ids = pol.tok(prompts[0], add_special_tokens=False)["input_ids"]
    with torch.no_grad():
        lp = pol.seq_logprobs(prompts[0], comps).tolist()
        man = []
        for c in comps:
            if not c:
                man.append(0.0)
                continue
            lg = pol.model(input_ids=torch.tensor([p_ids + c])).logits[0, len(p_ids) - 1:-1]
            man.append(float(torch.log_softmax(lg.float(), -1).gather(-1, torch.tensor(c).unsqueeze(-1)).sum()))
    check(np.allclose(lp, man, atol=1e-4), "log p of each completion: batched with padding = one at a time")
    before = {n: p.detach().clone() for n, p in pol.model.named_parameters() if p.requires_grad}
    loss, gn = pol.update(prompts[0], comps[:3], [1.0, -0.5, -0.5])
    changed = sum(int(not torch.equal(before[n], p.detach())) for n, p in pol.model.named_parameters()
                  if p.requires_grad)
    check(np.isfinite(loss) and gn > 0 and changed > 0, "one GRPO update changes the LoRA weights (%d tensors)" % changed)
    with contextlib.redirect_stdout(io.StringIO()):
        sm2 = GR.main(["train"] + common + ["--out", os.path.join(tmp, "grpo_tiny"), "--tiny-test", corpus,
                                            "--no-4bit", "--debug-random-reward", "--group", "3", "--q-batch", "2",
                                            "--max-rollouts", "6", "--ckpt-every", "2", "--max-new", "12",
                                            "--dev-n", "4", "--lr", "1e-3"])
    check(sm2["updates"] == 6 and sm2["stop"].startswith("max rollouts") and sm2["checks"] == 4 and
          os.path.exists(os.path.join(tmp, "grpo_tiny", "best", "adapter_config.json")) and
          os.path.exists(os.path.join(tmp, "grpo_tiny", "last", "adapter_model.safetensors")),
          "grpo.py train on a tiny model end to end: %d updates, %d checks, adapters saved" % (sm2["updates"],
                                                                                               sm2["checks"]))
    shutil.rmtree(tmp)


def main():
    for t in (test_executor, test_plan, test_kselect, test_metaqa_and_targets, test_error_analysis, test_latency,
              test_program, test_opsgen, test_relscore, test_fbdata, test_fbqa, test_grpo):
        print("\n== %s" % t.__name__)
        t()
    print("\n%s" % ("ALL ADAPTIVE TESTS PASSED" if not FAILS else "%d FAILED: %s" % (len(FAILS), FAILS)))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
