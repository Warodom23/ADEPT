#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Paraphrased test questions for the robustness check of Study 3 (GPU).

BioHopR and the generated 3-hop set are template questions, so a template lookup nearly solves
them. To test whether a planner understands the question rather than its template, every test
question is rewritten by the backbone LLM (no adapter), keeping the entity name verbatim.

A paraphrase is kept only when it contains the source entity exactly, still names the answer
type, differs from the original after lower-casing and punctuation removal, and has 5-60 words.
The rest of the item (gold answers, gold path) is unchanged; the dataset name gets "_para".
Read a sample before using the set (spot_check_<split>.md lists 60 pairs). With --split train the
paraphrases can be added to the planner's SFT data (targets.py --mix ...,biohopr_para:2:all).

  python3 adaptive/paraphrase.py --data s3data --datasets biohopr,biohopr3 --split test \
      --backbone model/Qwen2.5-7B-Instruct --out s3data
"""
import argparse
import collections
import json
import os
import random
import re
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from adaptive.datasets import load_items, write_jsonl     # noqa: E402
from adaptive.planner import load_model, generate, log    # noqa: E402

SYS = ("You rewrite questions. Keep the meaning exactly, keep every entity name exactly as written, "
       "and use different wording and sentence structure. Answer with the rewritten question only.")
TYPE_RX = {"drug": r"drug|medication|medicine|compound", "disease": r"disease|disorder|condition|illness",
           "gene/protein": r"gene|protein", "effect/phenotype": r"effect|phenotype|symptom|sign|feature",
           "movie": r"movie|film", "person": r"who|director|writer|actor|actress|person|people",
           "genre": r"genre", "year": r"year|when", "language": r"language", "tag": r"tag|topic|about"}


def norm(q):
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", q.lower()).split())


# questions with operations: words that must survive the rewrite, by question type or operation
OP_RX = {"conjunction": r"\band\b|\bboth\b|\balso\b|\bas well as\b|\bwhile\b",
         "bridge": r"\band\b|\bboth\b|\balso\b|\bas well as\b|\bwhile\b",
         "difference": r"\bnot\b|n't\b|\bexcept\b|\bexclud\w*|\bwithout\b|\bother than\b|\bnever\b",
         "union": r"\bor\b|\beither\b|\bany of\b",
         "count": r"\bhow many\b|\bnumber of\b|\bcount\b",
         "verify": r"^(?:is|are|was|were|does|do|did|can|could|has|have)\b|\?\s*$"}
DIRECTION_RX = {"most": r"\bmost\b|\bhighest\b|\blargest\b|\bgreatest\b|\bmaximum\b|\btop\b",
                "fewest": r"\bfewest\b|\bleast\b|\blowest\b|\bsmallest\b|\bminimum\b",
                "latest": r"\blatest\b|\bmost recent\w*\b|\bnewest\b|\blast\b",
                "earliest": r"\bearliest\b|\boldest\b|\bfirst\b|\bleast recent\w*\b",
                "more": r"\bmore than\b|\bover\b|\babove\b|\bexceed\w*\b|\bgreater than\b",
                "fewer": r"\bfewer than\b|\bless than\b|\bunder\b|\bbelow\b",
                "after": r"\bafter\b|\blater than\b",
                "before": r"\bbefore\b|\bearlier than\b|\bprior to\b"}
REVERSED = {"more": "fewer", "fewer": "more", "most": "fewest", "fewest": "most", "latest": "earliest",
            "earliest": "latest", "after": "before", "before": "after"}


def program_entities(item):
    out = []
    for g in item.get("program") or []:
        for k in ("seed", "entity"):
            if g.get(k) and g[k] not in out:
                out.append(g[k])
    return out


def answer_type(item):
    if item.get("sig"):
        return item["sig"][-1][1]
    prog = item.get("program") or []
    types = []
    for g in prog:
        types.append(g.get("type") if g["op"] == "hop" else (types[g["args"][0]] if g["op"] in ("and", "or", "minus")
                     else (types[g["src"]] if g.get("src") is not None else None)))
    return next((t for t in reversed(types) if t), None) if prog and prog[-1]["op"] != "verify" else None


def valid_ops(item, p):
    """Extra checks for a rewritten question with operations: every entity, its operation, its direction
    and its number survive."""
    mq = item["dataset"].startswith("metaqa")
    for nm in program_entities(item):
        if ("[%s]" % nm if mq else nm) not in p:
            return "entity changed"
    qt = item.get("qtype")
    if qt in OP_RX and not re.search(OP_RX[qt], p, re.I):
        return "operation missing"
    last = (item.get("program") or [{}])[-1]
    op = last.get("op")
    if op in DIRECTION_RX:
        if not re.search(DIRECTION_RX[op], p, re.I) or re.search(DIRECTION_RX[REVERSED[op]], p, re.I):
            return "direction changed"
        if re.search(r"\bat (?:least|most)\b|\bsince\b", p, re.I):
            return "bound changed"
    for k in ("n", "year"):
        if last.get(k) is not None and not re.search(r"\b%d\b" % last[k], p):
            return "number changed"
    return None


def valid(item, para):
    p = (para or "").strip().strip('"').strip()
    p = p.splitlines()[0].strip() if p else ""
    if not p:
        return None, "empty"
    if item["source"] and item["source"] not in p:
        return None, "entity changed"
    if item.get("program"):
        why = valid_ops(item, p)
        if why:
            return None, why
    ans_type = answer_type(item)
    if ans_type in TYPE_RX and not re.search(TYPE_RX[ans_type], p, re.I):
        return None, "answer type missing"
    if norm(p) == norm(item["question"]):
        return None, "unchanged"
    n = len(p.split())
    if n < 5 or n > 60:
        return None, "length"
    return p, "ok"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", default="s3data")
    ap.add_argument("--datasets", default="biohopr,biohopr3")
    ap.add_argument("--split", default="test")
    ap.add_argument("--backbone", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--no-4bit", action="store_true")
    ap.add_argument("--tries", type=int, default=3, help="sampled rewrites per question until one is valid")
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--gen-batch", type=int, default=32)
    ap.add_argument("--out", default="s3data")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-per-group", type=int, help="evenly spaced items per depth (e.g. for the train split)")
    ap.add_argument("--tiny-test", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    import torch
    torch.manual_seed(a.seed)
    a.init_adapter = None
    model, tok = load_model(a, train=False, adapter=None)
    rng = random.Random(a.seed)
    for ds in [d for d in a.datasets.split(",") if d]:
        items = load_items(a.data, [ds], a.split)
        if a.limit_per_group:
            by = collections.defaultdict(list)
            for it in items:
                by[it.get("qtype") or it["depth"]].append(it)
            items = []
            for d in sorted(by, key=str):
                grp = sorted(by[d], key=lambda it: it["id"])
                step = max(1, len(grp) // a.limit_per_group)
                items += grp[::step][:a.limit_per_group]
        done, why = {}, collections.Counter()
        todo = list(items)
        for t in range(a.tries):
            if not todo:
                break
            prompts = [tok.apply_chat_template([{"role": "system", "content": SYS},
                                                {"role": "user", "content": it["question"]}],
                                               tokenize=False, add_generation_prompt=True) for it in todo]
            texts = sample(model, tok, prompts, a)
            nxt = []
            for it, txt in zip(todo, texts):
                p, w = valid(it, txt)
                if p:
                    done[it["id"]] = p
                else:
                    why[w] += 1
                    nxt.append(it)
            todo = nxt
            log("%s: try %d, %d paraphrased, %d left" % (ds, t + 1, len(done), len(todo)))
        out = []
        for it in items:
            if it["id"] in done:
                q = dict(it)
                q.update(id=it["id"] + "-p", dataset=it["dataset"] + "_para", question=done[it["id"]],
                         original=it["question"])
                out.append(q)
        name = ds + "_para"
        write_jsonl(out, os.path.join(a.out, name, a.split + ".jsonl"))
        pairs = rng.sample(out, min(60, len(out)))
        with open(os.path.join(a.out, name, "spot_check_%s.md" % a.split), "w") as f:
            f.write("# %s: 60 random pairs to read\n\n" % name)
            for q in pairs:
                f.write("- **original:** %s\n  **paraphrase:** %s\n" % (q["original"], q["question"]))
        info = dict(kept=len(out), of=len(items), rejected=dict(why))
        with open(os.path.join(a.out, name, "build_info_%s.json" % a.split), "w") as f:
            json.dump(info, f, indent=1)
        log("written: %s (%d of %d)" % (os.path.join(a.out, name), len(out), len(items)))


def sample(model, tok, prompts, a):
    import torch
    out = [None] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    tok.padding_side = "left"
    dev = next(model.parameters()).device
    with torch.no_grad():
        for s in range(0, len(order), a.gen_batch):
            idx = order[s:s + a.gen_batch]
            enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
            g = model.generate(**enc, do_sample=True, temperature=a.temperature, top_p=0.95, max_new_tokens=96,
                               pad_token_id=tok.pad_token_id)
            plen = enc["input_ids"].shape[1]
            for j, i in enumerate(idx):
                out[i] = tok.decode(g[j][plen:], skip_special_tokens=True)
    return out


if __name__ == "__main__":
    main()
