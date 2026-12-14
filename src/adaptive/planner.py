#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Variable-depth planner for Study 3: LoRA SFT on plan targets, and batched plan generation (GPU).

Same backbone and adapter shape as BRACED (Qwen2.5-7B-Instruct in 4-bit nf4, LoRA r16/alpha32 on
q/k/v/o), same output format (a JSON list of {"sub_query": ...}), but the system prompt allows
1 to 3 sub-queries and the targets name a relation cue for every hop.

  train     python3 adaptive/planner.py train --sft s3data/sft --backbone model/Qwen2.5-7B-Instruct \
                --graph cache/typed_graph.npz [--metaqa-graph cache/metaqa_graph.npz] --out runs/planner
            Keeps the adapter with the best plan accuracy on the SFT dev file (greedy decoding,
            plans parsed with adaptive/plan.py and compared with the parsed targets).
  generate  python3 adaptive/planner.py generate --adapter runs/planner/best --data s3data \
                --datasets biohopr,biohopr3 --split test --out runs/plans/s3_test.jsonl
            --adapter none = the backbone without training; --system braced with the BRACED adapter
            = BRACED's own planner; --fewshot N adds N worked examples (prompted baseline).
"""
import argparse
import collections
import json
import math
import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from adaptive.targets import SYS as STUDY3_SYS, SYS_OPS         # noqa: E402
from adaptive.plan import parse_subqueries                       # noqa: E402
from adaptive.datasets import read_jsonl, write_jsonl, load_items   # noqa: E402

BRACED_SYS = ("You are a biomedical reasoning planner. Decompose the question into 1-2 natural-language "
              "sub-queries that retrieve evidence from a knowledge graph. Output ONLY JSON: "
              "[{\"sub_query\": \"...\"}].")
SYSTEMS = {"study3": STUDY3_SYS, "braced": BRACED_SYS, "study3ops": SYS_OPS}
FREEBASE_SETS = ("webqsp", "cwq")


def plain_sq(x):
    """A sub-query without its leading verb, lower-cased (Freebase plan comparison)."""
    x = " ".join(str(x).lower().strip().rstrip(".").split())
    for v in ("list the ", "retrieve the ", "find the ", "identify the "):
        if x.startswith(v):
            return x[len(v):]
    return x


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def messages(question, system, fewshot=()):
    msgs = [{"role": "system", "content": system}]
    for q, t in fewshot:
        msgs.append({"role": "user", "content": "Question: %s\nJSON:" % q})
        msgs.append({"role": "assistant", "content": t})
    msgs.append({"role": "user", "content": "Question: %s\nJSON:" % question})
    return msgs


# ---------------------------------------------------------------- model
def load_model(a, train=False, adapter=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if getattr(a, "tiny_test", False):
        from tests.tiny_lm import tiny_model_and_tokenizer
        model, tok = tiny_model_and_tokenizer(a.tiny_test)
    else:
        tok = AutoTokenizer.from_pretrained(a.backbone)
        kw = dict(device_map={"": 0} if torch.cuda.is_available() else None)
        if not a.no_4bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_compute_dtype=torch.bfloat16,
                                                           bnb_4bit_use_double_quant=True)
        model = AutoModelForCausalLM.from_pretrained(a.backbone, torch_dtype=torch.bfloat16, **kw)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    if train:
        if not a.no_4bit and not getattr(a, "tiny_test", False):
            model = prepare_model_for_kbit_training(model)
        model.enable_input_require_grads()
        if a.init_adapter:
            model = PeftModel.from_pretrained(model, a.init_adapter, is_trainable=True)
        else:
            model = get_peft_model(model, LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=a.lora_dropout,
                                                     bias="none", task_type="CAUSAL_LM",
                                                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
        model.print_trainable_parameters()
    elif adapter and adapter != "none":
        if not os.path.isdir(adapter):
            raise SystemExit("!!! adapter folder not found: %s" % adapter)
        model = PeftModel.from_pretrained(model, adapter)
        model.eval()
    else:
        model.eval()
    return model, tok


def device_of(model):
    try:
        return next(model.parameters()).device
    except StopIteration:
        return "cpu"


def generate(model, tok, prompts, batch=32, max_new=160):
    """Greedy completions, batched by prompt length (left padding)."""
    import torch
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out = [None] * len(prompts)
    tok.padding_side = "left"
    model.eval()
    use_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = True
    dev = device_of(model)
    with torch.no_grad():
        for s in range(0, len(order), batch):
            idx = order[s:s + batch]
            enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
            gen = model.generate(**enc, do_sample=False, max_new_tokens=max_new, pad_token_id=tok.pad_token_id)
            plen = enc["input_ids"].shape[1]
            for j, i in enumerate(idx):
                out[i] = tok.decode(gen[j][plen:], skip_special_tokens=True)
    model.config.use_cache = use_cache
    return out


# ---------------------------------------------------------------- plan accuracy (dev)
class PlanChecker(object):
    """Parses generated and target plans with adaptive/plan.py and compares them."""

    def __init__(self, graph, metaqa_graph=None):
        from adaptive.graph import TypedGraph
        from adaptive.plan import LEXICONS, Lexicon, SeedMatcher
        self.envs = {}
        for kind, path in (("primekg", graph), ("metaqa", metaqa_graph)):
            if path and os.path.exists(path):
                G = TypedGraph.load(path)
                lex = Lexicon(LEXICONS[kind])
                self.envs[kind] = (G, lex, SeedMatcher(G, lex))

    def signature(self, kind, sub_queries, ops=False):
        """Comparable form of a plan: seeds and hops of a chain, or every step of a program (operation sets)."""
        from adaptive.plan import build_plan
        if kind not in self.envs:
            return None
        G, lex, mt = self.envs[kind]
        if ops:
            from adaptive.program import parse_program
            p = parse_program(sub_queries, G, lex, mt, relations="cue")
            if p["chain"]:
                pl = p["plan"]
                return ("chain", tuple(pl["seeds"]), tuple((h.target_type, tuple(h.relations or ())) for h in pl["hops"]))
            sig, hops = [], 0
            for st in p["steps"]:
                h = st.get("hop")
                hops += st["op"] == "hop"
                sig.append((st["op"], st.get("src"), tuple(st.get("seeds") or ()), h.target_type if h else None,
                            tuple(sorted(h.relations or ())) if h else None, tuple(st.get("args") or ()),
                            st.get("count_type"), tuple(sorted(st.get("count_rels") or ())), st.get("n"), st.get("year"),
                            st.get("entity")))
            return ("program", hops, tuple(sig))
        pl = build_plan(sub_queries, G, lex, mt, relations="cue")
        return (tuple(pl["seeds"]), tuple((h.target_type, tuple(h.relations or ())) for h in pl["hops"]))

    def score(self, rows, texts):
        """rows: sft records (dataset, depth, target); texts: generated completions. Freebase rows (E7) have no
        graph here: depth_ok = the same number of sub-queries, plan_ok = the same sub-queries apart from the verb."""
        by = collections.defaultdict(lambda: [0, 0, 0, 0])
        for r, t in zip(rows, texts):
            if r["dataset"] in FREEBASE_SETS:
                sq = parse_subqueries(t or "", 3)
                gold = [d["sub_query"] for d in json.loads(r["target"])]
                k = by["%s/d%d" % (r["dataset"], r["depth"])]
                k[0] += 1
                k[1] += int(bool(sq))
                k[2] += int(bool(sq) and len(sq) == len(gold))
                k[3] += int([plain_sq(x) for x in sq] == [plain_sq(x) for x in gold])
                continue
            kind = "metaqa" if r["dataset"].startswith("metaqa") else "primekg"
            ops = bool(r.get("qtype"))
            gold = self.signature(kind, [d["sub_query"] for d in json.loads(r["target"])], ops)
            sq = parse_subqueries(t or "", 6 if ops else 3)
            got = self.signature(kind, sq, ops)
            if ops:            # depth_ok = the same number of retrieval steps; plan_ok = the same program
                k = by["%s/%s" % (r["dataset"], r["qtype"])]
                k[0] += 1
                k[1] += int(bool(sq))
                k[2] += int(got is not None and gold is not None and got[0] == gold[0] and len(got) > 1 and
                            (got[1] == gold[1] if got[0] == "program" else len(got[2]) == len(gold[2])))
                k[3] += int(got is not None and got == gold)
                continue
            k = by["%s/d%d" % (r["dataset"], r["depth"])]
            k[0] += 1
            k[1] += int(bool(sq))
            k[2] += int(got is not None and gold is not None and len(got[1]) == len(gold[1]))
            k[3] += int(got is not None and got == gold)
        tot = [sum(v[i] for v in by.values()) for i in range(4)]
        res = {g: dict(n=v[0], json_ok=v[1] / v[0], depth_ok=v[2] / v[0], plan_ok=v[3] / v[0]) for g, v in by.items()}
        res["all"] = dict(n=tot[0], json_ok=tot[1] / max(tot[0], 1), depth_ok=tot[2] / max(tot[0], 1),
                          plan_ok=tot[3] / max(tot[0], 1))
        return res


# ---------------------------------------------------------------- train
def cosine_schedule(opt, warmup, total):
    """Linear warm-up then cosine decay to 0 (as transformers' get_cosine_schedule_with_warmup)."""
    import torch

    def f(step):
        if step < warmup:
            return float(step + 1) / max(1, warmup)
        prog = float(step - warmup) / max(1, total - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def cmd_train(a):
    import torch
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    train = read_jsonl(os.path.join(a.sft, "sft_train.jsonl"))
    dev = read_jsonl(os.path.join(a.sft, "sft_dev.jsonl"))
    if a.max_train:
        train = train[:a.max_train]
    dev = balanced(dev, a.dev_n)
    os.makedirs(a.out, exist_ok=True)
    log("train %d examples, dev check %d" % (len(train), len(dev)))
    checker = PlanChecker(a.graph, a.metaqa_graph)
    model, tok = load_model(a, train=True)
    system = SYSTEMS[a.system]
    pairs = [(tok.apply_chat_template(messages(r["question"], system), tokenize=False, add_generation_prompt=True),
              r["target"]) for r in train]
    dev_prompts = [tok.apply_chat_template(messages(r["question"], system), tokenize=False, add_generation_prompt=True)
                   for r in dev]

    def collate(batch):
        ids_l, lab_l = [], []
        for p, t in batch:
            pid = tok(p, add_special_tokens=False)["input_ids"]
            tid = tok(t + tok.eos_token, add_special_tokens=False)["input_ids"]
            ids_l.append(pid + tid)
            lab_l.append([-100] * len(pid) + tid)
        L = min(max(len(x) for x in ids_l), a.max_len)
        ids, labs, att = [], [], []
        for x, y in zip(ids_l, lab_l):
            x, y = x[:L], y[:L]
            pad = L - len(x)
            ids.append(x + [tok.pad_token_id] * pad)
            labs.append(y + [-100] * pad)
            att.append([1] * len(x) + [0] * pad)
        return dict(input_ids=torch.tensor(ids), attention_mask=torch.tensor(att), labels=torch.tensor(labs))

    steps_per_epoch = math.ceil(len(pairs) / (a.batch * a.grad_accum))
    total = a.max_steps or int(steps_per_epoch * a.epochs)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    sched = cosine_schedule(opt, max(1, int(a.warmup * total)), total)
    if not getattr(a, "tiny_test", False):
        model.gradient_checkpointing_enable()
    model.config.use_cache = False
    dev_ = device_of(model)
    hist, best, bad, step, micro = [], -1.0, 0, 0, 0
    t0 = time.time()
    log("optimizer steps: %d (%d per epoch, batch %d x accumulation %d)" % (total, steps_per_epoch, a.batch,
                                                                           a.grad_accum))
    done = False
    while not done:
        order = list(range(len(pairs)))
        random.shuffle(order)
        for s in range(0, len(order), a.batch):
            model.train()
            tok.padding_side = "right"
            enc = collate([pairs[i] for i in order[s:s + a.batch]])
            enc = {k: v.to(dev_) for k, v in enc.items()}
            loss = model(**enc).loss / a.grad_accum
            loss.backward()
            micro += 1
            if micro % a.grad_accum:
                continue
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            step += 1
            if step % a.log_every == 0:
                log("step %d/%d loss %.4f lr %.2e (%.0fs)" % (step, total, loss.item() * a.grad_accum,
                                                             sched.get_last_lr()[0], time.time() - t0))
            if step % a.eval_every == 0 or step == total:
                texts = generate(model, tok, dev_prompts, batch=a.gen_batch, max_new=a.max_new)
                sc = checker.score(dev, texts)
                acc = sc["all"]["plan_ok"]
                hist.append(dict(step=step, loss=loss.item() * a.grad_accum, dev=sc, seconds=time.time() - t0))
                log("dev at step %d: plan %.3f depth %.3f json %.3f  %s" % (
                    step, acc, sc["all"]["depth_ok"], sc["all"]["json_ok"],
                    " ".join("%s %.2f" % (g, v["plan_ok"]) for g, v in sorted(sc.items()) if g != "all")))
                if acc > best + 1e-9:
                    best, bad = acc, 0
                    model.save_pretrained(os.path.join(a.out, "best"))
                    with open(os.path.join(a.out, "best", "dev_samples.jsonl"), "w") as f:
                        for r, t in list(zip(dev, texts))[:200]:
                            f.write(json.dumps(dict(id=r["id"], question=r["question"], target=r["target"],
                                                    generated=t), ensure_ascii=False) + "\n")
                else:
                    bad += 1
                with open(os.path.join(a.out, "train_log.json"), "w") as f:
                    json.dump(dict(history=hist, best_plan_ok=best, args=vars(a)), f, indent=1)
                model.config.use_cache = False
                if a.patience and bad >= a.patience:
                    log("no improvement in %d checks: stop" % bad)
                    done = True
            if step >= total or done:
                done = True
                break
    model.save_pretrained(os.path.join(a.out, "last"))
    with open(os.path.join(a.out, "train_log.json"), "w") as f:
        json.dump(dict(history=hist, best_plan_ok=best, args=vars(a), seconds=time.time() - t0), f, indent=1)
    log("done: best dev plan accuracy %.3f -> %s" % (best, os.path.join(a.out, "best")))


def balanced(rows, n):
    """Up to n rows spread evenly over (dataset, depth) groups, deterministic."""
    if not n or n >= len(rows):
        return rows
    g = collections.defaultdict(list)
    for r in rows:
        g[(r["dataset"], r.get("qtype") or r["depth"])].append(r)
    per = max(1, n // len(g))
    out = []
    for k in sorted(g, key=lambda k: (k[0], str(k[1]))):
        out += sorted(g[k], key=lambda r: r["id"])[:per]
    return out


# ---------------------------------------------------------------- generate
def kind_of(dataset):
    return "metaqa" if dataset.startswith("metaqa") else "primekg"


def shot_kind(dataset):
    """Worked examples are chosen per graph, and separately for the generated operation sets."""
    return kind_of(dataset) + (":ops" if "_ops" in dataset else "")


def ops_examples(a, kind):
    """One worked example per question type from the train split of the graph's operation set: the
    first question by id whose program target parses back exactly (needs the graph of that kind)."""
    from adaptive.targets import make_program_target, check_program_target
    from adaptive.graph import TypedGraph
    from adaptive.plan import Lexicon, LEXICONS, SeedMatcher
    path = a.metaqa_graph if kind == "metaqa" else a.graph
    if not path:
        raise SystemExit("!!! --fewshot on the %s operation set needs --%s" % (kind, "metaqa-graph" if kind == "metaqa"
                                                                             else "graph"))
    G = TypedGraph.load(path)
    lex = Lexicon(LEXICONS[kind])
    matcher = SeedMatcher(G, lex)
    pos = {}
    for i, nm in enumerate(G.names):
        pos.setdefault(nm.lower().strip(), i)
    ds = "metaqa_ops" if kind == "metaqa" else "bio_ops"
    rows = sorted(load_items(a.data, [ds], "train"), key=lambda it: it["id"])
    rng = random.Random(0)
    out, seen = [], set()
    for it in rows:
        if it["qtype"] in seen or len(out) >= 8:
            continue
        t = make_program_target(it, rng)
        if t and check_program_target(t, it, G, lex, matcher, pos)[0]:
            out.append((it["question"], t))
            seen.add(it["qtype"])
    return out


def fewshot_examples(a, kind="primekg"):
    """a.fewshot worked examples for questions on one graph.

    primekg: from the SFT train file, one per depth first (1, 2, 3), then round-robin over (dataset,
    depth) groups (the examples of the first run). metaqa: built from MetaQA's own training
    questions, so that the prompted baseline sees in-domain examples even when the planner's SFT
    data have no MetaQA (metaqa_examples)."""
    if not a.fewshot:
        return []
    if kind.endswith(":ops"):
        return ops_examples(a, kind.split(":")[0])
    if kind == "metaqa":
        return metaqa_examples(a)
    rows = [r for r in read_jsonl(os.path.join(a.sft, "sft_train.jsonl")) if kind_of(r["dataset"]) == kind]
    by = collections.defaultdict(list)
    for r in rows:
        by[(r["dataset"], r["depth"])].append(r)
    for k in by:
        by[k].sort(key=lambda r: r["id"])
    keys = sorted(by, key=lambda k: (k[1], k[0]))
    order = []
    for d in (1, 2, 3):
        order += [k for k in keys if k[1] == d][:1]
    order += [k for k in keys if k not in order]
    out, k = [], 0
    while len(out) < a.fewshot and any(by[x] for x in order):
        grp = by[order[k % len(order)]]
        if grp:
            r = grp.pop(0)
            out.append((r["question"], r["target"]))
        k += 1
    return out


def metaqa_examples(a):
    """One worked example per depth (1, 2, 3, then again) from MetaQA's training questions: the first
    question by id whose target parses back into its gold path (needs --metaqa-graph)."""
    from adaptive.targets import make_target, check_target
    from adaptive.graph import TypedGraph
    from adaptive.plan import Lexicon, LEXICONS, SeedMatcher
    if not getattr(a, "metaqa_graph", None):
        raise SystemExit("!!! --fewshot on MetaQA questions needs --metaqa-graph (to check the worked examples)")
    G = TypedGraph.load(a.metaqa_graph)
    lex = Lexicon(LEXICONS["metaqa"])
    matcher = SeedMatcher(G, lex)
    rows = sorted(load_items(a.data, ["metaqa"], "train"), key=lambda it: it["id"])
    by = collections.defaultdict(list)
    for it in rows:
        by[it["depth"]].append(it)
    rng = random.Random(0)
    out, used = [], set()
    while len(out) < a.fewshot:
        added = False
        for d in sorted(by):
            if len(out) >= a.fewshot:
                break
            for it in by[d]:
                if it["id"] in used:
                    continue
                used.add(it["id"])
                t = make_target(it, rng)
                if t and check_target(t, it, G, lex, matcher, G.idx.get(it["source"]))[0]:
                    out.append((it["question"], t))
                    added = True
                    break
        if not added:
            break
    return out


def cmd_generate(a):
    if a.items:
        items = []
        for p in a.items.split(","):
            items += read_jsonl(p)
    else:
        items = load_items(a.data, [d for d in a.datasets.split(",") if d], a.split)
    if a.limit_per_group:
        g = collections.defaultdict(list)
        for it in items:
            g[(it["dataset"], it.get("qtype") or it["depth"])].append(it)
        items = []
        for k in sorted(g, key=lambda k: (k[0], str(k[1]))):
            grp = sorted(g[k], key=lambda it: it["id"])
            step = max(1, len(grp) // a.limit_per_group)
            items += grp[::step][:a.limit_per_group]
    done = {}                      # keyed by (dataset, id): MetaQA's vanilla and NTM questions share ids
    if os.path.exists(a.out) and not a.overwrite:
        for r in read_jsonl(a.out):
            done[(r.get("dataset"), r["id"])] = r
    todo = [it for it in items if (it["dataset"], it["id"]) not in done]
    log("%d items, %d already in %s, %d to generate" % (len(items), len(done), a.out, len(todo)))
    if not todo:
        return
    system = SYSTEMS[a.system]
    shots = {k: fewshot_examples(a, k) for k in sorted({shot_kind(it["dataset"]) for it in todo})}
    for k, ex in shots.items():
        for q, t in ex:
            log("worked example (%s): %s -> %s" % (k, q, t))
    model, tok = load_model(a, train=False, adapter=a.adapter)
    t0 = time.time()
    rows = list(done.values())
    for s in range(0, len(todo), a.chunk):
        part = todo[s:s + a.chunk]
        prompts = [tok.apply_chat_template(messages(it["question"], system, shots[shot_kind(it["dataset"])]),
                                           tokenize=False, add_generation_prompt=True) for it in part]
        texts = generate(model, tok, prompts, batch=a.gen_batch, max_new=a.max_new)
        for it, t in zip(part, texts):
            rows.append(dict(id=it["id"], dataset=it["dataset"], depth=it["depth"], question=it["question"], text=t,
                             sub_queries=parse_subqueries(t, a.max_sq)))
        write_jsonl(rows, a.out)
        log("%d/%d generated (%.1f questions/s)" % (s + len(part), len(todo), (s + len(part)) / (time.time() - t0)))
    info = dict(adapter=a.adapter, system=a.system, fewshot=max([len(v) for v in shots.values()] or [0]),
                examples={k: v for k, v in shots.items() if v}, backbone=a.backbone, n=len(rows),
                seconds=round(time.time() - t0, 1))
    with open(a.out + ".info.json", "w") as f:
        json.dump(info, f, indent=1)
    log("written: %s" % a.out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd")
    for name in ("train", "generate"):
        p = sub.add_parser(name)
        p.add_argument("--backbone", default="Qwen/Qwen2.5-7B-Instruct")
        p.add_argument("--system", choices=sorted(SYSTEMS), default="study3")
        p.add_argument("--no-4bit", action="store_true", help="load in bf16 (no bitsandbytes)")
        p.add_argument("--gen-batch", type=int, default=32)
        p.add_argument("--max-new", type=int, default=160)
        p.add_argument("--max-sq", type=int, default=3)
        p.add_argument("--sft", default="s3data/sft", help="folder with sft_train.jsonl / sft_dev.jsonl")
        p.add_argument("--tiny-test", help=argparse.SUPPRESS)
        if name == "train":
            p.add_argument("--graph", required=True, help="typed PrimeKG graph (.npz), to check dev plans")
            p.add_argument("--metaqa-graph")
            p.add_argument("--out", required=True)
            p.add_argument("--init-adapter", help="start from an existing adapter instead of a new LoRA")
            p.add_argument("--lora-r", type=int, default=16)
            p.add_argument("--lora-alpha", type=int, default=32)
            p.add_argument("--lora-dropout", type=float, default=0.05)
            p.add_argument("--lr", type=float, default=1e-4)
            p.add_argument("--epochs", type=float, default=1.0)
            p.add_argument("--max-steps", type=int, default=0)
            p.add_argument("--max-train", type=int, default=0)
            p.add_argument("--batch", type=int, default=8)
            p.add_argument("--grad-accum", type=int, default=2)
            p.add_argument("--warmup", type=float, default=0.03)
            p.add_argument("--max-len", type=int, default=512)
            p.add_argument("--dev-n", type=int, default=240)
            p.add_argument("--eval-every", type=int, default=100)
            p.add_argument("--patience", type=int, default=3)
            p.add_argument("--log-every", type=int, default=10)
            p.add_argument("--seed", type=int, default=0)
        else:
            p.add_argument("--adapter", default="none", help="adapter folder, or none")
            p.add_argument("--data", default="s3data")
            p.add_argument("--datasets", default="biohopr,biohopr3")
            p.add_argument("--split", default="test")
            p.add_argument("--items", help="comma-separated item .jsonl files instead of --data/--datasets/--split")
            p.add_argument("--limit-per-group", type=int)
            p.add_argument("--fewshot", type=int, default=0)
            p.add_argument("--graph", help="typed PrimeKG graph (.npz); not needed for generation")
            p.add_argument("--metaqa-graph", help="typed MetaQA graph (.npz), to check MetaQA worked examples")
            p.add_argument("--chunk", type=int, default=512, help="questions per saved chunk")
            p.add_argument("--overwrite", action="store_true")
            p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "train":
        cmd_train(a)
    elif a.cmd == "generate":
        cmd_generate(a)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
