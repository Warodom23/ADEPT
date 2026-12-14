#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E8: GRPO for the variable-depth planner, with an outcome-only reward (GPU).

The final planner's SFT adapter (E4b) is trained further with the hand-rolled GRPO of BRACED's notebook,
so that BRACED and ADEPT use one reinforcement-learning procedure:
  - G plans per question, sampled at temperature T with top-p 0.95;
  - each plan is parsed and executed on the graph exactly as in the evaluation (adaptive/run_adaptive.py:
    relation cues, path-count votes, each benchmark's rule for the topic entity, the whole candidate list);
  - reward = F1 of the executed answer set against the gold answers, i.e. the outcome term of BRACED's reward
    alone;
  - advantage = reward minus the group mean (no division by the group's standard deviation, as BRACED);
  - groups whose rewards are all equal give no gradient and are skipped;
  - one optimizer step per kept group, loss = -(1/G) * sum_i A_i * log p(plan_i); no KL term; LoRA dropout off.
Two changes from the notebook: tokens after the end-of-turn token are masked out of log p (the notebook also
scored the padding of short completions), and questions are sampled --q-batch at a time, so the later groups
of a batch were sampled before the updates of the earlier ones in the same batch.

Prompts are the questions of the planner's SFT training file whose gold answers are in the data folder;
MetaQA NTM questions are never used. Every --ckpt-every updates the adapter is scored on the SFT dev
questions (greedy plans; macro-F1 of the executed answers over the whole list, and plan accuracy) and the
best is kept in <out>/best. Update 0, the SFT adapter itself, is scored first, so best/ stays the SFT adapter
when no check beats it. Training stops after --patience checks without gain, --max-updates updates or
--max-rollouts questions.

  check  python3 adaptive/grpo.py check --data D --sft D/sft --graph G.npz --metaqa-graph M.npz \
             --out RUN/planner_grpo/check.json                         # CPU: the reward of every gold target
  train  python3 adaptive/grpo.py train --data D --sft D/sft --graph G.npz --metaqa-graph M.npz \
             --init-adapter RUN/planner/best --backbone model/Qwen2.5-7B-Instruct --out RUN/planner_grpo
Outputs of train: best/ (adapter, dev_metrics.json, dev_samples.jsonl), ckpt_<update>/, last/, groups.jsonl
(one line per sampled question), history.json (one entry per dev check) and run_summary.json (written last).
"""
import argparse
import collections
import json
import os
import random
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from adaptive.datasets import read_jsonl                         # noqa: E402
from adaptive.plan import parse_subqueries, build_plan           # noqa: E402
from adaptive.executor import execute                            # noqa: E402
from adaptive import kselect as KS                               # noqa: E402
from adaptive.run_adaptive import Env, SEED_RULE, kind_of        # noqa: E402
from adaptive import planner as PL                               # noqa: E402

EXCLUDE = ("_ntm",)               # never trained on: NTM is the robustness test written by another model


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def dump_json(obj, path):
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(path + ".tmp", path)


# ---------------------------------------------------------------- reward
class Rewarder(object):
    """Outcome reward of a plan: the answer-set F1 of its execution, scored as adaptive/run_adaptive.py scores a
    record over the whole candidate list (exact lower-cased names). A completion without a JSON plan gets 0."""

    def __init__(self, graph, metaqa_graph=None, relations="cue", keep=1000, max_sq=3):
        self.paths = {"primekg": graph, "metaqa": metaqa_graph}
        self.relations, self.keep, self.max_sq = relations, keep, max_sq
        self.envs, self.cache = {}, {}

    def env(self, kind):
        if kind not in self.envs:
            self.envs[kind] = Env(kind, self.paths.get(kind))
        return self.envs[kind]

    def answers(self, kind, sqs):
        """Ranked answer names and plan depth of a plan (cached: the execution depends on the sub-queries only)."""
        key = (kind, tuple(sqs))
        hit = self.cache.get(key)
        if hit is None:
            env = self.env(kind)
            pl = build_plan(list(sqs), env.G, env.lex, env.matcher, relations=self.relations)
            res = execute(env.G, pl["seeds"], pl["hops"], votes="paths", exclude_seeds=SEED_RULE[kind])
            hit = ([env.G.names[u] for u in res["ranked"][:self.keep]], pl["depth"])
            if len(self.cache) > 200000:
                self.cache.clear()
            self.cache[key] = hit
        return hit

    def score(self, item, text):
        sqs = parse_subqueries(text or "", self.max_sq)
        if not sqs:
            return 0.0, dict(n_sq=0, depth=0, n_ans=0)
        ranked, depth = self.answers(kind_of(item["dataset"]), sqs)
        h, ng = KS.hits_of(dict(gold=item["gold"], ranked=ranked))
        return float(KS.f1_at(h, ng, len(ranked))["f1"]), dict(n_sq=len(sqs), depth=depth, n_ans=len(ranked))


def load_pool(data, sft_file, split, exclude=EXCLUDE):
    """SFT rows (questions as the planner was trained on them) joined with their items' gold answers."""
    rows = read_jsonl(sft_file)
    stats = collections.Counter()
    want = sorted({r["dataset"] for r in rows})
    items = {}
    for ds in want:
        p = os.path.join(data, ds, split + ".jsonl")
        if os.path.exists(p):
            for it in read_jsonl(p):
                items[(ds, it["id"])] = it
    pool = []
    for r in rows:
        ds = r["dataset"]
        if any(x in ds for x in exclude):
            stats["excluded: %s" % ds] += 1
            continue
        if ds in PL.FREEBASE_SETS:
            stats["skipped: Freebase rows"] += 1
            continue
        if r.get("qtype"):
            stats["skipped: operation rows"] += 1
            continue
        it = items.get((ds, r["id"]))
        if it is None or not it.get("gold"):
            stats["skipped: no gold answers"] += 1
            continue
        pool.append(dict(id=r["id"], dataset=ds, depth=r["depth"], question=r["question"], target=r["target"],
                         gold=it["gold"]))
        stats["used: %s" % ds] += 1
    return pool, stats


def group_of(r):
    return "%s/d%d" % (r["dataset"], r["depth"])


def cmd_check(a):
    """CPU check before the GPU run: every gold SFT target must earn the gold plan's F1 (1.0 almost everywhere;
    BioHopR depth 2 ~0.97 and MetaQA depth 1 ~0.98 by the benchmarks' own gold), and a non-plan earns 0."""
    rew = Rewarder(a.graph, a.metaqa_graph, max_sq=a.max_sq)
    out = {}
    for split, name in (("train", "sft_train.jsonl"), ("dev", "sft_dev.jsonl")):
        pool, stats = load_pool(a.data, os.path.join(a.sft, name), split)
        by = collections.defaultdict(list)
        zero = []
        t0 = time.time()
        for i, r in enumerate(pool):
            f, _ = rew.score(r, r["target"])
            by[group_of(r)].append(f)
            if i % 97 == 0:
                zero.append(rew.score(r, "I cannot answer this.")[0])
        out[split] = dict(rows=len(pool), stats=dict(sorted(stats.items())),
                          non_plan_reward=float(np.mean(zero)) if zero else None, seconds=round(time.time() - t0, 1),
                          gold_target_reward={g: dict(n=len(v), mean=round(float(np.mean(v)), 4),
                                                      share_full=round(float(np.mean([x >= 0.999 for x in v])), 4))
                                              for g, v in sorted(by.items())})
        log("%s: %d prompts with gold answers  %s" % (split, len(pool), dict(sorted(stats.items()))))
        for g, v in sorted(out[split]["gold_target_reward"].items()):
            log("  %-22s n=%6d  reward of the gold target %.4f  (F1 = 1 for %.1f%%)" % (g, v["n"], v["mean"],
                                                                                     100 * v["share_full"]))
        if out[split]["non_plan_reward"] is not None:
            log("  a completion without a plan earns %.3f" % out[split]["non_plan_reward"])
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        dump_json(out, a.out)
        log("written: %s" % a.out)
    if not out["train"]["rows"]:
        raise SystemExit("!!! no SFT training question has gold answers in %s: check --data and --sft" % a.data)
    return out


# ---------------------------------------------------------------- policy (GPU)
def lora_dropout_off(model):
    """Replace every LoRA dropout by identity: sampling and the policy-gradient pass then see the same model."""
    import torch.nn as nn
    n = 0
    for m in model.modules():
        d = getattr(m, "lora_dropout", None)
        if isinstance(d, nn.ModuleDict):
            for k in list(d.keys()):
                d[k] = nn.Identity()
                n += 1
    return n


class Policy(object):
    """The planner being trained: the backbone in 4-bit with the SFT adapter (trainable), BRACED's AdamW."""

    def __init__(self, a):
        import torch
        self.torch, self.a = torch, a
        model, tok = PL.load_model(a, train=True)
        self.n_dropout_off = lora_dropout_off(model)
        if not getattr(a, "tiny_test", False):
            model.gradient_checkpointing_enable()
        model.config.use_cache = False
        self.model, self.tok = model, tok
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(self.params, lr=a.lr, weight_decay=a.weight_decay)
        self.system = PL.SYSTEMS[a.system]
        self.dev = PL.device_of(model)
        stops = getattr(model.generation_config, "eos_token_id", None)
        stops = list(stops) if isinstance(stops, (list, tuple)) else ([stops] if stops is not None else [])
        self.stops = set(int(x) for x in stops) | {int(tok.eos_token_id)}

    def prompt(self, question):
        return self.tok.apply_chat_template(PL.messages(question, self.system), tokenize=False,
                                            add_generation_prompt=True)

    def cut(self, ids):
        """Completion tokens up to and including the first stop token; the padding after it is dropped."""
        for k, t in enumerate(ids):
            if t in self.stops:
                return ids[:k + 1]
        return ids

    def sample(self, prompts, g, temp, top_p, max_new):
        """g sampled completions per prompt: [[(text, token ids), ...], ...]."""
        torch, tok, model = self.torch, self.tok, self.model
        tok.padding_side = "left"
        model.eval()
        model.config.use_cache = True
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.dev)
        with torch.no_grad():
            gen = model.generate(**enc, do_sample=True, temperature=temp, top_p=top_p, num_return_sequences=g,
                                 max_new_tokens=max_new, pad_token_id=tok.pad_token_id)
        model.config.use_cache = False
        plen = enc["input_ids"].shape[1]
        out = []
        for i in range(len(prompts)):
            grp = []
            for j in range(g):
                ids = self.cut(gen[i * g + j, plen:].tolist())
                grp.append((tok.decode(ids, skip_special_tokens=True), ids))
            out.append(grp)
        return out

    def seq_logprobs(self, prompt, comps):
        """Sum of the token log-probabilities of each completion given the prompt (with gradient)."""
        torch, tok, model = self.torch, self.tok, self.model
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        P = len(p_ids)
        L = max([1] + [len(c) for c in comps])
        pad = tok.pad_token_id
        ids, att, mask = [], [], []
        for c in comps:
            n = len(c)
            ids.append(p_ids + list(c) + [pad] * (L - n))
            att.append([1] * (P + n) + [0] * (L - n))
            mask.append([1.0] * n + [0.0] * (L - n))
        ids = torch.tensor(ids, device=self.dev)
        att = torch.tensor(att, device=self.dev)
        mask = torch.tensor(mask, device=self.dev)
        try:            # logits of the last L + 1 positions only: P - 1 ... P + L - 1
            logits = model(input_ids=ids, attention_mask=att, logits_to_keep=L + 1).logits[:, :-1]
        except TypeError:
            logits = model(input_ids=ids, attention_mask=att).logits[:, P - 1:-1]
        lp = torch.log_softmax(logits.float(), dim=-1)
        tok_lp = lp.gather(-1, ids[:, P:].unsqueeze(-1)).squeeze(-1)
        return (tok_lp * mask).sum(-1)

    def update(self, prompt, comps, adv):
        """One optimizer step on one group: loss = -(1/G) sum_i A_i log p(completion_i)."""
        torch = self.torch
        self.model.train()
        seq_lp = self.seq_logprobs(prompt, comps)
        A = torch.tensor(adv, dtype=seq_lp.dtype, device=self.dev)
        loss = -(A * seq_lp).sum() / len(comps)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(self.params, self.a.clip)
        self.opt.step()
        return float(loss.item()), float(gn)

    def greedy(self, prompts):
        texts = PL.generate(self.model, self.tok, prompts, batch=self.a.gen_batch, max_new=self.a.max_new)
        self.model.config.use_cache = False
        return texts

    def save(self, path):
        self.model.save_pretrained(path)


# ---------------------------------------------------------------- training
def dev_score(policy, rew, checker, dev):
    """Greedy plans on the dev questions: macro-F1 of their executed answers (whole list) and plan accuracy."""
    texts = policy.greedy([policy.prompt(r["question"]) for r in dev])
    by, f1s = collections.defaultdict(list), []
    for r, t in zip(dev, texts):
        f, _ = rew.score(r, t)
        f1s.append(f)
        by[group_of(r)].append(f)
    sc = checker.score(dev, texts) if checker is not None else {}
    al = sc.get("all", {})
    res = dict(n=len(dev), macro_f1=float(np.mean(f1s)) if f1s else 0.0, plan_ok=al.get("plan_ok"),
               depth_ok=al.get("depth_ok"), json_ok=al.get("json_ok"),
               groups={g: dict(n=len(v), macro_f1=round(float(np.mean(v)), 4),
                               plan_ok=round(sc[g]["plan_ok"], 4) if g in sc else None) for g, v in sorted(by.items())})
    return res, texts


def cmd_train(a):
    random.seed(a.seed)
    np.random.seed(a.seed)
    try:
        import torch
        torch.manual_seed(a.seed)
    except ImportError:
        pass
    os.makedirs(a.out, exist_ok=True)
    pool, st = load_pool(a.data, os.path.join(a.sft, "sft_train.jsonl"), "train")
    dev, sd = load_pool(a.data, os.path.join(a.sft, "sft_dev.jsonl"), "dev")
    dev = PL.balanced(dev, a.dev_n)
    if not pool or not dev:
        raise SystemExit("!!! no prompts with gold answers (train %d, dev %d): check --data and --sft" % (len(pool),
                                                                                                       len(dev)))
    log("prompts: %d  %s" % (len(pool), dict(sorted(st.items()))))
    log("dev questions scored per check: %d" % len(dev))
    rew = Rewarder(a.graph, a.metaqa_graph, max_sq=a.max_sq)
    checker = PL.PlanChecker(a.graph, a.metaqa_graph)
    policy = Policy(a)
    log("policy ready: %d trainable tensors, LoRA dropout off in %d modules, stop tokens %s" % (
        len(getattr(policy, "params", [])), getattr(policy, "n_dropout_off", 0), sorted(getattr(policy, "stops", []))))
    rnd = random.Random(a.seed)
    order = list(range(len(pool)))
    rnd.shuffle(order)
    ptr = 0
    S = dict(updates=0, rollouts=0, skipped=0)
    by_ds = collections.defaultdict(lambda: [0, 0])
    recent = collections.deque(maxlen=200)
    hist = []
    t0 = time.time()
    best_dir = os.path.join(a.out, "best")

    def check_dev(tag):
        res, texts = dev_score(policy, rew, checker, dev)
        res.update(updates=S["updates"], rollouts=S["rollouts"], skipped=S["skipped"],
                   skip_rate=S["skipped"] / max(S["rollouts"], 1), seconds=round(time.time() - t0, 1),
                   mean_reward_recent=round(float(np.mean(recent)), 4) if recent else None, tag=tag)
        hist.append(res)
        dump_json(hist, os.path.join(a.out, "history.json"))
        return res, texts

    def keep_best(res, texts):
        policy.save(best_dir)
        dump_json(res, os.path.join(best_dir, "dev_metrics.json"))
        with open(os.path.join(best_dir, "dev_samples.jsonl"), "w") as f:
            for r, t in list(zip(dev, texts))[:200]:
                f.write(json.dumps(dict(id=r["id"], dataset=r["dataset"], question=r["question"], target=r["target"],
                                        generated=t), ensure_ascii=False) + "\n")

    sel = (lambda r: r["macro_f1"]) if a.select == "f1" else (lambda r: r["plan_ok"] or 0.0)
    res0, texts0 = check_dev("sft")
    keep_best(res0, texts0)
    best, best_u, bad = sel(res0), 0, 0
    log("update 0 (the SFT adapter): dev macro-F1 %.4f, plan %.3f, depth %.3f" % (
        res0["macro_f1"], res0["plan_ok"] or 0, res0["depth_ok"] or 0))
    gfile = open(os.path.join(a.out, "groups.jsonl"), "w")
    stop = None
    while stop is None:
        if S["updates"] >= a.max_updates:
            stop = "max updates (%d)" % a.max_updates
            break
        if S["rollouts"] >= a.max_rollouts:
            stop = "max rollouts (%d)" % a.max_rollouts
            break
        batch = []
        while len(batch) < a.q_batch:
            if ptr >= len(order):
                rnd.shuffle(order)
                ptr = 0
            batch.append(pool[order[ptr]])
            ptr += 1
        prompts = [policy.prompt(it["question"]) for it in batch]
        groups = policy.sample(prompts, a.group, a.temp, a.top_p, a.max_new)
        for it, prompt, grp in zip(batch, prompts, groups):
            if S["updates"] >= a.max_updates or S["rollouts"] >= a.max_rollouts:
                break
            S["rollouts"] += 1
            rs, infos = [], []
            for text, _ in grp:
                f, info = rew.score(it, text)
                rs.append(f)
                infos.append(info)
            if a.debug_random_reward:            # tests only: rewards that vary, to exercise the update path
                rs = [rnd.random() for _ in rs]
            r = np.asarray(rs, dtype=np.float64)
            recent.append(float(r.mean()))
            by_ds[it["dataset"]][0] += 1
            row = dict(rollout=S["rollouts"], id=it["id"], dataset=it["dataset"], depth=it["depth"],
                       rewards=[round(x, 4) for x in rs], n_unique=len({t for t, _ in grp}),
                       depths=[i["depth"] for i in infos])
            if a.log_rollouts and S["rollouts"] % a.log_rollouts == 0:
                log("rollouts %d | updates %d, skip %.0f%% | mean reward of the last %d groups %.3f | %.0f min" % (
                    S["rollouts"], S["updates"], 100.0 * (S["skipped"] + int(float(r.std()) < 1e-6)) / S["rollouts"],
                    len(recent), float(np.mean(recent)), (time.time() - t0) / 60.0))
            if float(r.std()) < 1e-6:
                S["skipped"] += 1
                by_ds[it["dataset"]][1] += 1
                row["skipped"] = True
                gfile.write(json.dumps(row) + "\n")
                continue
            adv = r - r.mean()
            if a.std_norm:
                adv = adv / (r.std() + 1e-6)
            loss, gn = policy.update(prompt, [ids for _, ids in grp], adv.tolist())
            S["updates"] += 1
            row.update(skipped=False, update=S["updates"], loss=round(loss, 5), grad_norm=round(gn, 4))
            gfile.write(json.dumps(row) + "\n")
            u = S["updates"]
            if u % a.log_every == 0:
                el = time.time() - t0
                log("update %d | rollouts %d, skip %.0f%% | mean reward of the last %d groups %.3f | %.2f rollouts/s" % (
                    u, S["rollouts"], 100.0 * S["skipped"] / S["rollouts"], len(recent), float(np.mean(recent)),
                    S["rollouts"] / max(el, 1e-9)))
            if u % a.ckpt_every == 0:
                gfile.flush()
                policy.save(os.path.join(a.out, "ckpt_%d" % u))
                res, texts = check_dev("ckpt_%d" % u)
                v = sel(res)
                log("[check at update %d] dev macro-F1 %.4f plan %.3f depth %.3f (best %.4f at update %d) | skip %.0f%%" % (
                    u, res["macro_f1"], res["plan_ok"] or 0, res["depth_ok"] or 0, best, best_u, 100 * res["skip_rate"]))
                if v > best + a.min_gain:
                    best, best_u, bad = v, u, 0
                    keep_best(res, texts)
                    log("    new best -> %s" % best_dir)
                else:
                    bad += 1
                    if a.patience and bad >= a.patience:
                        stop = "no dev gain in %d checks" % bad
                        break
        gfile.flush()
    gfile.close()
    u = S["updates"]
    if u and u % a.ckpt_every and not stop.startswith("no dev gain"):
        res, texts = check_dev("last")              # the updates after the last check
        if sel(res) > best + a.min_gain:
            best, best_u = sel(res), u
            keep_best(res, texts)
    policy.save(os.path.join(a.out, "last"))
    best_res = next((h for h in hist if h["updates"] == best_u), res0)
    summary = dict(stop=stop, updates=u, rollouts=S["rollouts"], skipped=S["skipped"],
                   skip_rate=S["skipped"] / max(S["rollouts"], 1),
                   skip_by_dataset={ds: dict(rollouts=v[0], skipped=v[1], skip_rate=v[1] / max(v[0], 1))
                                    for ds, v in sorted(by_ds.items())},
                   best_update=best_u, best_dev=best_res, start_dev=res0, checks=len(hist),
                   seconds=round(time.time() - t0, 1), prompts=dict(sorted(st.items())), dev_rows=len(dev),
                   args={k: v for k, v in vars(a).items() if k != "func"})
    dump_json(summary, os.path.join(a.out, "run_summary.json"))
    log("done (%s): %d updates from %d questions, skip rate %.0f%%; best dev macro-F1 %.4f at update %d "
        "(SFT adapter %.4f) -> %s" % (stop, u, S["rollouts"], 100 * summary["skip_rate"], best_res["macro_f1"], best_u,
                                      res0["macro_f1"], best_dir))
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd")
    for name in ("check", "train"):
        p = sub.add_parser(name)
        p.add_argument("--data", required=True, help="folder written by adaptive/datasets.py")
        p.add_argument("--sft", required=True, help="folder with sft_train.jsonl and sft_dev.jsonl")
        p.add_argument("--graph", required=True, help="typed PrimeKG graph (.npz)")
        p.add_argument("--metaqa-graph", help="typed MetaQA graph (.npz)")
        p.add_argument("--max-sq", type=int, default=3)
        if name == "check":
            p.add_argument("--out", help="check.json")
            continue
        p.add_argument("--out", required=True)
        p.add_argument("--init-adapter", help="SFT adapter to start from (the final planner: <E4b>/planner/best)")
        p.add_argument("--backbone", default="Qwen/Qwen2.5-7B-Instruct")
        p.add_argument("--system", choices=sorted(PL.SYSTEMS), default="study3")
        p.add_argument("--no-4bit", action="store_true", help="load in bf16 (no bitsandbytes)")
        p.add_argument("--group", type=int, default=8, help="plans sampled per question (BRACED: 8)")
        p.add_argument("--temp", type=float, default=1.3, help="sampling temperature (BRACED: 1.3)")
        p.add_argument("--top-p", type=float, default=0.95)
        p.add_argument("--max-new", type=int, default=160)
        p.add_argument("--lr", type=float, default=1e-5, help="BRACED: 1e-5")
        p.add_argument("--weight-decay", type=float, default=0.01, help="AdamW default, as BRACED")
        p.add_argument("--clip", type=float, default=1.0)
        p.add_argument("--std-norm", action="store_true", help="divide advantages by the group's std (classic GRPO)")
        p.add_argument("--max-updates", type=int, default=1500, help="optimizer steps; skipped groups do not count")
        p.add_argument("--max-rollouts", type=int, default=8000, help="cap on questions sampled")
        p.add_argument("--ckpt-every", type=int, default=100, help="updates between dev checks")
        p.add_argument("--patience", type=int, default=5, help="dev checks without gain before stopping (0 = never)")
        p.add_argument("--min-gain", type=float, default=1e-4)
        p.add_argument("--select", choices=["f1", "plan"], default="f1", help="dev measure that picks best/")
        p.add_argument("--dev-n", type=int, default=0, help="dev questions per check, spread over groups; 0 = all")
        p.add_argument("--q-batch", type=int, default=8, help="questions sampled per generate call")
        p.add_argument("--gen-batch", type=int, default=64, help="greedy batch of the dev checks")
        p.add_argument("--log-every", type=int, default=20, help="updates between log lines")
        p.add_argument("--log-rollouts", type=int, default=400, help="sampled questions between status lines")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--lora-r", type=int, default=16, help="only without --init-adapter (tests)")
        p.add_argument("--lora-alpha", type=int, default=32)
        p.add_argument("--lora-dropout", type=float, default=0.0)
        p.add_argument("--tiny-test", help=argparse.SUPPRESS)
        p.add_argument("--debug-random-reward", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.cmd == "check":
        return cmd_check(a)
    if a.cmd == "train":
        if not a.init_adapter and not a.tiny_test:
            raise SystemExit("!!! --init-adapter is required: GRPO starts from the SFT planner")
        if a.init_adapter and not os.path.exists(os.path.join(a.init_adapter, "adapter_config.json")):
            raise SystemExit("!!! no adapter in %s" % a.init_adapter)
        return cmd_train(a)
    ap.print_help()


if __name__ == "__main__":
    main()
