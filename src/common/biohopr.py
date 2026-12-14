# -*- coding: utf-8 -*-
"""BioHopR loading and question-template parsing (Python 3.8+).

pack(), parse_gold() and the dev carve-out are copied from the training notebook
(rl_dqd_fresh_fixed.ipynb) so the splits are exactly the ones used in BRACED:
6,669 train / 200 dev / 764 test.
"""
import ast
import json
import pickle
import random
import re

DEV_N = 200

# ---------------------------------------------------------------- the 12 two-hop templates
# id, template text, source type (S), bridge type (B), answer type (T),
# relation hop 1 (S-B) and hop 2 (B-T) as PrimeKG relation families (inferred from the
# type pair and the wording), regex for the text before the source name
_A = r"(?:an? )?"
TEMPLATES = [
    ("T01", "Name a disease that is related to a gene/protein that is associated with drug {SOURCE}.",
     "drug", "gene/protein", "disease", "drug_protein", "disease_protein",
     r"Name an? disease that is related to " + _A + r"gene/protein that is associated with drug "),
    ("T02", "Name a effect/phenotype which is a side effect of drug that can treat disease {SOURCE}.",
     "disease", "drug", "effect/phenotype", "indication", "drug_effect",
     r"Name an? effect/phenotype which is a side effect of " + _A + r"drug that can treat disease "),
    ("T03", "Name a drug that is associated with gene/protein that is related to disease {SOURCE}.",
     "disease", "gene/protein", "drug", "disease_protein", "drug_protein",
     r"Name an? drug that is associated with " + _A + r"gene/protein that is related to disease "),
    ("T04", "Name a drug that can treat a disease that is associated with gene/protein {SOURCE}.",
     "gene/protein", "disease", "drug", "disease_protein", "indication",
     r"Name an? drug that can treat " + _A + r"disease that is associated with gene/protein "),
    ("T05", "Name a drug that can treat a disease that has phenotype {SOURCE}.",
     "effect/phenotype", "disease", "drug", "disease_phenotype", "indication",
     r"Name an? drug that can treat " + _A + r"disease that has phenotype "),
    ("T06", "Name a disease that is treated by a drug that is associated with gene/protein {SOURCE}.",
     "gene/protein", "drug", "disease", "drug_protein", "indication",
     r"Name an? disease that is treated by " + _A + r"drug that is associated with gene/protein "),
    ("T07", "Name a gene/protein that is associated with drug that can treat disease {SOURCE}.",
     "disease", "drug", "gene/protein", "indication", "drug_protein",
     r"Name an? gene/protein that is associated with " + _A + r"drug that can treat disease "),
    ("T08", "Name a gene/protein that is related to a disease that is treated by drug {SOURCE}.",
     "drug", "disease", "gene/protein", "indication", "disease_protein",
     r"Name an? gene/protein that is related to " + _A + r"disease that is treated by drug "),
    ("T09", "Name a disease that is treated by a drug that has side effect {SOURCE}.",
     "effect/phenotype", "drug", "disease", "drug_effect", "indication",
     r"Name an? disease that is treated by " + _A + r"drug that has side effect "),
    ("T10", "Name a effect/phenotype of a disease that is treated by drug {SOURCE}.",
     "drug", "disease", "effect/phenotype", "indication", "disease_phenotype",
     r"Name an? effect/phenotype of " + _A + r"disease that is treated by drug "),
    ("T11", "Name a drug that has a side effect which is also a phenotype of a disease {SOURCE}.",
     "disease", "effect/phenotype", "drug", "disease_phenotype", "drug_effect",
     r"Name an? drug that has " + _A + r"side effect which is also " + _A + r"phenotype of " + _A + r"disease "),
    ("T12", "Name a disease that is related to a effect/phenotype that is associated with drug {SOURCE}.",
     "drug", "effect/phenotype", "disease", "drug_effect", "disease_phenotype",
     r"Name an? disease that is related to " + _A + r"effect/phenotype that is associated with drug "),
]
TEMPLATE_INFO = {t[0]: dict(id=t[0], text=t[1], S=t[2], B=t[3], T=t[4], rel1=t[5], rel2=t[6])
                 for t in TEMPLATES}
_COMPILED = [(t[0], re.compile(r"^\s*" + t[7] + r"(?P<src>.+?)\s*[.?]?\s*$")) for t in TEMPLATES]


def parse_question(q):
    """Return (template_id, source_name) or (None, None) when no template matches."""
    for tid, rx in _COMPILED:
        m = rx.match(q or "")
        if m:
            return tid, m.group("src").strip()
    return None, None


# ---------------------------------------------------------------- copied from the notebook
def parse_gold(raw):
    if isinstance(raw, list):
        return [str(x).strip() for x in raw]
    try:
        return [str(x).strip() for x in ast.literal_eval(str(raw).replace('array(', '').rstrip(')'))]
    except Exception:
        return [str(raw).strip()]


def pack(s):
    return dict(
        question=s.get('hop2_question', s.get('prompt', '')),
        source=str(s.get('hop2', '')),
        bridge=str(s.get('hop1', '')),
        bridge_type=str(s.get('hop1_type', '')).strip(),
        target_type=str(s.get('target_type', '')).strip(),
        gold=parse_gold(s.get('answer')),
    )


def carve_dev(all_train, dev_n=DEV_N):
    """The notebook's dev split: Random(0) shuffle of the train indices, first 200 to dev."""
    rng = random.Random(0)
    idx = list(range(len(all_train)))
    rng.shuffle(idx)
    n_dev = min(dev_n, max(1, len(all_train) // 10))
    dev_idx = set(idx[:n_dev])
    train = [e for i, e in enumerate(all_train) if i not in dev_idx]
    dev = [all_train[i] for i in idx[:n_dev]]
    return train, dev


# ---------------------------------------------------------------- loaders
def _rows(obj):
    if hasattr(obj, "to_dict") and hasattr(obj, "columns"):        # pandas DataFrame
        return obj.to_dict("records")
    return list(obj)


def raw_schema(rows, n_scan=200):
    """Field name -> (python type, example value) over the first rows."""
    out = {}
    for s in rows[:n_scan]:
        keys = list(s.keys()) if hasattr(s, "keys") else []
        for k in keys:
            if k not in out:
                v = s[k]
                out[k] = (type(v).__name__, v)
    return out


def load_splits(path):
    """BioHopR as used in BRACED: dict(train, dev, test) of packed records + raw schema."""
    with open(path, "rb") as f:
        splits = pickle.load(f)
    train_rows, test_rows = _rows(splits["train"]), _rows(splits["test"])
    all_train = [pack(s) for s in train_rows]
    test = [pack(s) for s in test_rows]
    train, dev = carve_dev(all_train)
    schema = raw_schema(train_rows)
    extra = {k: v for k, v in splits.items() if k not in ("train", "test")} if isinstance(splits, dict) else {}
    return dict(train=train, dev=dev, test=test), schema, sorted(extra)


def load_preds(path):
    """results/predictions/final_preds.json of the BRACED repository: test questions only."""
    with open(path) as f:
        rows = json.load(f)
    test = []
    for r in rows:
        tid, src = parse_question(r["q"])
        info = TEMPLATE_INFO.get(tid, {})
        test.append(dict(question=r["q"], source=src or "", bridge=None, bridge_type="", target_type="",
                         gold=[str(g).strip() for g in r["gold"]]))
    schema = raw_schema(rows)
    return dict(test=test), schema, []


def annotate(splits):
    """Add template id, types and the masked template to every record (in place)."""
    for name, recs in splits.items():
        for i, r in enumerate(recs):
            r["split"], r["idx"] = name, i
            tid, src = parse_question(r["question"])
            r["template_id"] = tid
            info = TEMPLATE_INFO.get(tid)
            r["source_type"] = info["S"] if info else ""
            has_meta = bool(r.get("bridge_type")) and bool(r.get("target_type"))
            r["types_agree"] = (bool(info) and info["B"] == r["bridge_type"] and info["T"] == r["target_type"]) \
                if has_meta else None
            if info and not r.get("bridge_type"):
                r["bridge_type"] = info["B"]
            if info and not r.get("target_type"):
                r["target_type"] = info["T"]
            r["source_in_question"] = bool(r.get("source")) and r["source"].strip().lower() in r["question"].lower()
            if not r.get("source") and src:
                r["source"] = src
            r["n_gold"] = len({g.lower().strip() for g in r["gold"] if g})
    return splits
