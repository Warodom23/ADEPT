# -*- coding: utf-8 -*-
"""Load the BRACED retrieval environment from the training notebook itself.

The notebook cells are executed (found by marker text, not by index), so the graph,
the seed matcher, the split and the typed traversal are exactly those of the reported
runs. Same approach as case_study.py, which reproduced every reported per-question
record on the server. Works without PyTorch (a stub is installed when torch is missing).
"""
import json
import os
import re
import sys
import types

# name -> (file name, preferred path fragments)
FILES = {
    "notebook": ("rl_dqd_fresh_fixed.ipynb", ["/BRACED/code/", "/BRACED/", "/workspace/"]),
    "primekg_dedup": ("primekg_dedup.py", ["/BRACED/code/", "/workspace/"]),
    "lookups": ("entity_lookups.pkl", ["/data/processed/"]),
    "relations": ("relation_index.pkl", ["/data/processed/"]),
    "splits": ("biohopr_splits.pkl", ["/cache/"]),
    "kg_csv": ("kg.csv", ["/data/raw/", "/data/", "/PrimeKG/"]),
}
SKIP_DIRS = {"__pycache__", "node_modules", "site-packages", "dist-packages", "venv", "env",
             "miniconda3", "anaconda3", "wandb", ".cache", "case_study_out"}

MARKERS = {
    "cfg": "CFG = dict(",
    "kg": "def extract_entities",
    "data": "def pack(",
    "env": "def env_execute",
    "reward": "def compute_reward",
    "policy": "def build_prompt",
    "rollout": "def sample_completions",
    "grpo": "def grpo_train",
    "quick_eval": "def quick_eval",
}


def log(*a):
    print(*a, flush=True)


def discover(roots, overrides=(), max_depth=8):
    by_name = {}
    for key, (fname, _) in FILES.items():
        by_name.setdefault(fname, []).append(key)
    found = {k: [] for k in FILES}
    for root in roots:
        if not root or not os.path.isdir(root):
            continue
        base = os.path.realpath(root).rstrip(os.sep).count(os.sep)
        for dirpath, dirnames, filenames in os.walk(root):
            depth = os.path.realpath(dirpath).count(os.sep) - base
            dirnames[:] = [] if depth >= max_depth else [
                d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
            for fn in filenames:
                for key in by_name.get(fn, ()):
                    found[key].append(os.path.join(dirpath, fn))
    paths = {}
    for key, cands in found.items():
        prefer = FILES[key][1]

        def rank(p):
            q = p.replace(os.sep, "/")
            for j, frag in enumerate(prefer):
                if frag in q:
                    return (j, len(q))
            return (len(prefer), len(q))
        if cands:
            paths[key] = sorted(cands, key=rank)[0]
    for item in overrides:
        if "=" not in item:
            raise SystemExit("--set expects NAME=PATH, got: %s" % item)
        k, v = item.split("=", 1)
        paths[k.strip()] = os.path.expanduser(v.strip())
    return paths


def stub_torch():
    t = types.ModuleType("torch")
    t.__version__ = "0.0.0-stub"
    t.cuda = types.SimpleNamespace(is_available=lambda: False, device_count=lambda: 0,
                                   get_device_name=lambda *a: "cpu", empty_cache=lambda: None,
                                   manual_seed_all=lambda *a: None)
    t.float16 = t.bfloat16 = t.float32 = t.long = None
    t.device = lambda *a, **k: "cpu"
    t.manual_seed = lambda *a: None
    sys.modules["torch"] = t


def notebook_cells(nb_path):
    with open(nb_path) as f:
        nb = json.load(f)
    return ["".join(c["source"]) if c.get("cell_type") == "code" else "" for c in nb["cells"]]


def find_cell(cells, marker, nb_path="notebook"):
    for i, s in enumerate(cells):
        if marker in s:
            return i
    raise SystemExit("!!! no cell containing '%s' in %s" % (marker, nb_path))


def exec_cell(cells, i, G, drop=(), drop_regex=None):
    keep = []
    for line in cells[i].split("\n"):
        st = line.strip()
        if st.startswith(("!", "%")) or any(d in line for d in drop):
            continue
        if drop_regex is not None and re.match(drop_regex, st):
            continue
        keep.append(line)
    log(">>> notebook cell %d" % i)
    exec(compile("\n".join(keep), "<notebook cell %d>" % i, "exec"), G)


def load_notebook(paths, parts=("cfg", "kg", "data", "env"), cfg_override=None):
    """Execute the requested notebook parts in order and return their globals."""
    try:
        import torch  # noqa: F401
    except Exception:
        stub_torch()
    for p in [os.path.dirname(paths["primekg_dedup"]) if paths.get("primekg_dedup") else None,
              os.path.dirname(paths["notebook"])]:
        if p and p not in sys.path:
            sys.path.insert(0, p)
    cells = notebook_cells(paths["notebook"])
    G = {"__name__": "__braced_kit__"}
    for part in parts:
        i = find_cell(cells, MARKERS[part], paths["notebook"])
        if part == "cfg":
            exec_cell(cells, i, G, drop=(".mkdir(",))
            upd = {}
            for key, cfg_key in (("lookups", "LOOKUPS"), ("relations", "RELATIONS"), ("splits", "SPLITS")):
                if paths.get(key):
                    upd[cfg_key] = paths[key]
            upd.update(cfg_override or {})
            G["CFG"].update(upd)
        elif part in ("grpo", "quick_eval", "rollout"):
            # definitions only: drop top-level calls such as `history = grpo_train(...)`
            exec_cell(cells, i, G, drop_regex=r"^(history\s*=|full_eval_no_sf\(|quick_eval\(|final_eval)")
        else:
            exec_cell(cells, i, G)
    if "typed_neighbors" in G:
        G["run_two_hop_vote"] = make_vote_traversal(G["typed_neighbors"])
    return G


def make_vote_traversal(typed_neighbors):
    """Bridge-vote two-hop traversal with no bridge cap: the configuration of Table 4."""
    def run_two_hop_vote(seed_ids, bridge_type, target_type):
        hop1 = set()
        for sid in seed_ids:
            hop1 |= set(typed_neighbors(sid, bridge_type))
        votes = {}
        for bridge in sorted(hop1, key=str):
            for u in typed_neighbors(bridge, target_type):
                votes[u] = votes.get(u, 0) + 1
        ranked = [u for u, _ in sorted(votes.items(), key=lambda kv: (-kv[1], str(kv[0])))]
        return hop1, ranked, votes
    return run_two_hop_vote


def resolve(kg, names):
    out = set()
    for n in names:
        try:
            i = kg.lookup(n)
        except Exception:
            i = None
        if i is not None:
            out.add(i)
    return out
