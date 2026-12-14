# -*- coding: utf-8 -*-
"""The lab configuration file (lab_config.json) shared by preflight.py and run_queue.py.

Paths in the file may be relative: they are read relative to the folder of the file, so the
whole braced_lab/ folder can be copied anywhere.
"""
import json
import os
import shutil
import subprocess

KIT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# priority order: if the queue is stopped early, the runs that matter most are done first
VARIANTS = ["main", "outcome_only", "no_structure", "no_bridge", "no_format", "no_outcome",
            "equal", "struct_heavy", "outcome_heavy"]

DEFAULTS = dict(
    backbone="Qwen/Qwen2.5-7B-Instruct",   # Hugging Face id or a local folder
    hf_home=None,                          # where Hugging Face keeps the model (needs ~16 GB)
    out_root="outputs",
    gpu="0",
    parallel=3,                            # runs at the same time on the one GPU
    gpu_gb_per_job=14,                     # free GPU memory needed before a run is started
    variants=VARIANTS,
    seeds=[1, 2, 3],
    eval_splits="test,dev",
    klabels=True,                          # BRACED adapter on dev and train (K labels, Study 3)
    keep_ckpts=False,                      # keep ckpt_* folders (about 40 MB each, ~14 per run)
    keep_ranked_variants=300,
    keep_ranked_braced=5000,
    push=None,                             # e.g. "user@server:/path/to/lab_results/"
    train_cfg={},                          # CFG overrides for every training run (tests only)
    max_attempts=2,
)
PATH_KEYS = ("notebook", "primekg_dedup", "lookups", "relations", "splits", "sft_adapter",
             "braced_adapter", "reference_vote_cache", "reference_vote_perq", "reference_train_perq",
             "out_root", "hf_home")
REQUIRED = ("notebook", "primekg_dedup", "lookups", "relations", "splits", "sft_adapter")


def _resolve(base, v):
    return os.path.normpath(os.path.join(base, os.path.expanduser(str(v))))


def load(path):
    path = os.path.abspath(os.path.expanduser(path))
    with open(path) as f:
        raw = json.load(f)
    base = os.path.dirname(path)
    cfg = dict(DEFAULTS)
    cfg.update({k: v for k, v in raw.items() if not k.startswith("_")})
    for k in PATH_KEYS:
        if cfg.get(k):
            cfg[k] = _resolve(base, cfg[k])
    b = cfg.get("backbone")
    if b and (str(b).startswith(("/", ".", "~")) or os.path.isdir(_resolve(base, b))):
        cfg["backbone"] = _resolve(base, b)
    cfg["config_path"] = path
    cfg["runs_root"] = os.path.join(cfg["out_root"], "runs")
    cfg["eval_root"] = os.path.join(cfg["out_root"], "eval")
    cfg["logs"] = os.path.join(cfg["out_root"], "logs")
    unknown = [v for v in cfg["variants"] if v not in VARIANTS]
    if unknown:
        with open(os.path.join(KIT, "ablation", "variants.json")) as f:
            known = json.load(f)["variants"]
        bad = [v for v in unknown if v not in known]
        if bad:
            raise SystemExit("!!! unknown variant(s) in %s: %s" % (path, ", ".join(bad)))
    return cfg


def common_args(cfg):
    """Flags that point train_variant.py / eval_variant.py at the lab copies of every file."""
    a = ["--notebook", cfg["notebook"], "--primekg-dedup", cfg["primekg_dedup"],
         "--cfg", "LOOKUPS=" + cfg["lookups"], "--cfg", "RELATIONS=" + cfg["relations"],
         "--cfg", "SPLITS=" + cfg["splits"]]
    if cfg.get("backbone"):
        a += ["--cfg", "BACKBONE=" + cfg["backbone"]]
    return a


def gpu_list(cfg):
    """GPU indices from the config: "0" or "0,1" (nvidia-smi numbering)."""
    return [g.strip() for g in str(cfg.get("gpu", "0")).split(",") if g.strip()] or ["0"]


def child_env(cfg, parallel=1, gpu=None):
    """Environment of one run: it sees exactly one GPU (the first in the config unless given)."""
    env = dict(os.environ)
    env.update(PYTHONHASHSEED="0", PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false",
               CUDA_DEVICE_ORDER="PCI_BUS_ID",
               CUDA_VISIBLE_DEVICES=str(gpu if gpu is not None else gpu_list(cfg)[0]))
    env.setdefault("OMP_NUM_THREADS", str(max(1, (os.cpu_count() or 4) // max(1, int(parallel)))))
    if cfg.get("hf_home"):
        env["HF_HOME"] = cfg["hf_home"]
    return env


def gpu_info(index="0"):
    """nvidia-smi summary of one GPU, or None when there is no nvidia-smi (CPU test mode)."""
    if not shutil.which("nvidia-smi"):
        return None
    q = "name,memory.total,memory.used,memory.free,utilization.gpu,driver_version"
    try:
        out = subprocess.run(["nvidia-smi", "-i", str(index), "--query-gpu=" + q, "--format=csv,noheader,nounits"],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
                             timeout=30).stdout.strip().splitlines()
        name, tot, used, free, util, drv = [x.strip() for x in out[0].split(",")]
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                               "--format=csv,noheader,nounits"], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              universal_newlines=True, timeout=30).stdout.strip().splitlines()
        return dict(name=name, total_gb=round(float(tot) / 1024, 1), used_gb=round(float(used) / 1024, 1),
                    free_gb=round(float(free) / 1024, 1), util=int(float(util)), driver=drv,
                    apps=[a.strip() for a in apps if a.strip()])
    except Exception:
        return None


def meminfo_gb():
    out = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                if k in ("MemTotal", "MemAvailable"):
                    out[k] = round(int(v.split()[0]) / 2.0 ** 20, 1)
    except Exception:
        pass
    return out.get("MemTotal"), out.get("MemAvailable")


def vote_reference(cfg):
    """Saved per-question records of the reported BRACED run (bridge-vote ordering, K = 25)."""
    out = {}
    for key in ("reference_vote_cache", "reference_vote_perq", "reference_train_perq"):
        p = cfg.get(key)
        if p and os.path.exists(p):
            with open(p) as f:
                out[key] = json.load(f)
    return out
