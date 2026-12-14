# -*- coding: utf-8 -*-
"""Small helpers for unattended runs (Python 3.8+, standard library only)."""
import json
import os
import time


def atomic_json_dump(obj, path, indent=None):
    """Write JSON so that an interrupted write never leaves a half file behind."""
    tmp = "%s.tmp%d" % (path, os.getpid())
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=indent)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def peak_rss_gb():
    """Peak resident memory of this process in GB (Linux reports KB)."""
    try:
        import resource
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2.0 ** 20, 2)
    except Exception:
        return None


def lora_b_mass(model, adapter="default"):
    """Sum of |lora_B| of one adapter: 0 means the adapter weights were not loaded."""
    ps = [p for n, p in model.named_parameters() if "lora_B" in n and (".%s." % adapter) in n]
    if not ps:
        return 0.0, False
    return float(sum(float(p.detach().abs().sum()) for p in ps)), True


def touch(path):
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(path, "a"):
        os.utime(path, None)


def wait_for(path, timeout_s=3600, poll_s=1.0):
    """Block until path exists (start barrier for the speed test). Returns True if it appeared."""
    t0 = time.time()
    while not os.path.exists(path):
        if time.time() - t0 > timeout_s:
            return False
        time.sleep(poll_s)
    return True
