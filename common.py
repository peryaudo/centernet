"""Shared helpers for train.py and pretrain.py: config, device, metrics, R2 artifacts."""
import json
import os
import signal
import time
from pathlib import Path

import torch
from omegaconf import OmegaConf


def load_config(argv):
    """`--config path.yaml` (its `params:` section, or the whole file) plus `key=value` overrides."""
    path, overrides = None, []
    it = iter(argv)
    for a in it:
        if a == "--config":
            path = next(it)
        elif a.startswith("--config="):
            path = a.split("=", 1)[1]
        else:
            overrides.append(a)
    cfg = OmegaConf.create({})
    if path:
        raw = OmegaConf.load(path)
        cfg = raw.params if "params" in raw else raw
    return OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))


def pick_device(cfg):
    want = cfg.get("device", "cuda")
    if want == "cuda" and not torch.cuda.is_available():
        raise SystemExit("device=cuda but no CUDA GPU is visible (pass device=cpu for local smoke tests)")
    return torch.device(want)


def r2_enabled():
    return bool(os.environ.get("RUN_ID") and os.environ.get("R2_BUCKET"))


class Metrics:
    def __init__(self):
        self.dir = Path(os.environ.get("RUN_DIR", "run/local"))
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / "metrics.jsonl"

    def log(self, **kv):
        kv = {k: (float(v) if hasattr(v, "item") else v) for k, v in kv.items()}
        kv["time"] = round(time.time(), 1)
        with open(self.path, "a") as f:
            f.write(json.dumps(kv) + "\n")
        print(" ".join(f"{k}={v:.5g}" if isinstance(v, float) else f"{k}={v}" for k, v in kv.items() if k != "time"), flush=True)


def save_and_upload(state, step, best=False, sample=None):
    """Save a checkpoint locally; upload it (and an optional sample file) to R2 when running as a run."""
    out = Path(os.environ.get("RUN_DIR", "run/local"))
    out.mkdir(parents=True, exist_ok=True)
    path = out / ("best.pt" if best else "last.pt")
    torch.save(state, path)
    if r2_enabled():
        from tools import r2

        r2.put_ckpt(path, best=True) if best else r2.put_ckpt(path, step=step)
        if sample:
            r2.put_sample(sample, step=step)
    return path


class StopFlag:
    """Set on SIGTERM (pod watchdog) so the loop can save and exit cleanly."""

    def __init__(self):
        self.stop = False
        signal.signal(signal.SIGTERM, self._handler)

    def _handler(self, *_):
        print("SIGTERM received: stopping after this step", flush=True)
        self.stop = True


def unwrap(model):
    return getattr(model, "_orig_mod", model)
