"""Shared training utilities: run directories, CSV logging, seeding."""
from __future__ import annotations

import csv
import json
import random
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "results"


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


class RunLogger:
    """Writes results/<algo>/seed<k>/{config.json, log.csv} and prints progress."""

    def __init__(self, algo: str, seed: int, config: dict):
        self.dir = RESULTS / "train" / algo / f"seed{seed}"
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "config.json").write_text(json.dumps(config, indent=2, default=str))
        self.path = self.dir / "log.csv"
        self.file = None
        self.t0 = time.time()
        self.algo, self.seed = algo, seed

    def log(self, row: dict):
        row = {"wall_s": round(time.time() - self.t0, 1), **row}
        if self.file is None:
            self.file = open(self.path, "w", newline="")
            self.writer = csv.DictWriter(self.file, fieldnames=list(row))
            self.writer.writeheader()
        self.writer.writerow(row)
        self.file.flush()
        msg = " ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items())
        print(f"[{self.algo} s{self.seed}] {msg}", flush=True)


def summarise(results):
    """Mean metrics over a batch of (metrics, transitions) episode results."""
    ms = [m for m, _ in results]
    return {
        "ret_mean": float(np.mean([m["return"] for m in ms])),
        "ret_std": float(np.std([m["return"] for m in ms])),
        "delivery": float(np.mean([m["delivery_rate"] for m in ms])),
        "lost": float(np.mean([m["lost"] for m in ms])),
        "mean_blue": float(np.mean([m["mean_blue"] for m in ms])),
    }
