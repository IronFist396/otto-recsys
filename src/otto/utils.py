"""Timing, memory logging and the experiment logger."""

from __future__ import annotations

import csv
import gc
import os
import subprocess
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import psutil

LOG_FIELDS = [
    "timestamp", "exp_id", "stage", "description", "n_candidates", "n_features",
    "r_clicks", "r_carts", "r_orders", "weighted", "train_rows", "peak_ram_gb",
    "wall_time_min", "git_commit", "notes",
]


def ram_gb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / 1e9


def peak_ram_gb() -> float:
    """Peak RSS of this process so far (Linux/Kaggle); falls back to current RSS elsewhere."""
    try:
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6  # KB on Linux
    except ImportError:
        return ram_gb()


def log_mem(tag: str = "") -> float:
    gc.collect()
    r = ram_gb()
    print(f"[mem] {tag}: {r:.2f} GB RSS (system available {psutil.virtual_memory().available / 1e9:.1f} GB)")
    return r


@contextmanager
def timer(tag: str):
    t0 = time.time()
    print(f"[start] {tag}")
    yield
    print(f"[done ] {tag}: {(time.time() - t0) / 60:.2f} min | RSS {ram_gb():.2f} GB")


def git_commit() -> str:
    """Commit of the installed package if known (set OTTO_COMMIT on Kaggle), else local git."""
    if os.environ.get("OTTO_COMMIT"):
        return os.environ["OTTO_COMMIT"]
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return ""


def log_experiment(path: str | Path, row: dict) -> None:
    """Append one row to experiments/log.csv (creates the file with a header)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    row = dict(row)
    row.setdefault("timestamp", datetime.now(timezone.utc).isoformat(timespec="seconds"))
    row.setdefault("git_commit", git_commit())
    row.setdefault("peak_ram_gb", round(peak_ram_gb(), 2))
    unknown = set(row) - set(LOG_FIELDS)
    if unknown:
        raise ValueError(f"unknown log fields: {unknown}")
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
