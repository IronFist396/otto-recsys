"""Submission writing (stage 8 grows this module)."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from .config import TOP_K, TYPE_NAMES


def write_submission(preds: pl.DataFrame, path: Path, n_sessions: int | None = None) -> Path:
    """preds [session, type, aids] -> Kaggle CSV 'session_type,labels' ('{session}_{type}', space-separated aids)."""
    sub = preds.select(
        (pl.col("session").cast(pl.String) + "_" + pl.col("type").replace_strict(TYPE_NAMES, return_dtype=pl.String))
        .alias("session_type"),
        pl.col("aids").list.head(TOP_K).cast(pl.List(pl.String)).list.join(" ").alias("labels"),
    )
    if n_sessions is not None:
        assert sub.height == 3 * n_sessions, (sub.height, n_sessions)
    assert sub["session_type"].n_unique() == sub.height
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sub.write_csv(path)
    print(f"[write] {path} rows={sub.height:,} size={path.stat().st_size / 1e6:.1f} MB")
    return path
