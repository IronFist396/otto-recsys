"""Test-time inference and submission writing (PLAN.md stage 8)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from .candidates import build_candidates
from .config import TOP_K, TYPE_NAMES
from .features import FEATURES, build_features
from .ranker import predict_scores, top_k_per_session


def predict_sessions(
    prefix: pl.DataFrame,
    r0: pl.DataFrame,
    popular: dict[int, list[int]],
    items: pl.DataFrame,
    mats_norm: dict[str, pl.DataFrame],
    models: dict[tuple[int, int], object],
    n_folds: int = 2,
    extra_sources: dict[str, pl.DataFrame] | None = None,
) -> pl.DataFrame:
    """Candidates -> features -> mean of the fold models' scores -> top 20, for every target.
    prefix: events of the sessions to predict. Returns preds [session, type, aids]."""
    cands = build_candidates(prefix, mats_norm, r0, popular, extra_sources=extra_sources)
    out = []
    for t, c in cands.items():
        feats = build_features(c, prefix, items, mats_norm)
        score = np.mean([predict_scores(models[(t, f)], feats, FEATURES) for f in range(n_folds)], axis=0)
        top = top_k_per_session(feats.select("session", "aid").with_columns(score=pl.Series(score)))
        out.append(top.with_columns(type=pl.lit(t, dtype=pl.UInt8)))
        del feats, score
    return pl.concat(out).select(pl.col("session").cast(pl.Int32), "type", pl.col("aids").cast(pl.List(pl.Int32)))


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
