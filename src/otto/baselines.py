"""B0 popularity and B1 session-history baselines (PLAN.md Section 5, row 1).

Popularity uses the visible part of the target week (the session prefixes), which is
legitimate (it is model input, not labels) and stronger than older weeks.
"""

from __future__ import annotations

import polars as pl

from .config import TOP_K, TYPE_NAMES, TYPE_WEIGHTS


def popular_items(events: pl.DataFrame, type_: int, n: int) -> list[int]:
    return (
        events.filter(pl.col("type") == type_)
        .group_by("aid")
        .len()
        .sort(["len", "aid"], descending=[True, False])
        .head(n)["aid"]
        .to_list()
    )


def _attach_list(sessions: pl.DataFrame, type_: int, aids: list[int]) -> pl.DataFrame:
    const = pl.DataFrame(
        {"type": [type_], "aids": [aids]},
        schema={"type": pl.UInt8, "aids": pl.List(pl.Int32)},
    )
    return sessions.join(const, how="cross")


def popularity_baseline(prefix: pl.DataFrame, k: int = TOP_K) -> pl.DataFrame:
    """B0: same top-k list per type for every session."""
    sessions = prefix.select(pl.col("session").unique().sort())
    return pl.concat(
        [_attach_list(sessions, t, popular_items(prefix, t, k)) for t in TYPE_NAMES]
    )


def session_history_scores(prefix: pl.DataFrame) -> pl.DataFrame:
    """Per (session, aid): type-weighted interaction count and last position in the session."""
    return (
        prefix.with_columns(
            idx=pl.int_range(pl.len(), dtype=pl.Int32).over("session"),
            w=pl.col("type").replace_strict(TYPE_WEIGHTS, return_dtype=pl.Float32),
        )
        .group_by("session", "aid")
        .agg(score=pl.col("w").sum(), last_idx=pl.col("idx").max())
    )


def history_baseline(prefix: pl.DataFrame, k: int = TOP_K) -> pl.DataFrame:
    """B1: session aids by (type-weighted count, recency), padded with per-type popularity."""
    hist = (
        session_history_scores(prefix)
        .sort(["session", "score", "last_idx"], descending=[False, True, True])
        .group_by("session", maintain_order=True)
        .agg(pl.col("aid").head(k).alias("hist"))
    )
    out = []
    for t in TYPE_NAMES:
        pop = popular_items(prefix, t, 2 * k)
        out.append(
            _attach_list(hist, t, pop).select(
                "session",
                "type",
                pl.concat_list("hist", "aids").list.unique(maintain_order=True).list.head(k).alias("aids"),
            )
        )
    return pl.concat(out)
