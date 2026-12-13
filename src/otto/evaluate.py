"""Official-equivalent Recall@20 (otto-de/recsys-dataset src/evaluate.py), vectorised in Polars.

preds : [session int32, type uint8, aids list[int32]]  (ranked; one row per session x type)
labels: [session int32, type uint8, aid int32]         (long; unique rows)

Matches official behaviour, including:
  * predictions truncated to top-k, duplicates count once (set semantics);
  * missing / empty predictions score 0 but still count in the denominator;
  * denominator per session = min(k, |GT|), sessions with empty GT skipped;
  * a clicks label equal to aid 0 is skipped (official `if labels['clicks']` is falsy for 0).
"""

from __future__ import annotations

import math

import polars as pl

from .config import CLICKS, METRIC_WEIGHTS, TOP_K, TYPE_NAMES

KEYS = ["session", "type", "aid"]


def explode_preds(preds: pl.DataFrame, k: int = TOP_K) -> pl.DataFrame:
    if preds.select(pl.struct("session", "type").is_duplicated().any()).item():
        raise ValueError("preds has duplicate (session, type) rows")
    return (
        preds.select(
            pl.col("session").cast(pl.Int32),
            pl.col("type").cast(pl.UInt8),
            pl.col("aids").list.head(k).list.unique().alias("aid"),
        )
        .explode("aid")
        .drop_nulls("aid")
        .with_columns(pl.col("aid").cast(pl.Int32))
    )


def evaluate(preds: pl.DataFrame, labels: pl.DataFrame, k: int = TOP_K) -> dict[str, float]:
    """Return {'clicks','carts','orders','total'}; a type with no labels gets NaN."""
    lab = labels.select(KEYS).filter(~((pl.col("type") == CLICKS) & (pl.col("aid") == 0)))
    p = explode_preds(preds, k)
    hits = dict(lab.join(p, on=KEYS, how="inner").group_by("type").len().iter_rows())
    den = dict(
        lab.group_by("session", "type")
        .len()
        .group_by("type")
        .agg(pl.col("len").clip(upper_bound=k).sum())
        .iter_rows()
    )
    out: dict[str, float] = {}
    total = 0.0
    for t, name in TYPE_NAMES.items():
        r = hits.get(t, 0) / den[t] if den.get(t) else math.nan
        out[name] = r
        total += METRIC_WEIGHTS[t] * r
    out["total"] = total
    return out


def format_scores(s: dict[str, float]) -> str:
    return " | ".join(f"{k} {v:.5f}" for k, v in s.items())


def to_official_csv_rows(preds: pl.DataFrame) -> list[str]:
    """Rows in the Kaggle submission format: '{session}_{type},aid aid ...'."""
    rows = []
    for s, t, aids in preds.iter_rows():
        rows.append(f"{s}_{TYPE_NAMES[t]},{' '.join(map(str, aids))}")
    return rows


def to_official_label_dicts(labels: pl.DataFrame) -> dict[int, dict]:
    """Labels in the official evaluator's in-memory format."""
    out: dict[int, dict] = {}
    for s, t, a in labels.iter_rows():
        d = out.setdefault(s, {"clicks": None, "carts": set(), "orders": set()})
        if t == CLICKS:
            d["clicks"] = a
        else:
            d[TYPE_NAMES[t]].add(a)
    return out
