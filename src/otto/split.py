"""Local validation split replicating otto-de/recsys-dataset src/testset.py (PLAN.md 3.1).

Official logic (verified against the source):
  * split_ts = max_ts - days.
  * Sessions whose FIRST event ts > split_ts -> test; others -> train, trimmed to ts < split_ts,
    kept if >= 2 events.
  * Test events with aids unseen in train are dropped; test sessions kept if >= 2 events.
  * Per test session with n events: cut ~ randint(1, n-1); prefix = events[:cut];
    labels from events[cut:]: clicks = first click, carts/orders = sets of aids.
The only intended difference: numpy RNG instead of Python's `random` (same distribution).
"""

from __future__ import annotations

import numpy as np
import polars as pl

from .config import CARTS, CLICKS, FOLD_SEED, N_FOLDS, ORDERS, SPLIT_SEED, VAL_DAYS
from .io import EVENT_COLS

DAY_SECONDS = 24 * 60 * 60
LABEL_SCHEMA = {"session": pl.Int32, "type": pl.UInt8, "aid": pl.Int32}


def split_train_test(events: pl.DataFrame, days: int = VAL_DAYS) -> tuple[pl.DataFrame, pl.DataFrame, int]:
    """Return (val_train, test_full, split_ts). Row order is preserved (filters only)."""
    max_ts = int(events["ts"].max())
    split_ts = max_ts - days * DAY_SECONDS
    is_test = pl.col("ts").first().over("session") > split_ts
    flagged = events.with_columns(_is_test=is_test)

    val_train = (
        flagged.filter(~pl.col("_is_test") & (pl.col("ts") < split_ts))
        .drop("_is_test")
        .filter(pl.len().over("session") >= 2)
    )
    test_full = flagged.filter(pl.col("_is_test")).drop("_is_test")
    del flagged

    known = val_train["aid"].unique().implode()
    test_full = test_full.filter(pl.col("aid").is_in(known)).filter(pl.len().over("session") >= 2)
    return val_train, test_full, split_ts


def draw_cuts(test_full: pl.DataFrame, seed: int = SPLIT_SEED) -> pl.DataFrame:
    """One cut per session, uniform on {1, ..., n-1}. Returns [session, cut]."""
    sess = test_full.group_by("session").agg(n=pl.len()).sort("session")
    n = sess["n"].to_numpy()
    rng = np.random.default_rng(seed)
    cut = 1 + np.floor(rng.random(len(n)) * (n - 1)).astype(np.int32)
    return sess.select("session").with_columns(cut=pl.Series(cut, dtype=pl.Int32))


def truncate(test_full: pl.DataFrame, cuts: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Apply cuts. Returns (prefix events, labels[session, type, aid])."""
    ev = (
        test_full.with_columns(idx=pl.int_range(pl.len(), dtype=pl.Int32).over("session"))
        .join(cuts, on="session", how="inner")
    )
    prefix = ev.filter(pl.col("idx") < pl.col("cut")).sort("session", "idx").select(EVENT_COLS)
    future = ev.filter(pl.col("idx") >= pl.col("cut"))
    del ev

    clicks = (
        future.filter(pl.col("type") == CLICKS)
        .group_by("session")
        .agg(pl.col("aid").sort_by("idx").first())
        .with_columns(type=pl.lit(CLICKS, dtype=pl.UInt8))
    )
    buys = future.filter(pl.col("type").is_in([CARTS, ORDERS])).select("session", "type", "aid").unique()
    labels = (
        pl.concat([clicks.select(LABEL_SCHEMA.keys()), buys.select(LABEL_SCHEMA.keys())])
        .cast(LABEL_SCHEMA)
        .sort("session", "type", "aid")
    )
    return prefix, labels


def make_local_split(
    events: pl.DataFrame, days: int = VAL_DAYS, seed: int = SPLIT_SEED
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, dict]:
    """events -> (val_train, val_test, val_labels, stats)."""
    val_train, test_full, split_ts = split_train_test(events, days)
    cuts = draw_cuts(test_full, seed)
    val_test, val_labels = truncate(test_full, cuts)
    stats = {
        "split_ts": split_ts,
        "val_train_sessions": val_train["session"].n_unique(),
        "val_train_events": val_train.height,
        "val_test_sessions": val_test["session"].n_unique(),
        "val_test_events": val_test.height,
        "test_full_events": test_full.height,
        "label_rows_by_type": dict(
            val_labels.group_by("type").len().sort("type").iter_rows()
        ),
    }
    return val_train, val_test, val_labels, stats


def assign_folds(sessions: pl.Series, n_folds: int = N_FOLDS, seed: int = FOLD_SEED) -> pl.DataFrame:
    """Random, balanced fold per session. Returns [session int32, fold uint8]."""
    s = sessions.unique().sort().cast(pl.Int32)
    rng = np.random.default_rng(seed)
    fold = (rng.permutation(len(s)) % n_folds).astype(np.uint8)
    return pl.DataFrame({"session": s, "fold": pl.Series(fold, dtype=pl.UInt8)})


def in_sample(col: str, frac: float, salt: int = 0) -> pl.Expr:
    """Deterministic, version-stable session sampler (multiplicative hash).
    Different `salt` values give independent samples (salt=0 is the original dev/clicks sampler)."""
    h = ((pl.col(col).cast(pl.UInt64) + salt * 1_000_003) * 2654435761) % (2**32)
    if salt:
        h = (h * 2246822519 + salt) % (2**32)
    return h < int(frac * 2**32)
