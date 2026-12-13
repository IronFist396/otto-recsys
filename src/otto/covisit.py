"""Five co-visitation matrices (PLAN.md 3.2).

Each matrix maps aid_x -> its top-K aid_y by accumulated weight. Output frame:
    aid_x int32, aid_y int32, w float32, rank uint8   (sorted by aid_x, rank)

Pair-based matrices (M1, M2, M3, M5) follow Chris Deotte's public recipe:
  last 30 events per session -> self-join on session -> time-window filter, aid_x != aid_y
  -> de-duplicate pairs within a session -> weight -> sum over sessions -> top-K.
M4 (next-item) uses within-session shifts instead of a join.

Memory is bounded two ways: aid_x is split into `n_parts` hash parts (top-K is per aid_x,
so parts are independent), and sessions are processed in chunks whose estimated join size
stays under `max_pairs` rows.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import polars as pl

from .config import CARTS, CLICKS, COVISIT_LAST_N_EVENTS, COVISIT_TOP_K, ORDERS, TYPE_WEIGHTS
from .utils import ram_gb

HOUR = 3600
DAY = 24 * HOUR
OUT_SCHEMA = {"aid_x": pl.Int32, "aid_y": pl.Int32, "w": pl.Float32, "rank": pl.UInt8}


@dataclass(frozen=True)
class CovisitSpec:
    name: str
    kind: str                     # "pairs" or "next"
    window: int = DAY             # pairs: max |ts_y - ts_x| (strict <), seconds
    weight: str = "one"           # "type" | "time" | "one" | "step"
    base_types: tuple | None = None   # event types kept before taking the last N
    left_types: tuple | None = None   # types allowed for aid_x
    right_types: tuple | None = None  # types allowed for aid_y
    directional: bool = False     # pairs: require ts_y >= ts_x
    n_parts: int = 1
    steps: int = 3                # next: y up to `steps` positions after x


MATRICES: dict[str, CovisitSpec] = {
    # M1 carts-orders: type-weighted, symmetric, 24 h
    "m1_carts_orders": CovisitSpec("m1_carts_orders", "pairs", window=DAY, weight="type", n_parts=8),
    # M2 buy2buy: carts+orders only, symmetric, 14 days
    "m2_buy2buy": CovisitSpec(
        "m2_buy2buy", "pairs", window=14 * DAY, weight="one", base_types=(CARTS, ORDERS), n_parts=1
    ),
    # M3 clicks: time-weighted (later pairs weigh more), symmetric, 24 h
    "m3_clicks_time": CovisitSpec("m3_clicks_time", "pairs", window=DAY, weight="time", n_parts=8),
    # M4 next-item: x -> y at 1..3 steps later (consecutive repeats removed), weight 1/step
    "m4_next": CovisitSpec("m4_next", "next", weight="step", steps=3, n_parts=4),
    # M5 click -> buy: clicked x, then carted/ordered y within 24 h
    "m5_click_buy": CovisitSpec(
        "m5_click_buy", "pairs", window=DAY, weight="one",
        left_types=(CLICKS,), right_types=(CARTS, ORDERS), directional=True, n_parts=2,
    ),
}


# ---------------------------------------------------------------- helpers

def last_n_events(events: pl.DataFrame, n: int = COVISIT_LAST_N_EVENTS, types: tuple | None = None) -> pl.DataFrame:
    """Keep each session's last n events (rows assumed in time order within session)."""
    ev = events if types is None else events.filter(pl.col("type").is_in(list(types)))
    pos_from_end = pl.len().over("session") - 1 - pl.int_range(pl.len()).over("session")
    return ev.filter(pos_from_end < n)


def _session_chunks(left: pl.DataFrame, right_counts: pl.DataFrame, max_pairs: int) -> list[tuple[int, int]]:
    """Contiguous session ranges whose estimated join size (sum n_left * n_right) <= max_pairs."""
    est = (
        left.group_by("session").agg(nl=pl.len())
        .join(right_counts, on="session", how="inner")
        .sort("session")
        .with_columns(e=(pl.col("nl").cast(pl.Int64) * pl.col("nr")))
    )
    if est.height == 0:
        return []
    est = est.with_columns(c=(pl.col("e").cum_sum() - pl.col("e")) // max_pairs)
    b = est.group_by("c").agg(lo=pl.col("session").min(), hi=pl.col("session").max()).sort("c")
    return list(zip(b["lo"].to_list(), b["hi"].to_list()))


def _combine(frames: list[pl.DataFrame]) -> pl.DataFrame:
    if len(frames) == 1:
        return frames[0]
    return pl.concat(frames).group_by("aid_x", "aid_y").agg(pl.col("w").sum())


def top_k(agg: pl.DataFrame, k: int) -> pl.DataFrame:
    """Top-k aid_y per aid_x by weight; ties broken by smaller aid_y (deterministic)."""
    return (
        agg.sort(["aid_x", "w", "aid_y"], descending=[False, True, False])
        .with_columns(rank=pl.int_range(pl.len()).over("aid_x"))
        .filter(pl.col("rank") < k)
        .select(
            pl.col("aid_x").cast(pl.Int32), pl.col("aid_y").cast(pl.Int32),
            pl.col("w").cast(pl.Float32), pl.col("rank").cast(pl.UInt8),
        )
    )


# ---------------------------------------------------------------- pair matrices

def _pairs_chunk(spec: CovisitSpec, left: pl.DataFrame, right: pl.DataFrame, ts_min: int, ts_max: int) -> pl.DataFrame:
    p = left.join(right, on="session").filter(pl.col("aid") != pl.col("aid_y"))
    dt = pl.col("ts_y") - pl.col("ts")
    p = p.filter((dt >= 0) & (dt < spec.window)) if spec.directional else p.filter(dt.abs() < spec.window)

    if spec.weight == "type":
        p = p.select("session", "aid", "aid_y", "type_y").unique().with_columns(
            w=pl.col("type_y").replace_strict(TYPE_WEIGHTS, return_dtype=pl.Float32)
        )
    elif spec.weight == "time":
        span = max(ts_max - ts_min, 1)
        p = p.group_by("session", "aid", "aid_y").agg(pl.col("ts").max()).with_columns(
            w=(1 + 3 * (pl.col("ts") - ts_min) / span).cast(pl.Float32)
        )
    elif spec.weight == "one":
        p = p.select("session", "aid", "aid_y").unique().with_columns(w=pl.lit(1.0, dtype=pl.Float32))
    else:
        raise ValueError(spec.weight)
    return p.group_by(pl.col("aid").alias("aid_x"), "aid_y").agg(pl.col("w").sum())


def _build_pairs(spec, events, k, max_pairs, combine_rows, verbose) -> pl.DataFrame:
    ts_min, ts_max = int(events["ts"].min()), int(events["ts"].max())
    base = last_n_events(events, types=spec.base_types)
    right_cols = ["session", "aid", "ts"] + (["type"] if spec.weight == "type" else [])
    left_all = base if spec.left_types is None else base.filter(pl.col("type").is_in(list(spec.left_types)))
    right = base if spec.right_types is None else base.filter(pl.col("type").is_in(list(spec.right_types)))
    left_all = left_all.select("session", "aid", "ts")
    right = right.select(right_cols).rename(lambda c: c if c == "session" else f"{c}_y")
    del base
    right_counts = right.group_by("session").agg(nr=pl.len())

    out = []
    for part in range(spec.n_parts):
        left = left_all.filter(pl.col("aid") % spec.n_parts == part)
        chunks = _session_chunks(left, right_counts, max_pairs)
        acc, acc_rows, t0 = [], 0, time.time()
        for lo, hi in chunks:
            in_chunk = pl.col("session").is_between(lo, hi)
            agg = _pairs_chunk(spec, left.filter(in_chunk), right.filter(in_chunk), ts_min, ts_max)
            acc.append(agg)
            acc_rows += agg.height
            if acc_rows > combine_rows:
                acc = [_combine(acc)]
                acc_rows = acc[0].height
        part_top = top_k(_combine(acc), k) if acc else pl.DataFrame(schema=OUT_SCHEMA)
        out.append(part_top)
        if verbose:
            print(f"  {spec.name} part {part + 1}/{spec.n_parts}: {len(chunks)} chunks, "
                  f"{(time.time() - t0) / 60:.1f} min, RSS {ram_gb():.1f} GB")
        del acc, left
    return pl.concat(out).sort("aid_x", "rank")


# ---------------------------------------------------------------- next-item matrix

def _build_next(spec, events, k, max_pairs, combine_rows, verbose) -> pl.DataFrame:
    changed = (pl.col("aid") != pl.col("aid").shift(1).over("session")).fill_null(True)
    base = last_n_events(events.filter(changed)).select("session", "aid")
    counts = base.select(pl.col("session").unique()).with_columns(nr=pl.lit(spec.steps, dtype=pl.Int64))
    chunks = _session_chunks(base, counts, max_pairs)
    out = []
    for part in range(spec.n_parts):
        acc, acc_rows, t0 = [], 0, time.time()
        for lo, hi in chunks:
            c = base.filter(pl.col("session").is_between(lo, hi))
            pairs = pl.concat([
                c.select(
                    "session", pl.col("aid").alias("aid_x"),
                    pl.col("aid").shift(-s).over("session").alias("aid_y"),
                    pl.lit(1.0 / s, dtype=pl.Float32).alias("w"),
                )
                for s in range(1, spec.steps + 1)
            ])
            agg = (
                pairs.filter(pl.col("aid_x") % spec.n_parts == part)
                .drop_nulls("aid_y").filter(pl.col("aid_x") != pl.col("aid_y"))
                .group_by("session", "aid_x", "aid_y").agg(pl.col("w").max())
                .group_by("aid_x", "aid_y").agg(pl.col("w").sum())
            )
            acc.append(agg)
            acc_rows += agg.height
            if acc_rows > combine_rows:
                acc = [_combine(acc)]
                acc_rows = acc[0].height
        out.append(top_k(_combine(acc), k) if acc else pl.DataFrame(schema=OUT_SCHEMA))
        if verbose:
            print(f"  {spec.name} part {part + 1}/{spec.n_parts}: {len(chunks)} chunks, "
                  f"{(time.time() - t0) / 60:.1f} min, RSS {ram_gb():.1f} GB")
        del acc
    return pl.concat(out).sort("aid_x", "rank")


# ---------------------------------------------------------------- entry point

def build_matrix(
    spec: CovisitSpec,
    events: pl.DataFrame,
    k: int = COVISIT_TOP_K,
    max_pairs: int = 120_000_000,
    combine_rows: int = 250_000_000,
    verbose: bool = True,
) -> pl.DataFrame:
    """events: canonical frame (session, aid, ts, type), rows in time order within session."""
    builder = _build_pairs if spec.kind == "pairs" else _build_next
    return builder(spec, events, k, max_pairs, combine_rows, verbose)
