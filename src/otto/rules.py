"""R0: Chris Deotte's handcrafted co-visitation rerank ("Candidate ReRank Model - LB 0.575"),
vectorised in Polars. Used as the stage-3 sanity checkpoint and as a candidate source.

Clicks (one list):
  * >= 20 unique aids: score = sum over events of recency_w * type_w, recency_w = logspace(0.1, 1, n, base 2) - 1.
  * else: unique aids (most recent first) + M3 neighbours of all unique aids ranked by occurrence
    count (session aids excluded) + popular clicks.
Buys (same list used for carts and orders):
  * >= 20 unique aids: score as above with logspace(0.5, 1) + 0.1 per occurrence in the M2 lists
    of the session's cart/order aids (this can add new aids).
  * else: unique aids + count over (M1 lists of unique aids ++ M2 lists of unique buys) + popular orders.
Chris used top-15 lists for M1 and M2 and top-20 for M3; we truncate our top-20 matrices the same way.
Ties follow Python Counter insertion order, as in the original. Tested against a direct port (tests/test_rules.py).
"""

from __future__ import annotations

import polars as pl

from .baselines import popular_items
from .config import CARTS, CLICKS, ORDERS, TOP_K, TYPE_WEIGHTS

LONG_SESSION = 20


def _events(prefix: pl.DataFrame) -> pl.DataFrame:
    return prefix.with_columns(
        idx=pl.int_range(pl.len(), dtype=pl.Int32).over("session"),
        n=pl.len().over("session").cast(pl.Int32),
        tw=pl.col("type").replace_strict(TYPE_WEIGHTS, return_dtype=pl.Float64),
    ).with_columns(n_unique=pl.col("aid").n_unique().over("session"))


def recency_weight(lo: float) -> pl.Expr:
    """np.logspace(lo, 1, n, base=2) - 1 evaluated at position idx."""
    frac = pl.when(pl.col("n") > 1).then(pl.col("idx") / (pl.col("n") - 1)).otherwise(0.0)
    return (2.0 ** (lo + (1.0 - lo) * frac)) - 1.0


def _unique_aids(ev: pl.DataFrame, types: list[int] | None = None) -> pl.DataFrame:
    """Unique aids per session ordered by last occurrence, most recent first -> [session, aid, u]."""
    e = ev if types is None else ev.filter(pl.col("type").is_in(types))
    return (
        e.group_by("session", "aid").agg(last=pl.col("idx").max())
        .with_columns(u=pl.col("last").rank("ordinal", descending=True).over("session").cast(pl.Int32) - 1)
        .select("session", "aid", "u")
    )


def _neighbour_counts(srcs: list[tuple[pl.DataFrame, pl.DataFrame, int]]) -> pl.DataFrame:
    """srcs: (unique-aid frame [session, aid, u], matrix [aid_x, aid_y, rank], order offset).
    Returns [session, aid, cnt, first] where `first` reproduces Counter insertion order."""
    parts = []
    for ua, mat, offset in srcs:
        parts.append(
            ua.join(mat, left_on="aid", right_on="aid_x")
            .select("session", pl.col("aid_y").alias("aid"),
                    (offset + pl.col("u").cast(pl.Int64) * 100 + pl.col("rank").cast(pl.Int64)).alias("pos"))
        )
    return pl.concat(parts).group_by("session", "aid").agg(cnt=pl.len(), first=pl.col("pos").min())


def _short_lists(ev_short, ua, counts, popular, k) -> pl.DataFrame:
    hist = ua.sort("session", "u").group_by("session", maintain_order=True).agg(hist=pl.col("aid"))
    # Chris: Counter(...).most_common(20) first, THEN drop aids already in the session
    nb = (
        counts.sort(["session", "cnt", "first"], descending=[False, True, False])
        .filter(pl.int_range(pl.len()).over("session") < k)
        .join(ua.select("session", "aid", pl.lit(True).alias("_in")), on=["session", "aid"], how="left")
        .filter(pl.col("_in").is_null())
        .sort(["session", "cnt", "first"], descending=[False, True, False])
        .group_by("session", maintain_order=True).agg(nb=pl.col("aid"))
    )
    pop = pl.Series([popular], dtype=pl.List(pl.Int32))
    return (
        hist.join(nb, on="session", how="left")
        .with_columns(pl.col("nb").fill_null(pl.lit([], dtype=pl.List(pl.Int32))))
        .with_columns(pop=pl.lit(pop).first())
        .select("session", pl.concat_list("hist", "nb", "pop").list.unique(maintain_order=True)
                .list.head(k).alias("aids"))
    )


def _long_lists(ev_long, lo, extra, k) -> pl.DataFrame:
    # `first` = Counter insertion order: session aids by first event, then new aids from M2 lists
    s = (
        ev_long.with_columns(s=recency_weight(lo) * pl.col("tw"))
        .group_by("session", "aid").agg(pl.col("s").sum(), first=pl.col("idx").min().cast(pl.Int64))
    )
    if extra is not None:
        s = pl.concat([s, extra]).group_by("session", "aid").agg(pl.col("s").sum(), pl.col("first").min())
    return (
        s.sort(["session", "s", "first"], descending=[False, True, False])
        .group_by("session", maintain_order=True).agg(pl.col("aid").head(k).alias("aids"))
    )


def rules_predict(
    prefix: pl.DataFrame,
    m1: pl.DataFrame,
    m2: pl.DataFrame,
    m3: pl.DataFrame,
    k: int = TOP_K,
) -> pl.DataFrame:
    """Returns preds [session, type, aids] for clicks, carts and orders (carts == orders list)."""
    m1 = m1.filter(pl.col("rank") < 15).select("aid_x", "aid_y", "rank")
    m2 = m2.filter(pl.col("rank") < 15).select("aid_x", "aid_y", "rank")
    m3 = m3.filter(pl.col("rank") < 20).select("aid_x", "aid_y", "rank")
    top_clicks = popular_items(prefix, CLICKS, k)
    top_orders = popular_items(prefix, ORDERS, k)

    ev = _events(prefix)
    long_ev = ev.filter(pl.col("n_unique") >= LONG_SESSION)
    short_ev = ev.filter(pl.col("n_unique") < LONG_SESSION)
    ua_short = _unique_aids(short_ev)
    ub_short = _unique_aids(short_ev, [CARTS, ORDERS])
    ub_long = _unique_aids(long_ev, [CARTS, ORDERS])

    # clicks
    clicks = pl.concat([
        _long_lists(long_ev, 0.1, None, k),
        _short_lists(short_ev, ua_short, _neighbour_counts([(ua_short, m3, 0)]), top_clicks, k),
    ])
    # buys
    b2b_long = (
        ub_long.join(m2, left_on="aid", right_on="aid_x")
        .group_by("session", pl.col("aid_y").alias("aid"))
        .agg(s=pl.len().cast(pl.Float64) * 0.1,
             first=(10**6 + pl.col("u").cast(pl.Int64) * 100 + pl.col("rank").cast(pl.Int64)).min())
    )
    big = 10**9  # M2 occurrences come after all M1 occurrences in Chris's concatenation
    buys = pl.concat([
        _long_lists(long_ev, 0.5, b2b_long, k),
        _short_lists(short_ev, ua_short, _neighbour_counts([(ua_short, m1, 0), (ub_short, m2, big)]), top_orders, k),
    ])
    out = [clicks.with_columns(type=pl.lit(CLICKS, dtype=pl.UInt8))]
    for t in (CARTS, ORDERS):
        out.append(buys.with_columns(type=pl.lit(t, dtype=pl.UInt8)))
    return pl.concat(out).select(
        pl.col("session").cast(pl.Int32), "type", pl.col("aids").cast(pl.List(pl.Int32))
    ).sort("session", "type")
