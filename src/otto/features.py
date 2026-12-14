"""Labels, ranker features and training-set sampling (PLAN.md 3.5, 3.6).

Every feature is computed from data visible at prediction time:
  * session and session x item features from the session PREFIX only;
  * item features from the visible window (val: val_train + val_test prefixes;
    test: train + test prefixes), never from labels;
  * co-visitation features from the matrices of the same split.
Scale-free on purpose: history counts are per-week averages and co-visitation weights are
normalised per source item, because the final (test) window has 4 history weeks while the
validation window has 3. Missing values stay null (LightGBM treats them as missing).
"""

from __future__ import annotations

import polars as pl

from .candidates import COVIS_SOURCES, SOURCE_IDS, session_aid_table
from .config import CARTS, CLICKS, NEG_SAMPLE, ORDERS, CLICKS_SESSION_SAMPLE
from .split import in_sample

DAY = 86400
WEEK = 7 * DAY
MATRIX_NAMES = [m for m, _ in COVIS_SOURCES.values()]
SHORT = {"m1_carts_orders": "m1", "m2_buy2buy": "m2", "m3_clicks_time": "m3", "m4_next": "m4", "m5_click_buy": "m5"}
RANK_SOURCES = ["hist", "m1_all", "m2_buys", "m3_last3", "m4_last3", "m5_clicked", "r0"]

SESSION_FEATURES = ["s_len", "s_n_unique", "s_n_clicks", "s_n_carts", "s_n_orders", "s_duration", "s_hour_last"]
ITEM_FEATURES = [
    "i_clicks_hist_wk", "i_carts_hist_wk", "i_orders_hist_wk",
    "i_clicks_w", "i_carts_w", "i_orders_w",
    "i_clicks_pw", "i_carts_pw", "i_orders_pw",
    "i_events_24h", "i_cart_rate", "i_order_rate", "i_sessions_w", "i_trend",
]
SI_FEATURES = [
    "si_in_session", "si_n_clicks", "si_n_carts", "si_n_orders", "si_pos_from_end",
    "si_sec_since_last", "si_recency_score", "si_type_score", "si_carted_not_ordered",
]
COVIS_FEATURES = [f"{SHORT[m]}_{k}" for m in MATRIX_NAMES for k in ("sum", "max", "last", "rw")]
CAND_FEATURES = ["cand_rank", "rrf", "n_src", "src_mask"] + [f"r_{s}" for s in RANK_SOURCES]
FEATURES = SESSION_FEATURES + ITEM_FEATURES + SI_FEATURES + COVIS_FEATURES + CAND_FEATURES


# ------------------------------------------------------------------ item features

def item_features(history: pl.DataFrame, prefix: pl.DataFrame, history_weeks: int) -> pl.DataFrame:
    """history: full sessions before the target week (val: val_train, test: train);
    prefix: visible target-week prefixes (val: val_test, test: test).
    history_weeks: full weeks in `history` (val 3, test 4)."""
    h_end = int(history["ts"].max())
    t_end = max(h_end, int(prefix["ts"].max()))
    t = pl.col("type")

    def cnt(cond):
        return cond.sum().cast(pl.Float32)

    ev = pl.concat([
        history.select("session", "aid", "ts", "type", w=pl.lit(False)),
        prefix.select("session", "aid", "ts", "type", w=pl.lit(True)),
    ])
    in_w, in_h = pl.col("w"), ~pl.col("w")
    in_pw = in_h & (pl.col("ts") > h_end - WEEK)
    f = ev.group_by("aid").agg(
        hc=cnt(in_h & (t == CLICKS)), hca=cnt(in_h & (t == CARTS)), ho=cnt(in_h & (t == ORDERS)),
        i_clicks_w=cnt(in_w & (t == CLICKS)), i_carts_w=cnt(in_w & (t == CARTS)), i_orders_w=cnt(in_w & (t == ORDERS)),
        i_clicks_pw=cnt(in_pw & (t == CLICKS)), i_carts_pw=cnt(in_pw & (t == CARTS)), i_orders_pw=cnt(in_pw & (t == ORDERS)),
        i_events_24h=cnt(pl.col("ts") > t_end - DAY),
        i_sessions_w=pl.col("session").filter(in_w).n_unique().cast(pl.Float32),
    )
    hw = float(history_weeks)
    return f.with_columns(
        i_clicks_hist_wk=pl.col("hc") / hw, i_carts_hist_wk=pl.col("hca") / hw, i_orders_hist_wk=pl.col("ho") / hw,
        i_cart_rate=(pl.col("hca") + pl.col("i_carts_w") + 1) / (pl.col("hc") + pl.col("i_clicks_w") + 10),
        i_order_rate=(pl.col("ho") + pl.col("i_orders_w") + 1) / (pl.col("hca") + pl.col("i_carts_w") + 10),
        i_trend=(pl.col("i_clicks_w") + pl.col("i_carts_w") + pl.col("i_orders_w") + 1)
        / ((pl.col("hc") + pl.col("hca") + pl.col("ho")) / hw + 1),
    ).select(pl.col("aid").cast(pl.Int32), *[pl.col(c).cast(pl.Float32) for c in ITEM_FEATURES])


# ------------------------------------------------------------------ session / session x item

def session_features(prefix: pl.DataFrame) -> pl.DataFrame:
    t = pl.col("type")
    return prefix.group_by("session").agg(
        s_len=pl.len(), s_n_unique=pl.col("aid").n_unique(),
        s_n_clicks=(t == CLICKS).sum(), s_n_carts=(t == CARTS).sum(), s_n_orders=(t == ORDERS).sum(),
        s_duration=pl.col("ts").max() - pl.col("ts").min(),
        s_hour_last=(pl.col("ts").max() % DAY) // 3600,
    ).with_columns([pl.col(c).cast(pl.Float32) for c in SESSION_FEATURES])


def session_item_features(prefix: pl.DataFrame) -> pl.DataFrame:
    from .config import TYPE_WEIGHTS
    from .rules import recency_weight

    t = pl.col("type")
    ev = prefix.with_columns(
        idx=pl.int_range(pl.len(), dtype=pl.Int32).over("session"),
        n=pl.len().over("session").cast(pl.Int32),
        s_last_ts=pl.col("ts").max().over("session"),
        tw=t.replace_strict(TYPE_WEIGHTS, return_dtype=pl.Float64),
    ).with_columns(rw=recency_weight(0.1))
    si = ev.group_by("session", "aid").agg(
        si_n_clicks=(t == CLICKS).sum(), si_n_carts=(t == CARTS).sum(), si_n_orders=(t == ORDERS).sum(),
        si_pos_from_end=pl.col("n").first() - 1 - pl.col("idx").max(),
        si_sec_since_last=pl.col("s_last_ts").first() - pl.col("ts").max(),
        si_recency_score=pl.col("rw").sum(),
        si_type_score=(pl.col("rw") * pl.col("tw")).sum(),
    ).with_columns(
        si_in_session=pl.lit(1),
        si_carted_not_ordered=((pl.col("si_n_carts") > 0) & (pl.col("si_n_orders") == 0)).cast(pl.Int8),
    )
    return si.select("session", "aid", *[pl.col(c).cast(pl.Float32) for c in SI_FEATURES])


# ------------------------------------------------------------------ co-visitation features

def covis_features(prefix: pl.DataFrame, keys: pl.DataFrame, mats_norm: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """For each matrix: sum / max of normalised weight from all session aids to the candidate,
    the weight from the most recent aid, and the recency-weighted sum. keys: [session, aid]."""
    sa = session_aid_table(prefix).select(
        "session", pl.col("aid").alias("aid_x"), "sw", is_last=(pl.col("rec_rank") == 0)
    )
    out = keys
    for m in MATRIX_NAMES:
        p = SHORT[m]
        f = (
            sa.join(mats_norm[m], on="aid_x")
            .rename({"aid_y": "aid"})
            .join(keys, on=["session", "aid"], how="semi")
            .group_by("session", "aid")
            .agg(
                pl.col("wn").sum().alias(f"{p}_sum"),
                pl.col("wn").max().alias(f"{p}_max"),
                pl.col("wn").filter(pl.col("is_last")).sum().alias(f"{p}_last"),
                (pl.col("sw") * pl.col("wn")).sum().alias(f"{p}_rw"),
            )
        )
        out = out.join(f, on=["session", "aid"], how="left")
    return out.with_columns([pl.col(c).cast(pl.Float32) for c in COVIS_FEATURES])


# ------------------------------------------------------------------ assembly

def build_features(
    cands: pl.DataFrame, prefix: pl.DataFrame, item_feats: pl.DataFrame, mats_norm: dict[str, pl.DataFrame]
) -> pl.DataFrame:
    """cands: candidate rows [session, aid, cand_rank, rrf, n_src, src_mask, r_*...] (any subset of
    sessions, plus optional 'label'); prefix: the prefix events of those sessions."""
    prefix = prefix.join(cands.select(pl.col("session").unique()), on="session", how="semi")
    keys = cands.select("session", "aid")
    for s in RANK_SOURCES:  # targets use different source sets; absent -> null column
        if f"r_{s}" not in cands.columns:
            cands = cands.with_columns(pl.lit(None, dtype=pl.UInt8).alias(f"r_{s}"))
    df = (
        cands.join(session_features(prefix), on="session", how="left")
        .join(item_feats, on="aid", how="left")
        .join(session_item_features(prefix), on=["session", "aid"], how="left")
        .join(covis_features(prefix, keys, mats_norm), on=["session", "aid"], how="left")
        .with_columns(
            pl.col("si_in_session", "si_n_clicks", "si_n_carts", "si_n_orders", "si_carted_not_ordered",
                   "si_recency_score", "si_type_score").fill_null(0.0),
            pl.col([c for c in ITEM_FEATURES if c not in ("i_cart_rate", "i_order_rate", "i_trend")]).fill_null(0.0),
            pl.col([c for c in COVIS_FEATURES if not c.endswith("_max")]).fill_null(0.0),
        )
    )
    extra = [c for c in ("label",) if c in df.columns]
    return df.select("session", "aid", *extra, *[pl.col(c).cast(pl.Float32) for c in FEATURES]).sort("session", "aid")


def attach_labels(cands: pl.DataFrame, labels: pl.DataFrame, target: int) -> pl.DataFrame:
    lab = labels.filter(pl.col("type") == target).select("session", "aid", label=pl.lit(1, dtype=pl.UInt8))
    return cands.join(lab, on=["session", "aid"], how="left").with_columns(pl.col("label").fill_null(0))


def sample_training_rows(labeled: pl.DataFrame, target: int) -> pl.DataFrame:
    """Keep sessions with >= 1 positive candidate (clicks: also a 30% session sample), all positives,
    and a deterministic fraction of negatives."""
    df = labeled.filter(pl.col("label").max().over("session") == 1)
    if target == CLICKS:
        df = df.filter(in_sample("session", CLICKS_SESSION_SAMPLE))
    h = ((pl.col("session").cast(pl.UInt64) * 2654435761 + pl.col("aid").cast(pl.UInt64) * 40503) % (2**32))
    keep_neg = h < int(NEG_SAMPLE[target] * 2**32)
    return df.filter((pl.col("label") == 1) | keep_neg)


__all__ = ["FEATURES", "SOURCE_IDS", "attach_labels", "build_features", "item_features", "sample_training_rows"]
