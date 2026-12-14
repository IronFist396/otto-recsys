"""Candidate generation (PLAN.md 3.4): up to N candidates per session per target.

Sources (each ranks aids per session; top N kept per source):
  hist       session aids by sum(recency_w * type_w)                   (logspace 0.1..1, Chris weights)
  m1_all     M1 neighbours of all session aids
  m2_buys    M2 neighbours of the session's cart/order aids
  m3_last3   M3 neighbours of the 3 most recent unique aids
  m4_last3   M4 neighbours of the 3 most recent unique aids
  m5_clicked M5 neighbours of clicked aids
  (+ any extra source frames passed in, e.g. the transformer's top-50 later)
Co-visitation source score: sum over source aids x of recency_w(x) * w(x->y) / max_y' w(x->y').

Final order: R0's top-20 list first (so candidates always contain the R0 prediction), then the
reciprocal-rank-fusion score sum(1 / (60 + rank_in_source)), then popular fill up to N.
Per-source ranks are kept as columns: they become ranker features.
"""

from __future__ import annotations

import polars as pl

from .baselines import popular_items
from .config import CARTS, CLICKS, N_CANDIDATES, ORDERS, TYPE_WEIGHTS
from .rules import recency_weight

RRF_K = 60
SOURCE_IDS = {"hist": 0, "m1_all": 1, "m2_buys": 2, "m3_last3": 3, "m4_last3": 4, "m5_clicked": 5,
              "r0": 6, "pop": 7, "transformer": 8}

# source name -> (matrix name, which session aids feed it)
COVIS_SOURCES = {
    "m1_all": ("m1_carts_orders", "all"),
    "m2_buys": ("m2_buy2buy", "buys"),
    "m3_last3": ("m3_clicks_time", "last3"),
    "m4_last3": ("m4_next", "last3"),
    "m5_clicked": ("m5_click_buy", "clicked"),
}
TARGET_SOURCES = {
    CLICKS: ["hist", "m4_last3", "m3_last3", "m1_all"],
    CARTS: ["hist", "m1_all", "m5_clicked", "m2_buys", "m3_last3"],
    ORDERS: ["hist", "m2_buys", "m1_all", "m5_clicked"],
}


def session_aid_table(prefix: pl.DataFrame) -> pl.DataFrame:
    """Per (session, aid): history score, recency weight of last occurrence, recency rank, type flags."""
    ev = prefix.with_columns(
        idx=pl.int_range(pl.len(), dtype=pl.Int32).over("session"),
        n=pl.len().over("session").cast(pl.Int32),
        tw=pl.col("type").replace_strict(TYPE_WEIGHTS, return_dtype=pl.Float64),
    ).with_columns(rw=recency_weight(0.1))
    sa = ev.group_by("session", "aid").agg(
        hist=(pl.col("rw") * pl.col("tw")).sum(),
        last_idx=pl.col("idx").max(),
        n=pl.col("n").first(),
        clicked=(pl.col("type") == CLICKS).any(),
        bought=pl.col("type").is_in([CARTS, ORDERS]).any(),
    )
    return sa.with_columns(
        sw=(2.0 ** (0.1 + 0.9 * pl.when(pl.col("n") > 1).then(pl.col("last_idx") / (pl.col("n") - 1)).otherwise(0.0))) - 1.0,
        rec_rank=pl.col("last_idx").rank("ordinal", descending=True).over("session").cast(pl.Int32) - 1,
    )


def normalise_matrix(m: pl.DataFrame) -> pl.DataFrame:
    """w / (top weight of aid_x), so every source aid contributes at most 1 per neighbour."""
    return m.select("aid_x", "aid_y", (pl.col("w") / pl.col("w").max().over("aid_x")).alias("wn"))


def _rank_top(df: pl.DataFrame, score: str, n: int) -> pl.DataFrame:
    return (
        df.sort(["session", score, "aid"], descending=[False, True, False])
        .with_columns(rank=pl.int_range(pl.len(), dtype=pl.Int32).over("session"))
        .filter(pl.col("rank") < n)
        .select("session", "aid", "rank")
    )


def source_frames(sa: pl.DataFrame, mats: dict[str, pl.DataFrame], names: set[str], n: int) -> dict[str, pl.DataFrame]:
    """Ranked [session, aid, rank] per source."""
    feeds = {
        "all": sa,
        "buys": sa.filter(pl.col("bought")),
        "last3": sa.filter(pl.col("rec_rank") < 3),
        "clicked": sa.filter(pl.col("clicked")),
    }
    out = {}
    if "hist" in names:
        out["hist"] = _rank_top(sa.select("session", "aid", "hist"), "hist", n)
    for name, (mat_name, feed) in COVIS_SOURCES.items():
        if name not in names:
            continue
        sc = (
            feeds[feed].select("session", "aid", "sw")
            .join(mats[mat_name], left_on="aid", right_on="aid_x")
            .group_by("session", pl.col("aid_y").alias("aid"))
            .agg(score=(pl.col("sw") * pl.col("wn")).sum())
        )
        out[name] = _rank_top(sc, "score", n)
    return out


def build_candidates(
    prefix: pl.DataFrame,
    mats_norm: dict[str, pl.DataFrame],
    r0: pl.DataFrame,
    popular: dict[int, list[int]],
    n: int = N_CANDIDATES,
    extra_sources: dict[str, pl.DataFrame] | None = None,
) -> dict[int, pl.DataFrame]:
    """prefix: session prefixes (any subset of sessions); r0: rules preds [session, type, aids];
    extra_sources: name -> ranked [session, aid, rank] used for every target.
    Returns {target: [session, aid, cand_rank, rrf, n_src, src_mask, r_<source>...]}."""
    sa = session_aid_table(prefix)
    names = set().union(*TARGET_SOURCES.values())
    frames = source_frames(sa, mats_norm, names, n)
    frames.update(extra_sources or {})
    sessions = prefix.select(pl.col("session").unique())

    result = {}
    for t, src_names in TARGET_SOURCES.items():
        use = src_names + list(extra_sources or {})
        r0_t = (
            r0.filter(pl.col("type") == t).join(sessions, on="session")
            .select("session", pl.col("aids").alias("aid")).explode("aid")
            .with_columns(rank=pl.int_range(pl.len(), dtype=pl.Int32).over("session"))
        )
        long = pl.concat([
            f.select("session", pl.col("aid").cast(pl.Int32), pl.col("rank").cast(pl.Int32),
                     pl.lit(SOURCE_IDS[s], dtype=pl.UInt8).alias("src"))
            for s, f in [(s, frames[s]) for s in use] + [("r0", r0_t)]
        ])
        agg = long.group_by("session", "aid").agg(
            rrf=(1.0 / (RRF_K + pl.col("rank").filter(pl.col("src") != SOURCE_IDS["r0"]))).sum().cast(pl.Float32),
            n_src=(pl.col("src") != SOURCE_IDS["r0"]).sum().cast(pl.UInt8),
            src_mask=pl.col("src").replace_strict({i: 1 << i for i in SOURCE_IDS.values()}, return_dtype=pl.UInt16).sum(),
            *[pl.col("rank").filter(pl.col("src") == SOURCE_IDS[s]).first().cast(pl.UInt8).alias(f"r_{s}")
              for s in use + ["r0"]],
        )
        cand = (
            agg.with_columns(_r0=pl.col("r_r0").cast(pl.Int32).fill_null(10**6))
            .sort(["session", "_r0", "rrf", "aid"], descending=[False, False, True, False])
            .with_columns(cand_rank=pl.int_range(pl.len(), dtype=pl.Int32).over("session"))
            .filter(pl.col("cand_rank") < n)
            .drop("_r0")
        )
        # popular fill for sessions with fewer than n candidates
        counts = cand.group_by("session").agg(have=pl.len())
        pop = pl.DataFrame({"aid": popular[t]}, schema={"aid": pl.Int32}).with_columns(
            prank=pl.int_range(pl.len(), dtype=pl.Int32))
        fill = (
            counts.filter(pl.col("have") < n).join(pop, how="cross")
            .join(cand.select("session", "aid"), on=["session", "aid"], how="anti")
            .sort("session", "prank")
            .with_columns(cand_rank=pl.col("have") + pl.int_range(pl.len(), dtype=pl.Int32).over("session"))
            .filter(pl.col("cand_rank") < n)
            .select("session", "aid", "cand_rank",
                    src_mask=pl.lit(1 << SOURCE_IDS["pop"], dtype=pl.UInt16))
        )
        cand = pl.concat([cand, fill], how="diagonal_relaxed").with_columns(
            pl.col("rrf").fill_null(0.0), pl.col("n_src").fill_null(0),
            pl.col("cand_rank").cast(pl.UInt8),
        ).sort("session", "cand_rank")
        result[t] = cand.select(
            "session", "aid", "cand_rank", "rrf", "n_src", "src_mask", *[f"r_{s}" for s in use + ["r0"]]
        )
    return result


def target_popular(prefix: pl.DataFrame, n: int = N_CANDIDATES) -> dict[int, list[int]]:
    """Popular fill list per target: most frequent aids of that event type in the visible week."""
    return {t: popular_items(prefix, t, n) for t in TARGET_SOURCES}


def candidate_hits(cand: pl.DataFrame, labels: pl.DataFrame, t: int, ns=(20, 50, 100)) -> dict[int, int]:
    """Number of label hits within the first N candidates, for each N."""
    j = cand.join(labels.filter(pl.col("type") == t).select("session", "aid"), on=["session", "aid"])
    return {n: j.filter(pl.col("cand_rank") < n).height for n in ns}


def recall_denominator(labels: pl.DataFrame, t: int, cap: int) -> int:
    lab = labels.filter(pl.col("type") == t)
    if t == CLICKS:
        lab = lab.filter(pl.col("aid") != 0)  # official evaluator quirk, see evaluate.py
    return int(lab.group_by("session").len().select(pl.col("len").clip(upper_bound=cap).sum()).item())
