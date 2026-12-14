import polars as pl

from conftest import random_sessions, sessions_to_df
from otto.candidates import TARGET_SOURCES, build_candidates, normalise_matrix, target_popular
from otto.covisit import MATRICES, build_matrix
from otto.evaluate import evaluate
from otto.rules import rules_predict
from otto.split import make_local_split


def _setup(n=40):
    df = sessions_to_df(random_sessions(n_sessions=3000, n_items=200, seed=31, revisit=0.4, max_len=40))
    val_train, val_test, labels, _ = make_local_split(df, days=7)
    ev = pl.concat([val_train, val_test])
    mats = {k: build_matrix(s, ev, verbose=False) for k, s in MATRICES.items()}
    r0 = rules_predict(val_test, mats["m1_carts_orders"], mats["m2_buy2buy"], mats["m3_clicks_time"])
    norm = {k: normalise_matrix(m) for k, m in mats.items()}
    cands = build_candidates(val_test, norm, r0, target_popular(val_test, n), n=n)
    return val_test, labels, r0, cands


def test_candidates_contain_r0_and_respect_n():
    n = 40
    val_test, labels, r0, cands = _setup(n)
    for t, c in cands.items():
        assert c.select(pl.struct("session", "aid").is_duplicated().any()).item() is False
        assert c.group_by("session").len()["len"].max() <= n
        assert c["session"].n_unique() == val_test["session"].n_unique()
        # the first len(R0) candidates are exactly R0's list, in order
        top = c.filter(pl.col("r_r0").is_not_null()).group_by("session", maintain_order=True).agg("aid")
        r0_t = r0.filter(pl.col("type") == t).select("session", pl.col("aids").alias("aid"))
        merged = top.join(r0_t, on="session", suffix="_r0")
        assert (merged["aid"] == merged["aid_r0"]).all()
        # ranks are contiguous 0..k-1 per session
        assert c.group_by("session").agg(ok=(pl.col("cand_rank").max() + 1 == pl.len()))["ok"].all()
        assert set(c.columns) >= {f"r_{s}" for s in TARGET_SOURCES[t]}


def test_candidate_recall_at_least_r0():
    n = 40
    _, labels, r0, cands = _setup(n)
    for t, c in cands.items():
        preds = c.group_by("session").agg(pl.col("aid").sort_by("cand_rank")).with_columns(type=pl.lit(t, dtype=pl.UInt8))
        name = {0: "clicks", 1: "carts", 2: "orders"}[t]
        r_cand = evaluate(preds.rename({"aid": "aids"}), labels.filter(pl.col("type") == t), k=n)[name]
        r_r0 = evaluate(r0.filter(pl.col("type") == t), labels.filter(pl.col("type") == t))[name]
        assert r_cand >= r_r0 - 1e-12
