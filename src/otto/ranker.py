"""LightGBM LambdaRank rankers (PLAN.md 3.6): train, score candidates, take the top 20."""

from __future__ import annotations

import time

import lightgbm as lgb
import numpy as np
import polars as pl

from .config import TOP_K
from .features import FEATURES
from .split import in_sample

PARAMS = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "eval_at": [TOP_K],
    "lambdarank_truncation_level": TOP_K,
    "learning_rate": 0.05,
    "num_leaves": 127,
    "min_data_in_leaf": 100,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "seed": 42,
    "deterministic": True,
    "force_row_wise": True,
    "verbose": -1,
}
NUM_BOOST_ROUND = 2000
EARLY_STOPPING = 100
VALID_FRAC, VALID_SALT = 0.10, 7  # early-stopping slice of the TRAINING fold, independent of other samplers


def _dataset(df: pl.DataFrame, features: list[str], reference=None) -> lgb.Dataset:
    df = df.sort("session", "aid")  # groups must be contiguous
    groups = df.group_by("session", maintain_order=True).len()["len"].to_numpy()
    return lgb.Dataset(
        df.select(features).to_numpy().astype(np.float32),
        label=df["label"].to_numpy(),
        group=groups,
        feature_name=features,
        reference=reference,
        free_raw_data=True,
    )


def train_ranker(
    train: pl.DataFrame,
    features: list[str] = FEATURES,
    params: dict | None = None,
    num_boost_round: int = NUM_BOOST_ROUND,
    early_stopping: int = EARLY_STOPPING,
    log_every: int = 100,
) -> tuple[lgb.Booster, dict]:
    """train: [session, aid, label, features...]. Early stopping on a 10% session slice of `train`."""
    params = {**PARAMS, **(params or {})}
    is_valid = in_sample("session", VALID_FRAC, VALID_SALT)
    tr, va = train.filter(~is_valid), train.filter(is_valid)
    dtr = _dataset(tr, features)
    dva = _dataset(va, features, reference=dtr)
    t0 = time.time()
    booster = lgb.train(
        params, dtr, num_boost_round=num_boost_round, valid_sets=[dva], valid_names=["valid"],
        callbacks=[lgb.early_stopping(early_stopping, verbose=False), lgb.log_evaluation(log_every)],
    )
    info = {
        "best_iteration": booster.best_iteration,
        "valid_ndcg20": booster.best_score["valid"][f"ndcg@{TOP_K}"],
        "train_rows": tr.height, "valid_rows": va.height,
        "train_min": (time.time() - t0) / 60,
    }
    return booster, info


def predict_scores(booster: lgb.Booster, feats: pl.DataFrame, features: list[str] = FEATURES) -> np.ndarray:
    x = feats.select(features).to_numpy().astype(np.float32)
    return booster.predict(x, num_iteration=booster.best_iteration or None)


def top_k_per_session(df: pl.DataFrame, score_col: str = "score", k: int = TOP_K) -> pl.DataFrame:
    """[session, aid, score] -> [session, aids] (highest score first, ties by aid)."""
    return (
        df.sort(["session", score_col, "aid"], descending=[False, True, False])
        .group_by("session", maintain_order=True)
        .agg(pl.col("aid").head(k).alias("aids"))
    )


def feature_importance(boosters: list[lgb.Booster], features: list[str] = FEATURES) -> pl.DataFrame:
    gains = np.mean([b.feature_importance("gain") for b in boosters], axis=0)
    total = gains.sum() or 1.0
    return pl.DataFrame({"feature": features, "gain_share": gains / total}).sort("gain_share", descending=True)
