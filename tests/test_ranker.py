import numpy as np
import polars as pl

from otto.features import FEATURES
from otto.ranker import feature_importance, predict_scores, top_k_per_session, train_ranker


def _toy(n_sessions=600, per=20, seed=0):
    rng = np.random.default_rng(seed)
    n = n_sessions * per
    X = rng.normal(size=(n, len(FEATURES))).astype(np.float32)
    signal = X[:, FEATURES.index("m1_sum")] - X[:, FEATURES.index("cand_rank")]
    df = pl.DataFrame(X, schema=FEATURES).with_columns(
        session=pl.Series(np.repeat(np.arange(n_sessions), per), dtype=pl.Int32),
        aid=pl.Series(np.tile(np.arange(per), n_sessions), dtype=pl.Int32),
        _s=pl.Series(signal + rng.normal(scale=0.3, size=n)),
    )
    # the best-scoring row in each session is the positive
    return df.with_columns(label=(pl.col("_s") == pl.col("_s").max().over("session")).cast(pl.UInt8)).drop("_s")


def test_ranker_learns_signal_and_top_k():
    train, test = _toy(seed=0), _toy(seed=1)
    booster, info = train_ranker(train, num_boost_round=200, early_stopping=20, log_every=0)
    assert info["valid_rows"] > 0 and info["best_iteration"] > 0
    test = test.with_columns(score=pl.Series(predict_scores(booster, test)))
    top1 = top_k_per_session(test, k=1).explode("aids").rename({"aids": "aid"})
    hit = top1.join(test.filter(pl.col("label") == 1).select("session", "aid"), on=["session", "aid"]).height
    assert hit / top1.height > 0.6  # random would be 1/20
    imp = feature_importance([booster])
    assert set(imp["feature"].head(2)) == {"m1_sum", "cand_rank"}


def test_top_k_order():
    df = pl.DataFrame({"session": [1, 1, 1, 2], "aid": [5, 6, 7, 8], "score": [0.1, 0.9, 0.5, 0.0]})
    out = dict(top_k_per_session(df, k=2).iter_rows())
    assert out[1] == [6, 7] and out[2] == [8]
