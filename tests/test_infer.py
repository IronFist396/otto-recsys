"""End-to-end inference on toy data: valid submission, deterministic, chunk-invariant."""

import polars as pl

from conftest import random_sessions, sessions_to_df
from otto.candidates import normalise_matrix, target_popular
from otto.covisit import MATRICES, build_matrix
from otto.features import attach_labels, build_features, item_features, sample_training_rows
from otto.infer import predict_sessions, write_submission
from otto.ranker import train_ranker
from otto.rules import rules_predict
from otto.split import make_local_split


def test_end_to_end_submission(tmp_path):
    df = sessions_to_df(random_sessions(n_sessions=2500, n_items=150, seed=51, revisit=0.4, max_len=40))
    val_train, val_test, labels, _ = make_local_split(df, days=7)
    mats = {k: build_matrix(s, pl.concat([val_train, val_test]), verbose=False) for k, s in MATRICES.items()}
    norm = {k: normalise_matrix(m) for k, m in mats.items()}
    r0 = rules_predict(val_test, mats["m1_carts_orders"], mats["m2_buy2buy"], mats["m3_clicks_time"])
    items = item_features(val_train, val_test, 3)
    pop = target_popular(val_test)

    from otto.candidates import build_candidates
    cands = build_candidates(val_test, norm, r0, pop)
    models = {}
    for t, c in cands.items():
        tr = sample_training_rows(build_features(attach_labels(c, labels, t), val_test, items, norm), t)
        for f in (0, 1):
            models[(t, f)], _ = train_ranker(tr, num_boost_round=30, early_stopping=10, log_every=0)

    preds = predict_sessions(val_test, r0, pop, items, norm, models)
    n = val_test["session"].n_unique()
    assert preds.height == 3 * n
    assert preds["aids"].list.len().max() <= 20
    assert (preds["aids"].list.len() == preds["aids"].list.unique().list.len()).all()

    # chunk invariance: predicting two halves separately gives the same lists
    sess = val_test["session"].unique().sort()
    halves = [val_test.filter(pl.col("session").is_in(sess[:n // 2].implode())),
              val_test.filter(pl.col("session").is_in(sess[n // 2:].implode()))]
    both = pl.concat([predict_sessions(h, r0, pop, items, norm, models) for h in halves]).sort("session", "type")
    assert both.equals(preds.sort("session", "type"))

    path = write_submission(preds, tmp_path / "sub.csv", n_sessions=n)
    sub = pl.read_csv(path)
    assert sub.columns == ["session_type", "labels"] and sub.height == 3 * n
