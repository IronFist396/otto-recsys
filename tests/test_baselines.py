import polars as pl

from otto.baselines import history_baseline, popularity_baseline
from otto.io import normalize_events


def _prefix():
    rows = [
        # session 1: aid 10 clicked twice, aid 11 carted once (weight 6 > 2)
        (1, 10, 100, 0), (1, 10, 101, 0), (1, 11, 102, 1),
        # session 2: aid 12 then aid 13 clicked once each -> recency breaks the tie
        (2, 12, 100, 0), (2, 13, 101, 0),
    ]
    return normalize_events(pl.DataFrame(rows, schema=["session", "aid", "ts", "type"], orient="row"))


def test_history_order_and_padding():
    preds = history_baseline(_prefix(), k=5)
    clicks = {s: a for s, t, a in preds.iter_rows() if t == 0}
    assert clicks[1][:2] == [11, 10]
    assert clicks[2][:2] == [13, 12]
    assert all(len(set(a)) == len(a) <= 5 for a in clicks.values())


def test_popularity_shape():
    preds = popularity_baseline(_prefix(), k=3)
    assert preds.height == 2 * 3
    assert preds.filter(pl.col("type") == 0)["aids"][0].to_list()[0] == 10
