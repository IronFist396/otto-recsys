import polars as pl

from conftest import random_sessions, sessions_to_df
from otto.config import TYPE_IDS
from otto.split import assign_folds, draw_cuts, make_local_split, split_train_test, truncate
from official_ref import split_events, train_test_split

DAYS = 7


def _official(sessions):
    max_ts = max(s["events"][-1]["ts"] for s in sessions)
    return train_test_split(sessions, max_ts, DAYS * 86400)


def test_train_test_assignment_matches_official():
    sessions = random_sessions(n_sessions=1500, seed=1)
    off_train, off_test = _official(sessions)
    val_train, test_full, _ = split_train_test(sessions_to_df(sessions), DAYS)

    assert sorted(s["session"] for s in off_train) == val_train["session"].unique().sort().to_list()
    assert sorted(s["session"] for s in off_test) == test_full["session"].unique().sort().to_list()
    assert sum(len(s["events"]) for s in off_train) == val_train.height
    assert sum(len(s["events"]) for s in off_test) == test_full.height


def test_truncation_and_labels_match_official():
    sessions = random_sessions(n_sessions=1500, seed=2)
    _, off_test = _official(sessions)
    _, test_full, _ = split_train_test(sessions_to_df(sessions), DAYS)
    cuts = draw_cuts(test_full, seed=7)
    prefix, labels = truncate(test_full, cuts)
    cut_map = dict(cuts.iter_rows())

    lab_by_session = {}
    for s, t, a in labels.iter_rows():
        lab_by_session.setdefault(s, {}).setdefault(t, set()).add(a)

    for s in off_test:
        sid = s["session"]
        k = cut_map[sid]
        assert 1 <= k <= len(s["events"]) - 1
        off_prefix, off_labels = split_events(s["events"], k)
        ours_prefix = prefix.filter(pl.col("session") == sid)["aid"].to_list()
        assert ours_prefix == [e["aid"] for e in off_prefix]
        ours = lab_by_session.get(sid, {})
        # official drops a clicks label equal to aid 0 (falsy); we keep it and the evaluator skips it
        ours_clicks = ours.get(TYPE_IDS["clicks"], set()) - {0}
        assert ours_clicks == ({off_labels["clicks"]} if "clicks" in off_labels else set())
        assert ours.get(TYPE_IDS["carts"], set()) == off_labels.get("carts", set())
        assert ours.get(TYPE_IDS["orders"], set()) == off_labels.get("orders", set())


def test_make_local_split_invariants():
    df = sessions_to_df(random_sessions(n_sessions=2000, seed=3))
    val_train, val_test, val_labels, stats = make_local_split(df, DAYS, seed=42)
    tr, te = set(val_train["session"]), set(val_test["session"])
    assert not tr & te
    assert set(val_labels["session"]) <= te
    assert val_labels.select(pl.struct("session", "type", "aid").is_duplicated().any()).item() is False
    assert val_test["ts"].min() > stats["split_ts"]
    assert val_train["ts"].max() < stats["split_ts"]
    # every test session keeps >= 1 visible event and has >= 1 future event (so >= 1 label)
    assert set(val_labels["session"]) == te


def test_cuts_are_deterministic_and_folds_balanced():
    df = sessions_to_df(random_sessions(n_sessions=2000, seed=4))
    _, test_full, _ = split_train_test(df, DAYS)
    assert draw_cuts(test_full, 42).equals(draw_cuts(test_full, 42))
    folds = assign_folds(test_full["session"])
    counts = folds.group_by("fold").len()["len"].to_list()
    assert abs(counts[0] - counts[1]) <= 1
