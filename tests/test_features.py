"""Features vs. brute-force recomputation, plus leakage and sampling checks."""

import random
from collections import defaultdict

import polars as pl
import pytest

from conftest import random_sessions, sessions_to_df
from otto.candidates import build_candidates, normalise_matrix, target_popular
from otto.config import CARTS, CLICKS, ORDERS
from otto.covisit import MATRICES, build_matrix
from otto.features import (FEATURES, attach_labels, build_features, item_features,
                           sample_training_rows)
from otto.rules import rules_predict
from otto.split import make_local_split, split_train_test


@pytest.fixture(scope="module")
def world():
    df = sessions_to_df(random_sessions(n_sessions=2500, n_items=150, seed=41, revisit=0.4, max_len=40))
    val_train, val_test, labels, stats = make_local_split(df, days=7)
    ev = pl.concat([val_train, val_test])
    mats = {k: build_matrix(s, ev, verbose=False) for k, s in MATRICES.items()}
    norm = {k: normalise_matrix(m) for k, m in mats.items()}
    r0 = rules_predict(val_test, mats["m1_carts_orders"], mats["m2_buy2buy"], mats["m3_clicks_time"])
    cands = build_candidates(val_test, norm, r0, target_popular(val_test, 30), n=30)
    items = item_features(val_train, val_test, history_weeks=3)
    feats = {t: build_features(attach_labels(c, labels, t), val_test, items, norm) for t, c in cands.items()}
    return dict(df=df, val_train=val_train, val_test=val_test, labels=labels, ev=ev, norm=norm,
                cands=cands, items=items, feats=feats, stats=stats)


def test_schema(world):
    assert len(FEATURES) == len(set(FEATURES)) and len(FEATURES) >= 55
    for t, f in world["feats"].items():
        assert f.height == world["cands"][t].height
        assert all(f.schema[c] == pl.Float32 for c in FEATURES)
        assert f.select(pl.struct("session", "aid").is_duplicated().any()).item() is False
        # floats never NaN (nulls are allowed and mean "missing")
        assert f.select(pl.any_horizontal([pl.col(c).is_nan() for c in FEATURES]).any()).item() is False


def test_session_and_history_features_match_prefix(world):
    f = world["feats"][CARTS]
    by_s = defaultdict(list)
    for s, a, ts, t in world["val_test"].iter_rows():
        by_s[s].append((a, ts, t))
    rows = f.sample(400, seed=1).iter_rows(named=True)
    for r in rows:
        evs = by_s[r["session"]]
        assert r["s_len"] == len(evs)
        assert r["s_n_carts"] == sum(t == CARTS for _, _, t in evs)
        assert r["s_duration"] == evs[-1][1] - evs[0][1]
        mine = [i for i, (a, _, _) in enumerate(evs) if a == r["aid"]]
        assert r["si_in_session"] == (1.0 if mine else 0.0)
        assert r["si_n_clicks"] == sum(evs[i][2] == CLICKS for i in mine)
        if mine:
            assert r["si_pos_from_end"] == len(evs) - 1 - mine[-1]
            assert r["si_sec_since_last"] == evs[-1][1] - evs[mine[-1]][1]
        else:
            assert r["si_pos_from_end"] is None


def test_item_features_use_visible_window_only(world):
    items, vt, vtr = world["items"], world["val_test"], world["val_train"]
    # target-week counts == counts in the visible prefixes (labels / truncated events excluded)
    assert items["i_clicks_w"].sum() == vt.filter(pl.col("type") == CLICKS).height
    assert items["i_orders_w"].sum() == vt.filter(pl.col("type") == ORDERS).height
    # history counts are per-week averages of val_train
    assert items["i_carts_hist_wk"].sum() * 3 == pytest.approx(vtr.filter(pl.col("type") == CARTS).height)
    # no event later than the last visible timestamp can exist in the window
    _, test_full, _ = split_train_test(world["df"], 7)
    assert test_full.height > vt.height  # there IS hidden future data the features must not see


def test_covis_features_brute_force(world):
    f = world["feats"][ORDERS]
    m = world["norm"]["m1_carts_orders"]
    nb = defaultdict(dict)
    for x, y, wn in m.iter_rows():
        nb[x][y] = wn
    by_s = defaultdict(list)
    for s, a, _, _ in world["val_test"].iter_rows():
        by_s[s].append(a)
    for r in f.sample(300, seed=2).iter_rows(named=True):
        seq = by_s[r["session"]]
        uniq = list(dict.fromkeys(seq))
        ws = [nb[x][r["aid"]] for x in uniq if r["aid"] in nb.get(x, {})]
        assert r["m1_sum"] == pytest.approx(sum(ws), rel=1e-4)
        assert (r["m1_max"] is None) if not ws else r["m1_max"] == pytest.approx(max(ws), rel=1e-4)
        assert r["m1_last"] == pytest.approx(nb.get(seq[-1], {}).get(r["aid"], 0.0), rel=1e-4)


def test_labels_and_sampling(world):
    for t in (CLICKS, CARTS, ORDERS):
        f = world["feats"][t]
        lab = world["labels"].filter(pl.col("type") == t)
        hits = f.join(lab, on=["session", "aid"]).height
        assert f["label"].sum() == hits
        s = sample_training_rows(f, t)
        assert s["label"].sum() == (f.filter(pl.col("label").max().over("session") == 1)
                                    .filter(pl.col("label") == 1)
                                    .pipe(lambda d: d if t != CLICKS else d.join(s.select("session").unique(), on="session"))
                                    .height)
        assert s.group_by("session").agg(pl.col("label").max())["label"].min() == 1
        neg_kept = s.filter(pl.col("label") == 0).height
        neg_all = f.join(s.select("session").unique(), on="session").filter(pl.col("label") == 0).height
        if neg_all > 500:
            from otto.config import NEG_SAMPLE
            assert neg_kept / neg_all == pytest.approx(NEG_SAMPLE[t], abs=0.05)
