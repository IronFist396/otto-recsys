"""Co-visitation matrices vs. a brute-force pure-Python implementation of the same spec."""

from collections import defaultdict

import polars as pl
import pytest

from conftest import random_sessions, sessions_to_df
from otto.config import TYPE_WEIGHTS
from otto.covisit import MATRICES, build_matrix, top_k


def _sessions(df):
    out = defaultdict(list)
    for s, a, ts, t in df.iter_rows():
        out[s].append((a, ts, t))
    return out


def brute_force(spec, df):
    ts_min, ts_max = df["ts"].min(), df["ts"].max()
    w = defaultdict(float)
    for evs in _sessions(df).values():
        if spec.kind == "next":
            seq = [e for i, e in enumerate(evs) if i == 0 or e[0] != evs[i - 1][0]][-30:]
            best = {}
            for i, (x, _, _) in enumerate(seq):
                for s in range(1, spec.steps + 1):
                    if i + s < len(seq) and seq[i + s][0] != x:
                        key = (x, seq[i + s][0])
                        best[key] = max(best.get(key, 0.0), 1.0 / s)
            for key, v in best.items():
                w[key] += v
            continue
        base = [e for e in evs if spec.base_types is None or e[2] in spec.base_types][-30:]
        seen_type, seen_time, seen_one = set(), {}, set()
        for x, tx, typx in base:
            if spec.left_types and typx not in spec.left_types:
                continue
            for y, ty, typy in base:
                if spec.right_types and typy not in spec.right_types:
                    continue
                dt = ty - tx
                ok = (0 <= dt < spec.window) if spec.directional else (abs(dt) < spec.window)
                if x == y or not ok:
                    continue
                if spec.weight == "type":
                    seen_type.add((x, y, typy))
                elif spec.weight == "time":
                    seen_time[(x, y)] = max(seen_time.get((x, y), -1), tx)
                else:
                    seen_one.add((x, y))
        for x, y, typy in seen_type:
            w[(x, y)] += TYPE_WEIGHTS[typy]
        for (x, y), tx in seen_time.items():
            w[(x, y)] += 1 + 3 * (tx - ts_min) / (ts_max - ts_min)
        for key in seen_one:
            w[key] += 1.0
    return w


@pytest.mark.parametrize("name", list(MATRICES))
def test_matrix_matches_brute_force(name):
    spec = MATRICES[name]
    # long sessions (> 30 events) exercise the last-30 cap; tiny max_pairs exercises chunking
    sessions = random_sessions(n_sessions=150, n_items=25, horizon=20 * 86400, seed=5, revisit=0.3, max_len=70)
    df = sessions_to_df(sessions)
    df = pl.concat([df, df.with_columns(pl.col("session") + 1000, pl.col("ts") + 3600)])  # repeat-heavy
    got = build_matrix(spec, df, k=10_000, max_pairs=500, combine_rows=300, verbose=False)
    ref = brute_force(spec, df)

    got_map = {(x, y): w for x, y, w, _ in got.iter_rows()}
    assert set(got_map) == set(ref)
    for key, v in ref.items():
        assert got_map[key] == pytest.approx(v, rel=1e-4)
    assert got.filter(pl.col("aid_x") == pl.col("aid_y")).height == 0
    assert dict(got.schema) == {"aid_x": pl.Int32, "aid_y": pl.Int32, "w": pl.Float32, "rank": pl.UInt8}


def test_top_k_and_tie_break():
    agg = pl.DataFrame({"aid_x": [1, 1, 1, 1, 2], "aid_y": [9, 8, 7, 6, 5], "w": [1.0, 3.0, 3.0, 0.5, 2.0]})
    out = top_k(agg, 2)
    assert out.filter(pl.col("aid_x") == 1)["aid_y"].to_list() == [7, 8]  # tie on 3.0 -> smaller aid first
    assert out.filter(pl.col("aid_x") == 1)["rank"].to_list() == [0, 1]
    assert out.filter(pl.col("aid_x") == 2).height == 1


def test_k_cap():
    df = sessions_to_df(random_sessions(n_sessions=300, n_items=40, seed=8, revisit=0.2))
    got = build_matrix(MATRICES["m1_carts_orders"], df, k=5, verbose=False)
    assert got.group_by("aid_x").len()["len"].max() <= 5
