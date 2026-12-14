"""R0 rules vs. a direct port of Chris Deotte's suggest_clicks / suggest_buys (pandas/Counter code)."""

import itertools
from collections import Counter

import numpy as np
import polars as pl

from conftest import random_sessions, sessions_to_df
from otto.baselines import popular_items
from otto.covisit import MATRICES, build_matrix
from otto.rules import rules_predict

TW = {0: 1, 1: 6, 2: 3}


def _lists(m, k):
    out = {}
    for x, y, _, r in m.sort("aid_x", "rank").iter_rows():
        if r < k:
            out.setdefault(x, []).append(y)
    return out


def suggest_clicks(aids, types, top_20_clicks, top_clicks):
    unique_aids = list(dict.fromkeys(aids[::-1]))
    if len(unique_aids) >= 20:
        weights = np.logspace(0.1, 1, len(aids), base=2, endpoint=True) - 1
        c = Counter()
        for aid, w, t in zip(aids, weights, types):
            c[aid] += w * TW[t]
        return [k for k, v in c.most_common(20)]
    aids2 = list(itertools.chain(*[top_20_clicks[a] for a in unique_aids if a in top_20_clicks]))
    top_aids2 = [a2 for a2, cnt in Counter(aids2).most_common(20) if a2 not in unique_aids]
    result = unique_aids + top_aids2[: 20 - len(unique_aids)]
    return result + list(top_clicks)[: 20 - len(result)]


def suggest_buys(aids, types, top_20_buys, top_20_buy2buy, top_orders):
    unique_aids = list(dict.fromkeys(aids[::-1]))
    buys = [a for a, t in zip(aids, types) if t in (1, 2)]
    unique_buys = list(dict.fromkeys(buys[::-1]))
    if len(unique_aids) >= 20:
        weights = np.logspace(0.5, 1, len(aids), base=2, endpoint=True) - 1
        c = Counter()
        for aid, w, t in zip(aids, weights, types):
            c[aid] += w * TW[t]
        aids3 = list(itertools.chain(*[top_20_buy2buy[a] for a in unique_buys if a in top_20_buy2buy]))
        for a in aids3:
            c[a] += 0.1
        return [k for k, v in c.most_common(20)]
    aids2 = list(itertools.chain(*[top_20_buys[a] for a in unique_aids if a in top_20_buys]))
    aids3 = list(itertools.chain(*[top_20_buy2buy[a] for a in unique_buys if a in top_20_buy2buy]))
    top_aids2 = [a2 for a2, cnt in Counter(aids2 + aids3).most_common(20) if a2 not in unique_aids]
    result = unique_aids + top_aids2[: 20 - len(unique_aids)]
    return result + list(top_orders)[: 20 - len(result)]


def _dedupe_keep_order(xs):
    return list(dict.fromkeys(xs))


def test_rules_match_chris_port():
    # long sessions (up to 60 events over 40 items) exercise both branches
    df = sessions_to_df(random_sessions(n_sessions=600, n_items=40, seed=21, revisit=0.3, max_len=60))
    m1 = build_matrix(MATRICES["m1_carts_orders"], df, verbose=False)
    m2 = build_matrix(MATRICES["m2_buy2buy"], df, verbose=False)
    m3 = build_matrix(MATRICES["m3_clicks_time"], df, verbose=False)
    ours = {(s, t): a for s, t, a in rules_predict(df, m1, m2, m3).iter_rows()}

    top_clicks, top_orders = popular_items(df, 0, 20), popular_items(df, 2, 20)
    l1, l2, l3 = _lists(m1, 15), _lists(m2, 15), _lists(m3, 20)
    n_long = 0
    for s, g in df.group_by("session", maintain_order=True):
        aids, types = g["aid"].to_list(), g["type"].to_list()
        n_long += len(set(aids)) >= 20
        # the original can return duplicates when popular fill repeats an aid; ours de-duplicates
        exp_c = _dedupe_keep_order(suggest_clicks(aids, types, l3, top_clicks))
        exp_b = _dedupe_keep_order(suggest_buys(aids, types, l1, l2, top_orders))
        assert ours[(s[0], 0)][: len(exp_c)] == exp_c, (s, "clicks")
        assert ours[(s[0], 1)][: len(exp_b)] == exp_b, (s, "buys")
        assert ours[(s[0], 2)] == ours[(s[0], 1)]
    assert n_long > 20  # both branches were exercised
