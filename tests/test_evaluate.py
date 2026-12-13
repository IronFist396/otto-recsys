import math
import random

import polars as pl
import pytest

from otto.evaluate import evaluate, to_official_label_dicts
from official_ref import get_scores

C, CA, O = 0, 1, 2


def P(rows):
    return pl.DataFrame(rows, schema={"session": pl.Int32, "type": pl.UInt8, "aids": pl.List(pl.Int32)}, orient="row")


def L(rows):
    return pl.DataFrame(rows, schema={"session": pl.Int32, "type": pl.UInt8, "aid": pl.Int32}, orient="row")


def test_hand_computed():
    labels = L([(1, C, 5), (1, CA, 7), (1, CA, 8), (1, O, 9), (2, C, 3), (2, O, 4)])
    preds = P([
        (1, C, [5, 1]), (1, CA, [8, 8, 2]), (1, O, [1]),
        (2, C, [1, 2]), (2, O, [4]),
    ])
    s = evaluate(preds, labels)
    assert s["clicks"] == pytest.approx(1 / 2)
    assert s["carts"] == pytest.approx(1 / 2)  # duplicate 8 counts once
    assert s["orders"] == pytest.approx(1 / 2)
    assert s["total"] == pytest.approx(0.1 * 0.5 + 0.3 * 0.5 + 0.6 * 0.5)


def test_truncation_to_20_and_denominator_cap():
    gt = list(range(100, 130))  # 30 carts -> denominator 20
    labels = L([(1, CA, a) for a in gt] + [(1, C, 999), (1, O, 1)])
    preds = P([(1, CA, list(range(80, 100)) + gt)])  # true items only after position 20
    s = evaluate(preds, labels)
    assert s["carts"] == 0.0
    preds = P([(1, CA, gt)])
    assert evaluate(preds, labels)["carts"] == pytest.approx(20 / 20)


def test_missing_type_has_nan():
    s = evaluate(P([(1, C, [1])]), L([(1, C, 1)]))
    assert s["clicks"] == 1.0 and math.isnan(s["carts"])


@pytest.mark.parametrize("seed", range(5))
def test_matches_official_on_random(seed):
    rnd = random.Random(seed)
    lab_rows, pred_rows = [], []
    for s in range(300):
        if rnd.random() < 0.9:
            lab_rows.append((s, C, rnd.randrange(0, 40)))  # includes aid 0 quirk
        for t in (CA, O):
            if rnd.random() < 0.5:
                for a in rnd.sample(range(40), rnd.randint(1, 25)):
                    lab_rows.append((s, t, a))
        for t in (C, CA, O):
            if rnd.random() < 0.85:  # some sessions/types have no prediction
                pred_rows.append((s, t, [rnd.randrange(40) for _ in range(rnd.randint(0, 30))]))
    labels, preds = L(lab_rows), P(pred_rows)

    names = {C: "clicks", CA: "carts", O: "orders"}
    off_preds = {}
    for s, t, aids in preds.iter_rows():
        off_preds.setdefault(s, {})[names[t]] = aids
    ref = get_scores(to_official_label_dicts(labels), off_preds)
    ours = evaluate(preds, labels)
    for k in ("clicks", "carts", "orders", "total"):
        assert ours[k] == pytest.approx(ref[k], abs=1e-12)
