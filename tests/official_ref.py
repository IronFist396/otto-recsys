"""Pure-Python reference ports of otto-de/recsys-dataset (src/labels.py, src/testset.py,
src/evaluate.py), with beartype/tqdm/IO removed. Used only to test our vectorised versions.

Original code: Copyright (c) 2022 Otto (GmbH & Co KG), MIT License.
"""

from copy import deepcopy


def ground_truth(events):
    prev_labels = {"clicks": None, "carts": set(), "orders": set()}
    for event in reversed(events):
        event["labels"] = {}
        for label in ["clicks", "carts", "orders"]:
            if prev_labels[label]:
                if label != "clicks":
                    event["labels"][label] = prev_labels[label].copy()
                else:
                    event["labels"][label] = prev_labels[label]
        if event["type"] == "clicks":
            prev_labels["clicks"] = event["aid"]
        if event["type"] == "carts":
            prev_labels["carts"].add(event["aid"])
        elif event["type"] == "orders":
            prev_labels["orders"].add(event["aid"])
    return events[:-1]


def split_events(events, split_idx):
    test_events = ground_truth(deepcopy(events))
    test_events = test_events[:split_idx]
    labels = test_events[-1]["labels"]
    for event in test_events:
        del event["labels"]
    return test_events, labels


def train_test_split(sessions, max_ts, split_seconds):
    """sessions: list of {'session', 'events'}; returns (train, test) after the official filters."""
    split_ts = max_ts - split_seconds
    train, test, train_items = [], [], set()
    for s in sessions:
        s = deepcopy(s)
        if s["events"][0]["ts"] > split_ts:
            test.append(s)
        else:
            s["events"] = [e for e in s["events"] if e["ts"] < split_ts]
            if len(s["events"]) >= 2:
                train_items.update(e["aid"] for e in s["events"])
                train.append(s)
    filtered = []
    for s in test:
        s["events"] = [e for e in s["events"] if e["aid"] in train_items]
        if len(s["events"]) >= 2:
            filtered.append(s)
    return train, filtered


def evaluate_session(labels, prediction, k):
    if "clicks" in labels and labels["clicks"] and "clicks" in prediction and prediction["clicks"]:
        clicks_hit = float(labels["clicks"] in prediction["clicks"][:k])
    else:
        clicks_hit = None
    if "carts" in labels and labels["carts"] and "carts" in prediction and prediction["carts"]:
        cart_hits = len(set(prediction["carts"][:k]).intersection(labels["carts"]))
    else:
        cart_hits = None
    if "orders" in labels and labels["orders"] and "orders" in prediction and prediction["orders"]:
        order_hits = len(set(prediction["orders"][:k]).intersection(labels["orders"]))
    else:
        order_hits = None
    return {"clicks": clicks_hit, "carts": cart_hits, "orders": order_hits}


def get_scores(labels, predictions, k=20, weights=None):
    weights = weights or {"clicks": 0.10, "carts": 0.30, "orders": 0.60}
    n = {"clicks": 0, "carts": 0, "orders": 0}
    for ev in labels.values():
        if ev.get("clicks"):
            n["clicks"] += 1
        if ev.get("carts"):
            n["carts"] += min(len(ev["carts"]), k)
        if ev.get("orders"):
            n["orders"] += min(len(ev["orders"]), k)
    hits = {"clicks": 0, "carts": 0, "orders": 0}
    for sid, lab in labels.items():
        if sid in predictions:
            r = evaluate_session(lab, predictions[sid], k)
        else:
            r = {kk: 0.0 if v else None for kk, v in lab.items()}
        for t in hits:
            if r.get(t):
                hits[t] += r[t]
    rec = {t: hits[t] / n[t] for t in hits}
    rec["total"] = sum(rec[t] * weights[t] for t in weights)
    return rec
