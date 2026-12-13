import random

import polars as pl
import pytest

from otto.config import TYPE_NAMES

TYPES = list(TYPE_NAMES.values())


def random_sessions(n_sessions=400, n_items=60, t0=1_000_000, horizon=30 * 86400, seed=0, revisit=0.0, max_len=25):
    """Synthetic OTTO-like sessions in the official JSON structure (ts in seconds).

    `revisit` = probability an event re-uses an aid already seen in the session.
    """
    rnd = random.Random(seed)
    sessions = []
    for sid in range(n_sessions):
        start = t0 + rnd.randrange(horizon)
        ts = start
        events = []
        for _ in range(rnd.randint(1, max_len)):
            ts += rnd.randrange(0, 4 * 3600)
            aid = rnd.choice(events)["aid"] if events and rnd.random() < revisit else rnd.randrange(n_items)
            events.append({"aid": aid, "ts": ts, "type": rnd.choices(TYPES, [0.8, 0.15, 0.05])[0]})
        sessions.append({"session": sid, "events": events})
    return sessions


def sessions_to_df(sessions) -> pl.DataFrame:
    rows = [
        (s["session"], e["aid"], e["ts"], e["type"]) for s in sessions for e in s["events"]
    ]
    df = pl.DataFrame(rows, schema=["session", "aid", "ts", "type"], orient="row")
    from otto.io import normalize_events

    return normalize_events(df)


@pytest.fixture
def toy_sessions():
    return random_sessions()
