import json

import polars as pl

from otto.io import EVENT_SCHEMA, find_raw_data, jsonl_to_parquet


def test_jsonl_to_parquet_roundtrip(tmp_path):
    sessions = [
        {"session": 0, "events": [{"aid": 5, "ts": 1659304800025, "type": "clicks"},
                                   {"aid": 6, "ts": 1659304904000, "type": "carts"}]},
        {"session": 1, "events": [{"aid": 7, "ts": 1659305000999, "type": "orders"}]},
        {"session": 2, "events": [{"aid": 8, "ts": 1659306000000, "type": "clicks"}]},
    ]
    src = tmp_path / "train.jsonl"
    src.write_text("\n".join(json.dumps(s) for s in sessions) + "\n")
    (tmp_path / "test.jsonl").write_text(src.read_text())

    out = pl.read_parquet(jsonl_to_parquet(src, tmp_path / "out.parquet", chunk_lines=2))
    assert dict(out.schema) == EVENT_SCHEMA
    assert out["session"].to_list() == [0, 0, 1, 2]
    assert out["ts"].to_list() == [1659304800, 1659304904, 1659305000, 1659306000]  # ms -> s
    assert out["type"].to_list() == [0, 1, 2, 0]

    fmt, train, test = find_raw_data(tmp_path)
    assert fmt == "jsonl" and train == src


def test_rejects_local_validation_dataset(tmp_path):
    for name in ("train.parquet", "test.parquet", "test_labels.parquet"):
        (tmp_path / name).write_bytes(b"")
    import pytest

    with pytest.raises(RuntimeError, match="LOCAL VALIDATION"):
        find_raw_data(tmp_path)
