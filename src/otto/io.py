"""Finding inputs on Kaggle, loading events and normalising dtypes.

Canonical event frame: session int32, aid int32, ts int32 (SECONDS), type uint8
(0=clicks, 1=carts, 2=orders), with rows in original order (by session, then time).
"""

from __future__ import annotations

import io
import os
import shutil
from pathlib import Path

import polars as pl

from .config import TYPE_IDS

KAGGLE_INPUT = Path("/kaggle/input")
EVENT_COLS = ["session", "aid", "ts", "type"]
EVENT_SCHEMA = {"session": pl.Int32, "aid": pl.Int32, "ts": pl.Int32, "type": pl.UInt8}
_MS_THRESHOLD = 10**11  # unix seconds are ~1.6e9; milliseconds are ~1.6e12


def find_files(root: Path, name: str) -> list[Path]:
    """Recursive search that follows symlinks (Kaggle mounts inputs as links; Path.rglob
    does not follow them on Python 3.13+)."""
    hits = []
    for dirpath, _, files in os.walk(root, followlinks=True):
        if name in files:
            hits.append(Path(dirpath) / name)
    return sorted(hits)


def show_input_tree(root: Path = KAGGLE_INPUT, max_depth: int = 5) -> None:
    base = str(root).count(os.sep)
    for dirpath, _, files in os.walk(root, followlinks=True):
        if dirpath.count(os.sep) - base <= max_depth:
            print(dirpath, "|", sorted(files)[:8])


def find_raw_data(root: Path = KAGGLE_INPUT) -> tuple[str, Path, Path]:
    """Locate exactly one (train, test) pair under `root`: Parquet preferred, else JSONL.

    Returns (format, train_path, test_path).
    """
    for fmt in ("parquet", "jsonl"):
        trains = find_files(root, f"train.{fmt}")
        if not trains:
            continue
        if len(trains) > 1:
            raise RuntimeError(
                f"Found several train.{fmt} files, attach only one data source:\n"
                + "\n".join(map(str, trains))
            )
        if any(trains[0].parent.glob("test_labels.*")):
            raise RuntimeError(
                f"{trains[0].parent} looks like a pre-split LOCAL VALIDATION dataset (has test_labels). "
                "Attach the full data instead: 'radek1/otto-full-optimized-memory-footprint' "
                "or the competition data 'otto-recommender-system'."
            )
        test = trains[0].with_name(f"test.{fmt}")
        if not test.exists():
            raise FileNotFoundError(f"{test} missing next to {trains[0]}")
        return fmt, trains[0], test
    raise FileNotFoundError(
        f"No train.parquet / train.jsonl under {root}. Attach "
        "'radek1/otto-full-optimized-memory-footprint' or the competition data."
    )


def normalize_events(df: pl.DataFrame) -> pl.DataFrame:
    """Cast to the canonical schema; convert string types and millisecond timestamps."""
    missing = set(EVENT_COLS) - set(df.columns)
    if missing:
        raise ValueError(f"missing columns {missing}; got {df.columns}")
    if df.schema["type"] == pl.String:
        df = df.with_columns(pl.col("type").replace_strict(TYPE_IDS, return_dtype=pl.UInt8))
    if df["ts"].max() > _MS_THRESHOLD:
        df = df.with_columns(pl.col("ts") // 1000)
    df = df.select([pl.col(c).cast(t, strict=True) for c, t in EVENT_SCHEMA.items()])
    return df


def load_events(path: Path) -> pl.DataFrame:
    return normalize_events(pl.read_parquet(path))


def _parse_jsonl_chunk(buf: bytes) -> pl.DataFrame:
    schema = {
        "session": pl.Int32,
        "events": pl.List(pl.Struct({"aid": pl.Int32, "ts": pl.Int64, "type": pl.String})),
    }
    df = pl.read_ndjson(io.BytesIO(buf), schema=schema)
    return normalize_events(df.explode("events").unnest("events"))


def jsonl_to_parquet(src: Path, dst: Path, chunk_lines: int = 250_000) -> Path:
    """Convert the competition's session-per-line JSONL to a flat Parquet file in chunks.

    Peak memory stays around one chunk; the full train file (~11 GB) takes ~15-30 min.
    """
    dst = Path(dst)
    parts_dir = dst.parent / f"_{dst.stem}_parts"
    shutil.rmtree(parts_dir, ignore_errors=True)
    parts_dir.mkdir(parents=True)
    lines: list[bytes] = []
    n_part = 0

    def flush():
        nonlocal lines, n_part
        if lines:
            _parse_jsonl_chunk(b"".join(lines)).write_parquet(parts_dir / f"{n_part:05d}.parquet")
            n_part += 1
            lines = []

    with open(src, "rb") as f:
        for line in f:
            lines.append(line)
            if len(lines) >= chunk_lines:
                flush()
    flush()
    # Concatenate in part order so row order (session, time) is preserved.
    parts = sorted(parts_dir.glob("*.parquet"))
    pl.concat([pl.read_parquet(p) for p in parts]).write_parquet(dst, compression="zstd")
    shutil.rmtree(parts_dir)
    return dst


def write_parquet(df: pl.DataFrame, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(path, compression="zstd")
    print(f"[write] {path} rows={df.height:,} size={path.stat().st_size / 1e6:.1f} MB")
    return path
