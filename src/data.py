"""Decode the parquet files once into int16 arrays, one concatenated buffer per split.

Validation = two training speakers held out entirely (p226, p287), so tuning never
touches the test speakers (p232, p257)."""
import glob
import io
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

DATA = Path("data")
VALID_SPEAKERS = {"p226", "p287"}


def _decode(b):
    x, sr = sf.read(io.BytesIO(b), dtype="int16")
    assert sr == 16000
    return x


def prepare():
    out = DATA / "prepared"
    if (out / "done").exists():
        return
    out.mkdir(exist_ok=True)
    rows = {"train": [], "valid": [], "test": []}
    for f in sorted(glob.glob(str(DATA / "*.parquet"))):
        for r in pq.read_table(f).to_pylist():
            split = "test" if "test" in f else ("valid" if r["id"].split("_")[0] in VALID_SPEAKERS else "train")
            rows[split].append((r["id"], _decode(r["clean"]["bytes"]), _decode(r["noisy"]["bytes"])))
    for split, items in rows.items():
        items.sort(key=lambda t: t[0])
        lengths = np.array([len(c) for _, c, _ in items])
        np.save(out / f"{split}_clean.npy", np.concatenate([c for _, c, _ in items]))
        np.save(out / f"{split}_noisy.npy", np.concatenate([n for _, _, n in items]))
        np.save(out / f"{split}_offsets.npy", np.concatenate([[0], np.cumsum(lengths)]))
        (out / f"{split}_ids.txt").write_text("\n".join(i for i, _, _ in items))
    (out / "done").touch()


def load(split):
    p = DATA / "prepared"
    clean = np.load(p / f"{split}_clean.npy", mmap_mode="r")
    noisy = np.load(p / f"{split}_noisy.npy", mmap_mode="r")
    off = np.load(p / f"{split}_offsets.npy")
    ids = (p / f"{split}_ids.txt").read_text().split("\n")
    return clean, noisy, off, ids


def utterances(split):
    clean, noisy, off, ids = load(split)
    for k, i in enumerate(ids):
        yield i, clean[off[k]:off[k + 1]] / 32768.0, noisy[off[k]:off[k + 1]] / 32768.0
