"""Score every method on the 824 test utterances (speakers never seen in training or tuning).

python -m src.final_eval [limit]"""
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import data, dsp
from .metrics import evaluate

METHODS = ["noisy", "wiener", "gru_fp32_onnx", "gru_int8_onnx"]
_cache = {}


def _stream(noisy, path):
    """Frame-by-frame, as a device would run it: 10 ms in, gains out, state carried."""
    from .export import session
    if path not in _cache:
        _cache[path] = session(path)
    s = _cache[path]
    X = dsp.stft(noisy)
    mag = np.abs(X).astype(np.float32)
    st = np.zeros((2, 1, 256), np.float32)
    gains = np.empty_like(mag)
    for t in range(len(mag)):
        g, st = s.run(None, {"mag": mag[t:t + 1], "state": st})
        gains[t] = g[0]
    return dsp.istft(X * gains, len(noisy))


def _job(args):
    uid, clean, noisy, wiener_kw = args
    noisy = noisy.astype(np.float32)
    outs = {"noisy": noisy, "wiener": dsp.wiener(noisy, **wiener_kw),
            "gru_fp32_onnx": _stream(noisy, "checkpoints/suppressor_fp32.onnx"),
            "gru_int8_onnx": _stream(noisy, "checkpoints/suppressor_int8.onnx")}
    row = {"id": uid, "input_snr_db": float(10 * np.log10(np.sum(clean ** 2) / np.sum((noisy - clean) ** 2)))}
    for m, y in outs.items():
        for k, v in evaluate(clean, y).items():
            row[f"{m}_{k}"] = v
    return row


def paired_ci(a, b, n=2000, seed=0):
    """Mean of a - b with a 95% bootstrap interval over utterances."""
    d = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return [float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


def main(limit=None):
    best = json.loads(Path("reports/wiener_tuning.json").read_text())["best"]
    kw = {"dd_alpha": best["dd_alpha"], "gain_floor": best["gain_floor"]}
    jobs = [(u, c, n, kw) for u, c, n in list(data.utterances("test"))[:limit]]
    with ProcessPoolExecutor(8) as ex:
        rows = list(ex.map(_job, jobs, chunksize=4))
    keys = ["pesq", "stoi", "si_sdr"]
    col = lambda m, k: [r[f"{m}_{k}"] for r in rows]
    res = {"n_utterances": len(rows), "wiener_params": kw,
           "mean": {m: {k: float(np.mean(col(m, k))) for k in keys} for m in METHODS},
           "diff_vs_noisy": {m: {k: paired_ci(col(m, k), col("noisy", k)) for k in keys} for m in METHODS[1:]},
           "gru_int8_vs_wiener": {k: paired_ci(col("gru_int8_onnx", k), col("wiener", k)) for k in keys},
           "int8_vs_fp32": {k: paired_ci(col("gru_int8_onnx", k), col("gru_fp32_onnx", k)) for k in keys}}
    bands = [(-10, 2.5), (2.5, 7.5), (7.5, 12.5), (12.5, 30)]
    res["pesq_by_input_snr"] = []
    for lo, hi in bands:
        sel = [r for r in rows if lo <= r["input_snr_db"] < hi]
        res["pesq_by_input_snr"].append({"band": f"{lo} to {hi} dB", "n": len(sel),
                                         **{m: float(np.mean([r[f"{m}_pesq"] for r in sel])) for m in METHODS}})
    if limit is None:
        with open("reports/test_per_utterance.csv", "w", newline="") as f:
            w = csv.DictWriter(f, rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        Path("reports/results.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
