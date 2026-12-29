"""Compare the second model with the first one, live and frame by frame, with the exported INT8 files.

  python -m src.final_eval2 test 1 final_0 final_1 final_2       the final test, all 824 recordings (once, see reports/v2/PLAN.md)
  python -m src.final_eval2 valid 10 try_long                    a rehearsal on every 10th validation recording

The first name is the main result. The others are the same training with another random start."""
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import data, dsp
from .final_eval import _stream, paired_ci
from .metrics import evaluate

KEYS = ["pesq", "stoi", "si_sdr"]
BANDS = [(-10, 2.5), (2.5, 7.5), (7.5, 12.5), (12.5, 30)]
_live = {}


def live(path, noisy):
    from .export2 import Live
    if path not in _live:
        _live[path] = Live(path)
    return _live[path].whole(noisy)


def job(args):
    uid, clean, noisy, wiener, files = args
    noisy = noisy.astype(np.float32)
    outs = {"noisy": noisy, "wiener": dsp.wiener(noisy, **wiener), "first": _stream(noisy, "checkpoints/suppressor_int8.onnx"),
            **{name: live(path, noisy) for name, path in files.items()}}
    row = {"id": uid, "input_snr_db": float(10 * np.log10(np.sum(clean ** 2) / np.sum((noisy - clean) ** 2)))}
    return row | {f"{m}_{k}": v for m, y in outs.items() for k, v in evaluate(clean, y).items()}


def summary(rows, names):
    col = lambda m, k: [r[f"{m}_{k}"] for r in rows]
    against = lambda a, b: {k: paired_ci(col(a, k), col(b, k)) for k in KEYS}
    main = f"{names[0]}_int8"
    methods = ["noisy", "wiener", "first", *(f"{n}_int8" for n in names), f"{names[0]}_fp32"]
    out = {"recordings": len(rows), "main": main, "mean": {m: {k: float(np.mean(col(m, k))) for k in KEYS} for m in methods},
           "main_against": {m: against(main, m) for m in ("noisy", "wiener", "first", f"{names[0]}_fp32")},
           "main_better_than_first": {k: float(np.mean(np.array(col(main, k)) > np.array(col("first", k)))) for k in KEYS}, "pesq_by_input_snr": []}
    for low, high in BANDS:
        some = [r for r in rows if low <= r["input_snr_db"] < high]
        if some:
            out["pesq_by_input_snr"].append({"band": f"{low} to {high} dB", "recordings": len(some), **{m: float(np.mean([r[f"{m}_pesq"] for r in some])) for m in methods}})
    voices = sorted({r["id"].split("_")[0] for r in rows})
    out["pesq_by_speaker"] = {v: {m: float(np.mean([r[f"{m}_pesq"] for r in rows if r["id"].startswith(v)])) for m in methods} for v in voices}
    return out


def main(split, every, *names, folder="checkpoints/v2", report="reports/v2"):
    files = {f"{n}_{kind}": f"{folder}/{n}_{kind}.onnx" for n in names for kind in (("int8", "fp32") if n == names[0] else ("int8",))}
    missing = [f for f in files.values() if not Path(f).exists()]
    assert not missing, f"export these first: {missing}"
    best = json.loads(Path("reports/wiener_tuning.json").read_text())["best"]
    wiener = {k: best[k] for k in ("dd_alpha", "gain_floor")}
    todo = [(u, c, x, wiener, files) for u, c, x in list(data.utterances(split))[::int(every)]]
    with ProcessPoolExecutor(8 if split == "test" else 3) as pool:
        rows = list(pool.map(job, todo, chunksize=4))
    out = summary(rows, names)
    if split == "test" and int(every) == 1:
        with open("reports/test_per_utterance.csv") as f:        # the first version's published scores must come out again
            old = {r["id"]: float(r["gru_int8_onnx_pesq"]) for r in csv.DictReader(f)}
        out["first_version_differs_from_published_by"] = max(abs(old[r["id"]] - r["first_pesq"]) for r in rows)
        with open(f"{report}/test_per_recording.csv", "w", newline="") as f:
            w = csv.DictWriter(f, rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        Path(f"{report}/results.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
