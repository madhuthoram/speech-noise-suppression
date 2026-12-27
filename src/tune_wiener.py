"""Pick Wiener settings on the validation speakers only. python -m src.tune_wiener"""
import itertools
import json
from pathlib import Path

from . import dsp
from .evaluate import identity, score


def main():
    out = {"noisy_valid": score(identity, "valid")[0], "grid": []}
    for a, f in itertools.product((0.9, 0.95, 0.98), (0.1, 0.2, 0.3)):
        m = score(dsp.wiener, "valid", dd_alpha=a, gain_floor=f)[0]
        out["grid"].append({"dd_alpha": a, "gain_floor": f, **m})
        print(a, f, m, flush=True)
    out["best"] = max(out["grid"], key=lambda r: r["pesq"])
    Path("reports").mkdir(exist_ok=True)
    Path("reports/wiener_tuning.json").write_text(json.dumps(out, indent=2))
    print("noisy valid", out["noisy_valid"], "\nbest", out["best"])


if __name__ == "__main__":
    main()
