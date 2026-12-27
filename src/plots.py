"""README figures. python -m src.plots"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import data, dsp
from .final_eval import _stream

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#1f2328", "#59636e", "#e6e8eb"
FIG = Path("reports/figures")


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def pesq_by_snr(res):
    rows = res["pesq_by_input_snr"]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    style(ax)
    series = [("noisy", "Noisy input", BLUE), ("wiener", "Wiener filter", ORANGE),
              ("gru_int8_onnx", "GRU model (INT8)", AQUA)]
    for key, name, color in series:
        y = [r[key] for r in rows]
        ax.plot(x, y, color=color, linewidth=2, marker="o", markersize=7,
                markeredgecolor="white", markeredgewidth=2, label=name)
        ax.annotate(name, (x[-1], y[-1]), xytext=(10, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)
    names = ["below 2.5 dB", "2.5 to 7.5 dB", "7.5 to 12.5 dB", "above 12.5 dB"]
    ax.set_xticks(x, [f"{b}\n({r['n']} utterances)" for b, r in zip(names, rows)])
    ax.set_xlim(-0.3, len(rows) - 1 + 1.1)
    ax.set_xlabel("Input signal-to-noise ratio", color=MUTED, fontsize=9)
    ax.set_ylabel("PESQ (wideband, higher is better)", color=MUTED, fontsize=9)
    ax.set_title("Speech quality on 824 test utterances from unseen speakers",
                 loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "pesq_by_snr.png")


def spectrograms():
    # Not hand-picked: among utterances below 2.5 dB input SNR, the one whose PESQ gain
    # is closest to the median gain of that group.
    import pandas as pd
    df = pd.read_csv("reports/test_per_utterance.csv")
    low = df[df.input_snr_db < 2.5].copy()
    low["gain"] = low.gru_int8_onnx_pesq - low.noisy_pesq
    pick = low.iloc[(low.gain - low.gain.median()).abs().argmin()]["id"]
    uid, clean, noisy = next(u for u in data.utterances("test") if u[0] == pick)
    noisy = noisy.astype(np.float32)
    kw = json.loads(Path("reports/results.json").read_text())["wiener_params"]
    panels = [("Noisy input", noisy), ("Wiener filter", dsp.wiener(noisy, **kw)),
              ("GRU model (INT8)", _stream(noisy, "checkpoints/suppressor_int8.onnx")),
              ("Clean reference", clean.astype(np.float32))]
    fig, axes = plt.subplots(len(panels), 1, figsize=(7, 7.5), dpi=150, sharex=True)
    for ax, (name, y) in zip(axes, panels):
        S = 20 * np.log10(np.abs(dsp.stft(y)).T + 1e-6)
        t = len(y) / dsp.SR
        ax.imshow(S, origin="lower", aspect="auto", cmap="Blues", vmin=-80, vmax=0,
                  extent=[0, t, 0, 8])
        ax.set_title(name, loc="left", fontsize=10, color=INK)
        ax.set_ylabel("kHz", color=MUTED, fontsize=9)
        ax.tick_params(colors=MUTED, labelsize=8)
    axes[-1].set_xlabel(f"Seconds (test utterance {uid})", color=MUTED, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "spectrograms.png")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    pesq_by_snr(json.loads(Path("reports/results.json").read_text()))
    spectrograms()


if __name__ == "__main__":
    main()
