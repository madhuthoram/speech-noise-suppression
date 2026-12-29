"""README figure of the second version. python -m src.plots2"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .plots import AQUA, BLUE, FIG, INK, MUTED, ORANGE, style


def main():
    rows = json.loads(Path("reports/v2/results.json").read_text())["pesq_by_input_snr"]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    style(ax)
    for key, name, color in (("noisy", "Noisy", MUTED), ("wiener", "Wiener filter", ORANGE), ("first", "First model", BLUE), ("final_0_int8", "Second model", AQUA)):
        y = [r[key] for r in rows]
        ax.plot(x, y, color=color, linewidth=2, marker="o", markersize=7, markeredgecolor="white", markeredgewidth=2, label=name)
        ax.annotate(f"{name} {y[-1]:.2f}", (x[-1], y[-1]), xytext=(10, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
    names = ["below 2.5 dB", "2.5 to 7.5 dB", "7.5 to 12.5 dB", "above 12.5 dB"]
    ax.set_xticks(x, [f"{n}\n({r['recordings']} recordings)" for n, r in zip(names, rows)])
    ax.set_xlim(-0.3, len(rows) - 1 + 1.1)
    ax.set_xlabel("How much louder the voice is than the noise", color=MUTED, fontsize=9)
    ax.set_ylabel("PESQ (higher is better)", color=MUTED, fontsize=9)
    ax.set_title("Sound quality on 824 test recordings, speakers never heard before", loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "pesq_by_noise_v2.png")


if __name__ == "__main__":
    main()
