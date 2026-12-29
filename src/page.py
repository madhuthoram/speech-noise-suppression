"""The page with sound before and after: docs/index.html. python -m src.page

The recordings are chosen by a rule, not by ear (see `choose`)."""
import csv
import html
import json
import wave
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import data, dsp
from .export2 import Live
from .final_eval import _stream

DOCS = Path("docs")
VERSIONS = [("noisy", "Noisy"), ("first", "First model"), ("second", "Second model"), ("clean", "Studio recording")]
LEVELS = [(-10, 2.5, "Very loud noise"), (2.5, 7.5, "Loud noise"), (7.5, 12.5, "Some noise"), (12.5, 30, "Little noise")]


def choose(rows, shortest=2.0, seconds=None):
    """For each noise level the recording whose gain over the first model is the middle one of its group, the two speakers in turn.
    Then the recording where the second model loses most against the first one. Only recordings of at least 2 seconds."""
    gain = lambda r: float(r["final_0_int8_pesq"]) - float(r["first_pesq"])
    rows = [r for r in rows if seconds is None or seconds[r["id"]] >= shortest]
    out = []
    for k, (low, high, title) in enumerate(LEVELS):
        group = sorted((r for r in rows if low <= float(r["input_snr_db"]) < high and r["id"].startswith(("p232", "p257")[k % 2])), key=gain)
        out.append((title, group[len(group) // 2]))
    return out + [("The worst case for the second model", min(rows, key=gain))]


def save_wav(path, x):
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(dsp.SR)
        f.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


def picture(path, x):
    """Frequencies from 0 to 8 kHz (upwards) over time. Dark = loud."""
    level = 20 * np.log10(np.abs(dsp.stft(np.asarray(x, np.float32), 512)).T + 1e-6)
    plt.imsave(path, level[::-1], cmap="Blues", vmin=-75, vmax=5)


def main():
    rows = list(csv.DictReader(open("reports/v2/test_per_recording.csv")))
    result = json.loads(Path("reports/v2/results.json").read_text())["mean"]
    sound = {u: (c, x.astype(np.float32)) for u, c, x in data.utterances("test")}
    live = Live("checkpoints/v2/final_0_int8.onnx")
    (DOCS / "sound").mkdir(parents=True, exist_ok=True)
    cards = []
    for k, (title, r) in enumerate(choose(rows, seconds={u: len(c) / dsp.SR for u, (c, _) in sound.items()}), 1):
        clean, noisy = sound[r["id"]]
        versions = {"noisy": noisy, "first": _stream(noisy, "checkpoints/suppressor_int8.onnx"), "second": live.whole(noisy), "clean": clean}
        score = {"noisy": r["noisy_pesq"], "first": r["first_pesq"], "second": r["final_0_int8_pesq"]}
        buttons = []
        for name, label in VERSIONS:
            save_wav(DOCS / "sound" / f"{k}_{name}.wav", versions[name])
            picture(DOCS / "sound" / f"{k}_{name}.png", versions[name])
            note = f"PESQ {float(score[name]):.2f}" if name in score else "the goal"
            buttons.append(f'<button type="button" data-file="sound/{k}_{name}" aria-pressed="{str(name == "noisy").lower()}">{label}<small>{note}</small></button>')
        cards.append(f"""<section class="card" aria-label="{html.escape(title)}">
<h2>{html.escape(title)}</h2>
<p class="about">Recording {r['id']}, {len(clean) / dsp.SR:.1f} seconds, the voice is {float(r['input_snr_db']):.0f} dB louder than the noise</p>
<div class="versions" role="group" aria-label="Which version do you want to hear?">{''.join(buttons)}</div>
<div class="view"><img src="sound/{k}_noisy.png" alt="Picture of the sound: time from left to right, high tones at the top, dark means loud"><i></i></div>
<div class="bar"><button type="button" class="play">Play</button><span class="now">Noisy</span></div>
</section>""")
    page = Path(__file__).with_name("page.html").read_text()
    table = "".join(f"<tr><th scope=row>{name}</th><td>{result[m]['pesq']:.2f}</td><td>{result[m]['stoi']:.3f}</td><td>{result[m]['si_sdr']:.1f} dB</td></tr>"
                    for name, m in (("Noisy", "noisy"), ("Classic method (Wiener filter)", "wiener"), ("First model", "first"), ("Second model", "final_0_int8")))
    (DOCS / "index.html").write_text(page.replace("{{cards}}", "\n".join(cards)).replace("{{table}}", table))


if __name__ == "__main__":
    main()
