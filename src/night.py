"""Runs the whole training plan (reports/v2/PLAN.md) at night, on the charger, and decides by the written rules.

  python -m src.night 23:00 07:00       waits for 23:00, stops around 07:00. Start it again the next evening: it goes on where it was."""
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

from . import train2

REPORT = Path("reports/v2/choice.json")
LOCK = Path.home() / ".heavy-job"  # only one big job at a time on this computer
SHORT = {"long": {}, "short": {"size": 320}, "mixed": {"remix": 0.5}, "several": {"several": 1.0}}
UPDATES, FINAL_UPDATES = 5000, 28000


def on_charger():
    return "AC Power" in subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout


def scores(name):
    model = train2.load(train2.OUT / f"{name}.pt").to("mps")
    with ProcessPoolExecutor(4) as pool:
        return train2.validate(model, pool, every=1)


def choose(s):
    """The rules of PLAN.md. s: scores of the four short trainings."""
    def better(name):
        a, b = s[name], s["long"]
        return a["pesq"] - b["pesq"] >= 0.03 and a["stoi"] - b["stoi"] >= -0.002 and a["si_sdr"] - b["si_sdr"] >= -0.2
    choice = {} if s["long"]["pesq"] - s["short"]["pesq"] >= 0.05 else dict(SHORT["short"])
    for name in ("mixed", "several"):
        if better(name):
            choice |= SHORT[name]
    return choice


def plan(stop, updates=UPDATES, final_updates=FINAL_UPDATES):
    for name, change in SHORT.items():
        if not train2.main(f"try_{name}", stop, updates=updates, **change):
            return False
    if not REPORT.exists():
        s = {name: scores(f"try_{name}") for name in SHORT}
        REPORT.write_text(json.dumps({"scores": s, "choice": choose(s)}, indent=1))
    choice = json.loads(REPORT.read_text())["choice"]
    print("choice:", choice, flush=True)
    return all(train2.main(f"final_{seed}", stop, updates=final_updates, seed=seed, **choice) for seed in (0, 1, 2))


def main(begin, end):
    at = lambda text, day: datetime.combine(day, datetime.strptime(text, "%H:%M").time())
    now = datetime.now()
    start = at(begin, now.date())
    finish = at(end, now.date())
    finish += timedelta(days=finish <= start)
    if now >= finish:
        start, finish = start + timedelta(days=1), finish + timedelta(days=1)
    print(f"waiting for {start:%d %b %H:%M}, will stop around {finish:%d %b %H:%M}", flush=True)
    subprocess.Popen(["caffeinate", "-s", "-w", str(os.getpid())])  # no sleep on the charger, until this program ends
    while datetime.now() < start:
        time.sleep(20)
    said = False
    while not on_charger() or LOCK.exists():  # never on battery, never next to another big job
        if not said:
            print("waiting: no charger, or another big job is running", flush=True)
            said = True
        time.sleep(30)
        if datetime.now() >= finish:
            return print("the night is over, nothing was done", flush=True)
    LOCK.mkdir()
    (LOCK / "speech").write_text(f"speech-noise-suppression: training until about {finish:%H:%M}\n")
    try:
        done = plan(lambda: datetime.now() >= finish or not on_charger())
        print("ALL DONE" if done else "to be continued", flush=True)
    finally:
        (LOCK / "speech").unlink(missing_ok=True)
        LOCK.rmdir()


if __name__ == "__main__":
    main(*sys.argv[1:3])
