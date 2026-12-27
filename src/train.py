"""Train the suppressor. python -m src.train [epochs]

Loss: mean squared error between power-compressed (^0.3) enhanced and clean magnitudes,
which weights quiet speech detail more than plain magnitude error would.
The checkpoint with the lowest validation loss is kept."""
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import data
from .model import Suppressor, frames_torch

SEED, BATCH, CROP = 0, 32, 32000
STEPS = int(__import__('os').environ.get('STEPS', 400))
CKPT = Path("checkpoints")


def batches(clean, noisy, off, rng, n):
    lengths = np.diff(off)
    p = lengths / lengths.sum()
    for _ in range(n):
        c = np.zeros((BATCH, CROP), np.float32)
        x = np.zeros((BATCH, CROP), np.float32)
        for b, k in enumerate(rng.choice(len(lengths), BATCH, p=p)):
            L = lengths[k]
            s = off[k] + (rng.integers(0, L - CROP + 1) if L > CROP else 0)
            m = min(L, CROP)
            c[b, :m] = clean[s:s + m] / 32768
            x[b, :m] = noisy[s:s + m] / 32768
        yield torch.from_numpy(c), torch.from_numpy(x)


def loss_fn(model, c, x):
    mag_x, mag_c = frames_torch(x).abs(), frames_torch(c).abs()
    g, _ = model(mag_x)
    return ((g * mag_x + 1e-8) ** 0.3 - (mag_c + 1e-8) ** 0.3).pow(2).mean()


def main(epochs=30):
    torch.manual_seed(SEED)
    torch.set_num_threads(8)
    rng = np.random.default_rng(SEED)
    tr, va = data.load("train"), data.load("valid")
    sample = np.concatenate([tr[1][tr[2][k]:tr[2][k + 1]] for k in rng.choice(len(tr[3]), 500, replace=False)]) / 32768
    logp = torch.log(frames_torch(torch.from_numpy(sample.astype(np.float32))[None]).abs()[0] ** 2 + 1e-10)
    model = Suppressor(mean=logp.mean(0), std=logp.std(0))
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=epochs * STEPS)
    val_set = list(batches(*va[:3], np.random.default_rng(123), 20))   # fixed validation crops
    CKPT.mkdir(exist_ok=True)
    best, log = float("inf"), []
    for ep in range(1, epochs + 1):
        t0, total = time.time(), 0.0
        model.train()
        for c, x in batches(*tr[:3], rng, STEPS):
            loss = loss_fn(model, c, x)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            sched.step()
            total += loss.item()
        model.eval()
        with torch.no_grad():
            val = float(np.mean([loss_fn(model, c, x).item() for c, x in val_set]))
        if val < best:
            best = val
            torch.save(model.state_dict(), CKPT / "best.pt")
        log.append({"epoch": ep, "train_loss": total / STEPS, "valid_loss": val, "seconds": time.time() - t0})
        print(log[-1], flush=True)
    with open("reports/train_log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, log[0].keys())
        w.writeheader()
        w.writerows(log)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 30)
