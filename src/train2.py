"""Train the second model. python -m src.train2 NAME [setting=value ...]

PESQ is never part of the training goal. It only picks the best moment, on a fixed part of the validation recordings."""
import copy
import json
import math
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from queue import Queue

import numpy as np
import torch

from . import data
from .metrics import evaluate
from .model2 import Denoiser, enhance, istft, stft

OUT = Path("checkpoints/v2")
DEFAULT = dict(size=512, c1=48, c2=36, hidden=32, bands=24, steps=2, blocks=3,        # the model
               batch=32, seconds=2.0, updates=20000, lr=2e-3, seed=0,      # the training
               remix=0.0, wave=0.2, several=0.0, check=1000, device="mps")


def batches(split, batch, crop, seed, numbers, remix):
    """Pairs (clean, noisy). `remix` = share of recordings that get the noise of another one, at a new loudness.
    Batch number i is always the same, so a training that was stopped can go on exactly where it was."""
    clean, noisy, off, _ = split
    lengths = np.diff(off)
    p = lengths / lengths.sum()

    def cut(k, rng):
        s = off[k] + (rng.integers(0, lengths[k] - crop + 1) if lengths[k] > crop else 0)
        m = min(int(lengths[k]), crop)
        c, x = np.zeros(crop, np.float32), np.zeros(crop, np.float32)
        c[:m], x[:m] = clean[s:s + m] / 32768, noisy[s:s + m] / 32768
        return c, x - c

    for i in numbers:
        rng = np.random.default_rng([seed, i])
        c, v = (np.stack(z) for z in zip(*[cut(k, rng) for k in rng.choice(len(lengths), batch, p=p)]))
        if remix:
            other = v[rng.permutation(batch)]
            for b in np.flatnonzero(rng.random(batch) < remix):
                snr = rng.uniform(-2, 18)
                v[b] = other[b] * np.sqrt(((c[b] ** 2).mean() + 1e-9) / ((other[b] ** 2).mean() + 1e-9)) / 10 ** (snr / 20)
        yield torch.from_numpy(c), torch.from_numpy(c + v)


def ahead(items, depth=8):
    """Prepares the next batches in a second thread while the graphics chip works."""
    q, end = Queue(depth), object()
    threading.Thread(target=lambda: ([q.put(i) for i in items], q.put(end)), daemon=True).start()
    while (i := q.get()) is not end:
        yield i


def squeeze(spec):
    """Loudness ^ 0.3 with the same phase: quiet parts of speech count too."""
    return spec * (spec.square().sum(-1, keepdim=True) + 1e-8) ** -0.35


def distance(a, b):
    """Difference of two spectra: 0.6 for the loudness, 0.4 for loudness and phase together."""
    a, b = squeeze(a), squeeze(b)
    size = lambda s: (s.square().sum(-1) + 1e-8).sqrt()
    return 0.6 * (size(a) - size(b)).square().mean() + 0.4 * (a - b).square().mean()


def loss_fn(model, clean, noisy, wave, several):
    spec, _ = model(stft(noisy, model.size), model.empty(len(noisy), noisy.device))
    out, target = istft(spec, clean.shape[-1]), stft(clean, model.size)
    # once on the spectrum itself, once on the spectrum of the finished sound
    loss = 0.5 * distance(spec, target) + 0.5 * distance(stft(out, model.size), target) + wave * (out - clean).abs().mean()
    for size in (256, 1024) if several else ():
        loss = loss + several * 0.5 * distance(stft(out, size), stft(clean, size)) * model.size / size
    return loss


def judge(job):
    return evaluate(*job)


def validate(model, pool, every=6):
    """Mean scores on every 6th validation recording, or on all of them."""
    model.eval()
    device = next(model.parameters()).device
    jobs = [(c, enhance(model, x, device)) for _, c, x in list(data.utterances("valid"))[::every]]
    rows = list(pool.map(judge, jobs, chunksize=4))
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def build(cfg):
    return Denoiser(**{k: cfg[k] for k in ("size", "c1", "c2", "hidden", "bands", "steps", "blocks")})


def load(path):
    saved = torch.load(path, map_location="cpu")
    model = build(saved["cfg"])
    model.load_state_dict(saved["model"])
    return model.eval()


def main(name, stop=lambda: False, **change):
    """Trains until the end, or until `stop()` says so. Started again, it goes on where it was. Returns True when finished."""
    cfg = DEFAULT | change
    torch.manual_seed(cfg["seed"])
    device = cfg["device"]
    model = build(cfg).to(device)
    smooth = copy.deepcopy(model).eval()  # running average of the weights; this is what is judged and kept
    OUT.mkdir(parents=True, exist_ok=True)
    opt = torch.optim.AdamW(model.parameters(), cfg["lr"], weight_decay=0.01, betas=(0.9, 0.98))
    warm, n = 500, cfg["updates"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / warm) * (0.005 + 0.995 * 0.5 * (1 + math.cos(math.pi * i / n))))
    best, log, done, spent, total = 0.0, [], 0, 0.0, torch.zeros((), device=device)
    place = OUT / f"{name}.unfinished"
    if place.exists():
        was = torch.load(place, map_location=device, weights_only=False)
        assert was["cfg"] == cfg, "the settings have changed since this training was stopped"
        for part, key in ((model, "model"), (smooth, "smooth"), (opt, "opt"), (sched, "sched")):
            part.load_state_dict(was[key])
        best, log, done, spent = was["best"], was["log"], was["done"], was["spent"]
    elif (OUT / f"{name}.json").exists() and json.loads((OUT / f"{name}.json").read_text())["log"][-1]["update"] == n:
        return True
    start = time.time() - spent
    print(name, json.dumps(cfg), sum(p.numel() for p in model.parameters()), "parameters", flush=True)
    with ProcessPoolExecutor(4) as pool:
        todo = ahead(batches(data.load("train"), cfg["batch"], int(cfg["seconds"] * 16000), cfg["seed"], range(done + 1, n + 1), cfg["remix"]))
        for i, (c, x) in enumerate(todo, done + 1):
            loss = loss_fn(model, c.to(device), x.to(device), cfg["wave"], cfg["several"])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.detach()
            keep = min(0.999, i / (i + 100))
            with torch.no_grad():
                for a, b in zip(smooth.state_dict().values(), model.state_dict().values()):
                    a.lerp_(b, 1 - keep) if a.is_floating_point() else a.copy_(b)
            if i % cfg["check"] == 0:
                v = validate(smooth, pool)
                log.append({"update": i, "loss": total.item() / cfg["check"], **v, "minutes": round((time.time() - start) / 60, 1)})
                total.zero_()
                if v["pesq"] > best:
                    best = v["pesq"]
                    torch.save({"model": {k: t.cpu() for k, t in smooth.state_dict().items()}, "cfg": cfg, "update": i}, OUT / f"{name}.pt")
                (OUT / f"{name}.json").write_text(json.dumps({"cfg": cfg, "log": log}, indent=1))
                print(json.dumps(log[-1]), flush=True)
                torch.save({"cfg": cfg, "model": model.state_dict(), "smooth": smooth.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                            "best": best, "log": log, "done": i, "spent": time.time() - start}, place.with_suffix(".writing"))
                place.with_suffix(".writing").replace(place)  # a power cut while writing cannot destroy the old one
                if i < n and stop():
                    print("stopped at update", i, flush=True)
                    return False
    place.unlink(missing_ok=True)
    return True


if __name__ == "__main__":
    main(sys.argv[1], **{k: (v if k == "device" else json.loads(v)) for k, v in (a.split("=") for a in sys.argv[2:])})
