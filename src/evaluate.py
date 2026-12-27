"""Score an enhancement function over a split, in parallel."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import data
from .metrics import evaluate


def _score(args):
    fn, kwargs, clean, noisy = args
    return evaluate(clean, fn(noisy.astype(np.float32), **kwargs))


def score(fn, split, limit=None, workers=8, **kwargs):
    jobs = [(fn, kwargs, c, n) for _, c, n in list(data.utterances(split))[:limit]]
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(_score, jobs, chunksize=8))
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}, rows


def identity(x):
    return x
