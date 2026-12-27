"""Echo cancellation: floating-point reference and a wrapper for the fixed-point C version."""
import ctypes
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LIB = ROOT / "aec" / "build" / "libnlms_q.dylib"


def nlms_float(far, mic, taps=256, mu=0.5, eps=1e-3):
    w, hist, energy = np.zeros(taps), np.zeros(taps), 0.0
    out = np.empty(len(mic))
    for i in range(len(mic)):
        energy -= hist[-1] ** 2
        hist = np.roll(hist, 1)
        hist[0] = far[i]
        energy += hist[0] ** 2
        e = mic[i] - w @ hist
        out[i] = e
        w += mu * e * hist / (eps + energy)
    return out


def _lib():
    if not LIB.exists():
        LIB.parent.mkdir(exist_ok=True)
        subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
                        str(ROOT / "aec" / "nlms_q.c"), "-o", str(LIB)], check=True)
    lib = ctypes.CDLL(str(LIB))
    p16 = np.ctypeslib.ndpointer(np.int16, flags="C_CONTIGUOUS")
    lib.nlms_q15.argtypes = [p16, p16, p16, ctypes.c_int, ctypes.c_int, ctypes.c_int32, ctypes.c_int64]
    lib.nlms_q15.restype = ctypes.c_int
    return lib


def to_q15(x):
    return np.clip(np.round(x * 32768), -32768, 32767).astype(np.int16)


def nlms_fixed(far, mic, taps=256, mu=0.5, eps=1e-3):
    """Same algorithm as nlms_float, run in Q15/Q30 integer arithmetic in C."""
    f, m = to_q15(far), to_q15(mic)
    out = np.empty_like(m)
    rc = _lib().nlms_q15(f, m, out, len(m), taps, int(mu * 32768), int(eps * 2 ** 30))
    if rc != 0:
        raise MemoryError("nlms_q15 could not allocate its buffers")
    return out.astype(np.float64) / 32768


def erle_db(mic, out):
    """Echo return loss enhancement: how much echo power was removed, in dB."""
    return float(10 * np.log10(np.mean(mic ** 2) / np.mean(out ** 2)))
