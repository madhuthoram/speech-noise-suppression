"""Remove the noise from a recording: python -m src.clean noisy.wav clean.wav

Works like a live call: 16 ms of sound go in, 16 ms come out. The result is mono, 16 kHz."""
import sys
import time
from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .dsp import SR
from .export2 import Live


def read(path):
    x, rate = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(1)
    if rate != SR:
        x = resample_poly(x, SR // gcd(SR, rate), rate // gcd(SR, rate)).astype(np.float32)
    return x


def main(source, target, model="models/second_int8.onnx"):
    x = read(source)
    start = time.perf_counter()
    y = Live(model).whole(x)
    spent = time.perf_counter() - start
    sf.write(target, np.clip(y, -1, 1), SR)
    print(f"{len(x) / SR:.1f} seconds of sound cleaned in {spent:.2f} seconds: {target}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("python -m src.clean noisy.wav clean.wav")
    main(*sys.argv[1:])
