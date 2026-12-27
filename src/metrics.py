"""Speech quality metrics. All inputs are 16 kHz mono float arrays of equal length."""
import numpy as np
from pesq import pesq
from pystoi import stoi

SR = 16000


def si_sdr(ref, est):
    """Scale-invariant signal-to-distortion ratio in dB."""
    ref, est = ref - ref.mean(), est - est.mean()
    target = (est @ ref) / (ref @ ref) * ref
    return float(10 * np.log10((target @ target) / ((est - target) @ (est - target) + 1e-12)))


def evaluate(clean, est):
    n = min(len(clean), len(est))
    clean, est = clean[:n], est[:n]
    return {"pesq": float(pesq(SR, clean, est, "wb")),
            "stoi": float(stoi(clean, est, SR, extended=False)),
            "si_sdr": si_sdr(clean, est)}
