"""STFT framing shared by every method, and the classic Wiener-filter baseline.

20 ms frames with a 10 ms hop at 16 kHz: low enough latency for voice calls.
A square-root Hann window on analysis and synthesis reconstructs the signal exactly."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

SR, N_FFT, HOP = 16000, 320, 160
WIN = np.sqrt(np.hanning(N_FFT + 1)[:-1]).astype(np.float32)


def stft(x):
    pad = np.concatenate([np.zeros(HOP, x.dtype), x, np.zeros(N_FFT, x.dtype)])
    n = (len(pad) - N_FFT) // HOP + 1
    frames = sliding_window_view(pad, N_FFT)[::HOP][:n]
    return np.fft.rfft(frames * WIN, axis=-1)            # (frames, 161)


def istft(X, length):
    frames = np.fft.irfft(X, n=N_FFT, axis=-1) * WIN
    out = np.zeros(HOP * (len(frames) - 1) + N_FFT, np.float32)
    for i, f in enumerate(frames):
        out[i * HOP:i * HOP + N_FFT] += f
    return out[HOP:HOP + length]


def noise_psd_min_stats(power, alpha=0.85, window=150, bias=1.5):
    """Noise power per bin from the minimum of the smoothed power over the last
    `window` frames (1.5 s). Speech pauses keep the minimum near the noise floor."""
    smooth = np.empty_like(power)
    smooth[0] = power[0]
    for t in range(1, len(power)):
        smooth[t] = alpha * smooth[t - 1] + (1 - alpha) * power[t]
    padded = np.concatenate([np.repeat(smooth[:1], window - 1, 0), smooth])
    return bias * sliding_window_view(padded, window, axis=0).min(-1)


def wiener(noisy, dd_alpha=0.98, gain_floor=0.1):
    """Wiener filter with decision-directed a priori SNR (Ephraim and Malah, 1984).
    Causal: every frame uses only current and past frames."""
    X = stft(noisy.astype(np.float32))
    power = np.abs(X) ** 2
    noise = np.maximum(noise_psd_min_stats(power), 1e-10)
    gain = np.empty_like(power)
    prev_clean = power[0]
    for t in range(len(X)):
        post = power[t] / noise[t]
        prio = dd_alpha * prev_clean / noise[t] + (1 - dd_alpha) * np.maximum(post - 1, 0)
        gain[t] = np.maximum(prio / (1 + prio), gain_floor)
        prev_clean = (gain[t] ** 2) * power[t]
    return istft(X * gain, len(noisy))
