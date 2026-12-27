import numpy as np

from src import dsp
from src.metrics import si_sdr


def test_stft_round_trip_is_exact(speech):
    x = speech.astype(np.float32)
    assert np.max(np.abs(dsp.istft(dsp.stft(x), len(x)) - x)) < 1e-5


def test_si_sdr_ignores_scale_and_sees_noise(speech):
    assert si_sdr(speech, 0.5 * speech) > 60
    noisy = speech + np.random.default_rng(1).normal(scale=speech.std(), size=len(speech))
    assert abs(si_sdr(speech, noisy)) < 1


def noisy_case(speech, snr_db=5, seed=2):
    noise = np.random.default_rng(seed).normal(size=len(speech))
    noise *= speech.std() / noise.std() / 10 ** (snr_db / 20)
    return noise


def test_noise_estimate_tracks_true_noise(speech):
    noise = noisy_case(speech)
    power = np.abs(dsp.stft((speech + noise).astype(np.float32))) ** 2
    true = np.abs(dsp.stft(noise.astype(np.float32))) ** 2
    ratio = dsp.noise_psd_min_stats(power)[150:].mean(0) / true[150:].mean(0)
    assert 0.7 < np.median(ratio) < 1.3


def test_wiener_suppresses_noise_only_input(speech):
    noise = noisy_case(speech).astype(np.float32)
    out = dsp.wiener(noise)
    assert 10 * np.log10(np.mean(noise[16000:] ** 2) / np.mean(out[16000:] ** 2)) > 12  # floor is -20 dB; residual "musical" noise costs a few dB


def test_wiener_is_causal(speech):
    """Changing the future must not change past output."""
    x = (speech + 0.01 * np.random.default_rng(3).normal(size=len(speech))).astype(np.float32)
    y = x.copy()
    y[32000:] = 0
    a, b = dsp.wiener(x), dsp.wiener(y)
    assert np.allclose(a[:32000 - dsp.N_FFT], b[:32000 - dsp.N_FFT], atol=1e-6)
