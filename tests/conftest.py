import numpy as np
import pytest
from scipy.signal import lfilter


def speech_like(n, seed):
    """Noise shaped like voiced speech: a resonant filter plus syllable-rate on/off."""
    rng = np.random.default_rng(seed)
    x = lfilter([1], [1, -1.3, 0.6], rng.normal(size=n))
    env = (np.sin(2 * np.pi * 4 * np.arange(n) / 16000) > -0.2).astype(float)
    env = np.convolve(env, np.hanning(401) / np.hanning(401).sum(), mode="same")
    x = x * env
    return 0.3 * x / np.abs(x).max()


@pytest.fixture(scope="session")
def speech():
    return speech_like(16000 * 4, 0)
