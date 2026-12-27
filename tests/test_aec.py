import numpy as np
import pytest

from src import aec
from tests.conftest import speech_like


@pytest.fixture(scope="module")
def echo_case():
    """Far-end speech through a simulated 16 ms room response, plus faint mic noise."""
    rng = np.random.default_rng(4)
    far = speech_like(16000 * 3, 5)
    rir = rng.normal(size=256) * np.exp(-np.arange(256) / 40)
    rir *= 0.6 / np.abs(rir).max()
    echo = np.convolve(far, rir)[:len(far)]
    mic = echo + rng.normal(scale=1e-3, size=len(far))
    return far, mic


def test_float_reference_cancels_echo(echo_case):
    far, mic = echo_case
    out = aec.nlms_float(far, mic)
    tail = slice(len(mic) // 2, None)
    assert aec.erle_db(mic[tail], out[tail]) > 20


def test_fixed_point_matches_float(echo_case):
    far, mic = echo_case
    tail = slice(len(mic) // 2, None)
    fl = aec.erle_db(mic[tail], aec.nlms_float(far, mic)[tail])
    fx = aec.erle_db(mic[tail], aec.nlms_fixed(far, mic)[tail])
    assert fx > 20
    assert abs(fx - fl) < 1.5


def test_fixed_point_saturates_instead_of_wrapping():
    far = np.zeros(2000)
    mic = np.full(2000, 0.99999)
    out = aec.nlms_fixed(far, mic)
    assert out.min() > 0.99
