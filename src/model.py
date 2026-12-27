"""Small causal noise suppressor: per-frame log spectrum -> 2-layer GRU -> gain per bin.

It keeps the noisy phase and only scales magnitudes, like RNNoise-style suppressors.
Each 10 ms frame needs only the current frame and the GRU state, so it streams."""
import numpy as np
import torch
from torch import nn

from . import dsp

BINS = dsp.N_FFT // 2 + 1


def frames_torch(x):
    """Same framing as dsp.stft, in torch, for batches of waveforms (B, T)."""
    pad = torch.nn.functional.pad(x, (dsp.HOP, dsp.N_FFT))
    n = (pad.shape[-1] - dsp.N_FFT) // dsp.HOP + 1
    fr = pad.unfold(-1, dsp.N_FFT, dsp.HOP)[:, :n]
    return torch.fft.rfft(fr * torch.from_numpy(dsp.WIN).to(x.device), dim=-1)


class Suppressor(nn.Module):
    def __init__(self, hidden=256, mean=None, std=None):
        super().__init__()
        self.register_buffer("mean", torch.zeros(BINS) if mean is None else torch.as_tensor(mean))
        self.register_buffer("std", torch.ones(BINS) if std is None else torch.as_tensor(std))
        self.inp = nn.Sequential(nn.Linear(BINS, hidden), nn.ReLU())
        self.gru = nn.GRU(hidden, hidden, num_layers=2, batch_first=True)
        self.out = nn.Linear(hidden, BINS)

    def features(self, mag):
        return (torch.log(mag ** 2 + 1e-10) - self.mean) / self.std

    def forward(self, mag, state=None):
        """mag: (B, frames, bins) noisy magnitudes. Returns gains in [0, 1] and new state."""
        h, state = self.gru(self.inp(self.features(mag)), state)
        return torch.sigmoid(self.out(h)), state


def enhance(model, noisy):
    """Whole-utterance inference on CPU. Causal, so identical to frame-by-frame streaming."""
    X = dsp.stft(noisy.astype(np.float32))
    with torch.no_grad():
        g, _ = model(torch.from_numpy(np.abs(X)).float()[None])
    return dsp.istft(X * g[0].numpy(), len(noisy))
