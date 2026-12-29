"""Second model: corrects loudness and phase, and looks across frequencies as well as over time.

It follows the published idea of FastEnhancer (Ahn and others, 2025, arXiv 2509.21867), written from its description:

  spectrum -> convolution over frequency (every 4 bins become 1) -> 2 small blocks -> a few bands
           -> 3 blocks: follow each band over time (LSTM, forwards only), then look across all bands of this frame (attention)
           -> the way back -> one complex factor per frequency

A frame needs only itself and the LSTM's memory, so it works live, frame by frame. (The paper uses a GRU. An LSTM trains several
times faster on Apple's graphics chip.)"""
import numpy as np
import torch
from torch import nn

from . import dsp


def stft(x, size):
    """Same frames as dsp.stft. (B, samples) -> (B, frames, bins, 2), real and imaginary part."""
    hop = size // 2
    pad = nn.functional.pad(x, (hop, size))
    n = (pad.shape[-1] - size) // hop + 1
    frames = pad[:, :(n + 1) * hop].reshape(len(x), n + 1, hop)
    frames = torch.cat([frames[:, :-1], frames[:, 1:]], -1) * torch.from_numpy(dsp.window(size)).to(x.device)
    return torch.view_as_real(torch.fft.rfft(frames, dim=-1))


def istft(spec, length):
    """Same overlap-add as dsp.istft, but trainable."""
    size = 2 * (spec.shape[2] - 1)
    hop = size // 2
    frames = torch.fft.irfft(torch.view_as_complex(spec.contiguous()), n=size, dim=-1) * torch.from_numpy(dsp.window(size)).to(spec.device)
    out = frames[:, 1:, :hop] + frames[:, :-1, hop:]
    return out.reshape(len(spec), -1)[:, :length]


def triangles(many, few):
    """Triangular filters that turn `many` equally spaced points into `few`. (few, many), every row sums to 1."""
    centre, point = np.linspace(0, many - 1, few), np.arange(many)
    w = np.maximum(0, 1 - np.abs(point[None] - centre[:, None]) / (centre[1] - centre[0]))
    return torch.from_numpy((w / w.sum(1, keepdims=True)).astype(np.float32))


def between(few, many):
    """Straight lines from `few` points back to `many`. (many, few)"""
    centre, point = np.linspace(0, many - 1, few), np.arange(many)
    return torch.from_numpy(np.stack([np.interp(point, centre, row) for row in np.eye(few)], 1).astype(np.float32))


def conv(a, b, k, act=True, **kw):
    """Convolution over frequency, for all frames at once."""
    return nn.Sequential(nn.Conv1d(a, b, k, padding=kw.pop("padding", k // 2), bias=False, **kw), nn.BatchNorm1d(b), *([nn.SiLU()] if act else []))


class Block(nn.Module):
    def __init__(self, c, hidden, bands, heads=4, first=False):
        super().__init__()
        self.heads = heads
        self.lstm = nn.LSTM(c, hidden, batch_first=True)
        self.after_lstm = conv(hidden, c, 1, act=False)
        self.place = nn.Parameter(0.02 * torch.randn(1, bands, c)) if first else None  # which band is this?
        self.qkv, self.after_look = nn.Linear(c, 3 * c, bias=False), conv(c, c, 1, act=False)

    def forward(self, x, memory):
        """x: (B * frames, c, bands). memory: (2, B * bands, hidden), the LSTM's output and cell."""
        n, c, f = x.shape
        b = memory.shape[1] // f
        t = n // b
        y = x.reshape(b, t, c, f).permute(0, 3, 1, 2).reshape(b * f, t, c)      # one sequence per band
        y, (h, cell) = self.lstm(y, (memory[:1].contiguous(), memory[1:].contiguous()))
        x = x + self.after_lstm(y.reshape(b, f, t, -1).permute(0, 2, 3, 1).reshape(n, -1, f))
        y = x.transpose(1, 2)
        if self.place is not None:
            y = y + self.place
        q, k, v = self.qkv(y).reshape(n, f, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        look = torch.softmax(q @ k.transpose(-1, -2) * (c // self.heads) ** -0.5, -1) @ v
        return x + self.after_look(look.permute(0, 1, 3, 2).reshape(n, c, f)), torch.cat([h, cell])


class Denoiser(nn.Module):
    def __init__(self, size=512, c1=48, c2=36, hidden=32, bands=24, steps=2, blocks=3):
        super().__init__()
        self.size, self.hidden, self.bands = size, hidden, bands
        quarter = size // 8
        self.start = conv(2, c1, 8, stride=4, padding=2)
        self.down = nn.ModuleList(conv(c1, c1, 3) for _ in range(steps))
        self.register_buffer("to_bands", triangles(quarter, bands))
        self.register_buffer("from_bands", between(bands, quarter))
        self.narrow = conv(c1, c2, 1, act=False)
        self.blocks = nn.ModuleList(Block(c2, hidden, bands, first=k == 0) for k in range(blocks))
        self.widen = conv(c2, c1, 1, act=False)
        self.join = nn.ModuleList(conv(2 * c1, c1, 1) for _ in range(steps))
        self.up = nn.ModuleList(conv(c1, c1, 3) for _ in range(steps))
        self.last = conv(2 * c1, c1, 1)
        self.end = nn.ConvTranspose1d(c1, 2, 8, stride=4, padding=2)
        nn.init.normal_(self.end.weight, std=0.01)

    def empty(self, batch, device="cpu"):
        return torch.zeros(2 * len(self.blocks), batch * self.bands, self.hidden, device=device)

    def forward(self, spec, memory):
        """spec: (B, frames, bins, 2). Returns the cleaned spectrum and the new memory."""
        b, t, bins, _ = spec.shape
        s = spec[:, :, :-1].reshape(b * t, bins - 1, 2)                         # the highest bin holds almost nothing
        small = s * (s.square().sum(-1, keepdim=True) + 1e-8) ** -0.35          # loudness ^ 0.3, same phase
        first = self.start(small.transpose(1, 2))
        x, kept = first, []
        for f in self.down:
            x = x + f(x)
            kept.append(x)
        y, new = self.narrow(x @ self.to_bands.T), []
        for k, block in enumerate(self.blocks):
            y, m = block(y, memory[2 * k:2 * k + 2])
            new.append(m)
        x = self.widen(y) @ self.from_bands.T
        for join, f in zip(self.join, self.up):
            x = join(torch.cat([x, kept.pop()], 1))
            x = x + f(x)
        g = self.end(self.last(torch.cat([x, first], 1))).transpose(1, 2)
        g_re, g_im = 1 + g[..., 0], g[..., 1]                                   # an untrained model changes nothing
        re = small[..., 0] * g_re - small[..., 1] * g_im
        im = small[..., 0] * g_im + small[..., 1] * g_re
        clean = torch.stack([re, im], -1)
        clean = clean * (clean.square().sum(-1, keepdim=True) + 1e-8) ** (0.35 / 0.3)   # back to normal loudness
        clean = nn.functional.pad(clean, (0, 0, 0, 1)).reshape(b, t, bins, 2)
        return clean, torch.cat(new)


def enhance(model, noisy, device="cpu"):
    """Whole recording at once. The model looks only back, so this equals frame-by-frame work."""
    with torch.no_grad():
        x = torch.from_numpy(np.asarray(noisy, np.float32))[None].to(device)
        return istft(model(stft(x, model.size), model.empty(1, device))[0], x.shape[-1])[0].cpu().numpy()
