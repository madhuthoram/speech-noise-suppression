# Real-time speech noise suppression for on-device voice

A causal neural noise suppressor small enough for a phone or earbud DSP, compared against a classic
Wiener filter on the standard VoiceBank+DEMAND benchmark, quantized to INT8 and timed frame by frame.
A fixed-point (Q15) echo canceller in C is included as a separate component.

**Headline (824 test utterances, 2 speakers never seen in training or tuning):** the INT8 model lifts
wideband PESQ from 1.97 to 2.67 and SI-SDR from 8.4 to 17.1 dB,
beating the Wiener filter by 0.36 PESQ (95% CI 0.34 to 0.38). It is 0.86 MB and needs
39 µs per 10 ms frame on one Apple M2 CPU core (0.4% of real time).

## Results

| Method | PESQ (WB) ↑ | STOI ↑ | SI-SDR (dB) ↑ |
|---|---|---|---|
| Noisy input | 1.97 | 0.921 | 8.4 |
| Wiener filter (tuned on validation speakers) | 2.31 | 0.910 | 12.1 |
| GRU model, FP32 ONNX, streaming | 2.67 | 0.937 | 17.1 |
| GRU model, INT8 ONNX, streaming | 2.67 | 0.937 | 17.1 |

Paired differences with 95% bootstrap intervals over utterances:

| Comparison | PESQ | STOI | SI-SDR (dB) |
|---|---|---|---|
| Wiener − noisy | +0.34 (+0.32 to +0.36) | -0.011 (-0.012 to -0.011) | +3.7 (+3.5 to +3.9) |
| GRU INT8 − noisy | +0.70 (+0.67 to +0.73) | +0.016 (+0.015 to +0.018) | +8.6 (+8.4 to +8.9) |
| GRU INT8 − Wiener | +0.36 (+0.34 to +0.38) | +0.028 (+0.026 to +0.029) | +4.9 (+4.7 to +5.2) |
| INT8 − FP32 (quantization cost) | -0.003 (-0.004 to -0.002) | -0.0001 (-0.0001 to -0.0000) | -0.02 (-0.03 to -0.02) |

- The Wiener filter improves PESQ and SI-SDR but slightly **lowers** intelligibility (STOI), the usual
  trade-off of classic suppression. The neural model improves all three.
- INT8 quantization costs 0.003 PESQ: statistically detectable, practically negligible.
- The noisy-input PESQ of 1.97 matches the value usually reported for this test set, a check that the
  dataset copy and metric code are right.

![PESQ by input SNR](reports/figures/pesq_by_snr.png)

The gain holds at every noise level: +0.62 to +0.78 PESQ over the noisy input, smallest for the cleanest quarter, where there is least noise to remove.

![Spectrograms](reports/figures/spectrograms.png)

The example is chosen by rule, not by eye: among test utterances below 2.5 dB input SNR, the one whose
PESQ gain is closest to that group's median. The model removes the noise between words that the
Wiener filter leaves behind; it also removes the faint breath and room sound present in the clean
recording, one source of its remaining gap to the reference.

## Deployment numbers

| | FP32 | INT8 |
|---|---|---|
| Model file | 3.34 MB | 0.86 MB |
| Time per 10 ms frame | 79 µs | 39 µs |

872,353 parameters. Timed with Apple M2 CPU, 1 thread, ONNX Runtime 1.23.2, one frame at a time with the GRU state carried
between calls, as a device would run it. All 6 weight matrices run as `MatMulInteger` in the INT8
model: the GRU is exported as explicit matrix multiplies (checked equal to PyTorch's GRU to
3e-07), because ONNX Runtime's dynamic quantizer skips the fused GRU op.
Timing is on a laptop CPU, not on a Snapdragon DSP or NPU.

## Method

- **Framing:** 20 ms frames, 10 ms hop, 16 kHz, square-root Hann window (perfect reconstruction, tested).
  Algorithmic latency 20 ms.
- **Wiener baseline** (`src/dsp.py`): minimum-statistics noise estimate and decision-directed a priori
  SNR (Ephraim–Malah). Its two settings were chosen on validation speakers p226 and p287 only
  (best: smoothing 0.98, gain floor 0.2; grid in `reports/wiener_tuning.json`).
- **Neural model** (`src/model.py`): normalized log-power spectrum → linear layer → 2-layer GRU (256 units)
  → sigmoid gain per frequency bin, applied to the noisy spectrum (noisy phase kept). Strictly causal.
- **Training** (`src/train.py`): 30 epochs × 400 steps, batches of 32 two-second crops, AdamW with a
  one-cycle schedule, loss = error between power-compressed (^0.3) magnitudes. Validation speakers are
  held out; the checkpoint with the lowest validation loss is kept. About 30 minutes on an M2 CPU.
- **Evaluation** (`src/final_eval.py`): the exported ONNX models run frame by frame over every test
  utterance; PESQ is ITU-T P.862.2 wideband.

## Fixed-point echo canceller (separate component)

`aec/nlms_q.c` is a normalized-LMS acoustic echo canceller in integer arithmetic: Q15 samples, Q30
taps, 64-bit accumulators, saturating output. On a simulated 16 ms room echo it removes 28.5 dB of echo
(ERLE), matching the floating-point reference to within 0.01 dB (`tests/test_aec.py`). It is tested on
synthetic signals only; it is not part of the noise-suppression results above.

## Reproduce

```bash
make all      # set up, download (2.3 GB, checksummed), test, tune, train, export, evaluate, plot
```

Steps run individually as `make setup`, `make data`, `make test`, `make tune`, `make train`,
`make export`, `make eval`, `make figures`. Needs Python 3.12 via `uv` and a C compiler.

## Data

VoiceBank+DEMAND (Valentini-Botinhao et al., University of Edinburgh), CC BY 4.0: 11,572 training
utterances from 28 speakers and 824 test utterances from 2 other speakers, noise at −2.5 to 17.5 dB.
Downloaded from the Hugging Face copy `JacobLinCool/VoiceBank-DEMAND-16k` (already resampled to 16 kHz;
pinned revision and SHA-256 checksums in `Makefile` and `SHA256SUMS`) because the official server was too
slow. The copy's counts and speaker split match the official release. Audio is not redistributed here.

## Limitations

- One benchmark with a fixed set of noise types; no reverberation, no real device recordings.
- PESQ, STOI and SI-SDR are proxies; no listening test.
- Timing is on a laptop CPU; Snapdragon DSP/NPU latency was not measured.
- Single training run (seed 0); run-to-run variation not measured.
- The echo canceller has no double-talk detection and is evaluated only on synthetic echo.
