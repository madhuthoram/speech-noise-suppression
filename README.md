# Real-time speech noise suppression

**The problem.** In a call from a street or a café, the other person hears the noise too. A phone or an earbud has to remove it while you
talk: it cannot wait for the end of the sentence, and it has little computing power.

**What this does.** A small neural network cleans the sound in steps of 16 milliseconds, on one processor core, and uses 1.5% of its time.

**Result** on 824 recordings of two people the model never heard before:

| | Sound quality (PESQ) | Clarity (STOI) | Signal strength (SI-SDR) | Size |
|---|---|---|---|---|
| Noisy | 1.97 | 0.921 | 8.4 dB | |
| Classic method (Wiener filter) | 2.31 | 0.910 | 12.1 dB | |
| First model | 2.67 | 0.937 | 17.1 dB | 882 KB |
| **Second model** | **2.92** | **0.944** | **18.9 dB** | **300 KB** |

Higher is better in the first three columns. **My goal was a PESQ of 3.0, and I missed it.**

**Hear it:** [`docs/index.html`](docs/index.html) plays five recordings before and after. They were chosen by a fixed rule, and one is the
worst case for the second model. Download the folder `docs` and open the file in a browser.

![Sound quality by noise level](reports/figures/pesq_by_noise_v2.png)

## Clean your own recording

You need [uv](https://docs.astral.sh/uv/). The trained model is included, nothing else is downloaded except Python packages:

```bash
make setup
.venv/bin/python -m src.clean noisy.wav clean.wav
```

## How it works

| Step | What happens | Code |
|---|---|---|
| 1. Cut | The sound is cut into pieces of 32 ms that overlap by half. Each becomes a list of 257 tones | `src/dsp.py` |
| 2. Shrink | Neighbouring tones are summed up into 24 bands | `src/model2.py` |
| 3. Remember | A small memory (LSTM) follows every band over time: noise stays, speech changes | `src/model2.py` |
| 4. Compare | Attention looks across the bands: speech has patterns that noise does not have | `src/model2.py` |
| 5. Correct | The way back gives every tone a new loudness and a small shift in time (phase) | `src/model2.py` |

Steps 3 and 4 happen three times. The network never looks ahead. The clean sound comes out 32 ms later.

The network follows the published idea of [FastEnhancer](https://arxiv.org/abs/2509.21867) (Ahn and others, 2025). I wrote it from the paper's
description, with an LSTM instead of a GRU, because it trains several times faster on a Mac.

**What changed against the first model?** The first one could only make each tone quieter. The second one also corrects the phase and looks
across the bands. It has 94,586 weights instead of 872,353.

## Is the test fair?

* **The test speakers were kept closed.** All choices were made on two other speakers. The rules and the choice are in
  [`reports/v2/PLAN.md`](reports/v2/PLAN.md), written before the final test, which was run once.
* **The exported INT8 file is tested, frame by frame,** as a device would run it. Not the training program.
* **It is not luck.** Three trainings from different random starts give 2.92, 2.94 and 2.94. The first one is the main result, as planned,
  although it is the lowest.
* **PESQ was not used for training.** A model can learn to please this score and sound worse
  ([study](https://arxiv.org/abs/2406.03460)). It only picked the best moment of a training, on the practice speakers.

## Results in detail

**Second model against the others.** In brackets: 95% range over recordings.

| Against | PESQ | STOI | SI-SDR |
|---|---|---|---|
| Noisy | +0.95 (0.92 to 0.98) | +0.023 (0.021 to 0.025) | +10.4 dB (10.1 to 10.7) |
| Wiener filter | +0.61 (0.58 to 0.64) | +0.034 (0.032 to 0.036) | +6.7 dB (6.5 to 7.0) |
| First model | +0.25 (0.23 to 0.27) | +0.007 (0.006 to 0.007) | +1.8 dB (1.7 to 1.9) |

It has a higher PESQ than the first model on 86% of the recordings. On 2% it is clearly worse (by more than 0.2).

**Against published small live models.** Their numbers are from Table 2 of the FastEnhancer paper, for the same 824 recordings:

| | Weights | PESQ | STOI | SI-SDR |
|---|---|---|---|---|
| GTCRN | 24,000 | 2.87 | 0.940 | 18.8 dB |
| **This model** | 95,000 | 2.92 | 0.944 | 18.9 dB |
| LiSenNet, live version | 37,000 | 2.98 | 0.941 | 18.5 dB |
| FastEnhancer-B | 92,000 | 3.13 | 0.945 | 19.0 dB |

FastEnhancer-B has the same idea and size. It is equal in clarity and signal strength and better in PESQ. PESQ was a small part of its training
goal, and I do not know how much of the difference comes from that.

**Which ideas helped?** Four short trainings, judged on the practice speakers:

| Idea | Gain in PESQ | Needed | Kept? |
|---|---|---|---|
| Pieces of 32 ms instead of 20 ms | +0.055 | 0.05 | Yes. It costs 12 ms more delay |
| Mix the noise of one recording with the voice of another | +0.007 | 0.03 | No |
| Compare the sound at two more piece lengths during training | +0.005 | 0.03 | No |

**Speed and size** on one core of an Apple M2:

| | FP32 | INT8 |
|---|---|---|
| File | 435 KB | 300 KB |
| Time for a step of 16 ms, everything included | 0.25 ms | 0.24 ms |
| PESQ | 2.926 | 2.921 |

INT8 saves space here, but hardly any time. The first model needs less time for its network (0.04 ms for a step of 10 ms) although it is larger,
because it is only a few big matrix products.

## Limits

* **One benchmark with a few kinds of noise.** No echo in rooms, and no recordings from real devices.
* **All scores come from formulas.** Nobody was asked to listen and judge.
* **Only two test speakers.** The ranges show other recordings of the same two people, not other people.
* **Measured on a laptop,** not on the chip of a phone or an earbud.

## The first model

A GRU that makes each of 161 tones quieter and keeps the noisy phase, trained once for 30 minutes, with 20 ms of delay. Its code is in `src/model.py`,
its results are in `reports/results.json`. In the first version I also found that ONNX Runtime does not turn a GRU into INT8. So both models are
exported as plain matrix products, which are checked to give the same numbers.

The Wiener filter estimates the noise from the quietest moments of the last 1.5 seconds. Its two settings were chosen on the practice speakers.

## Fixed-point echo canceller (separate component)

`aec/nlms_q.c` is a normalized-LMS acoustic echo canceller in integer arithmetic: Q15 samples, Q30
taps, 64-bit accumulators, saturating output. On a simulated 16 ms room echo it removes 28.5 dB of echo
(ERLE), matching the floating-point reference to within 0.01 dB (`tests/test_aec.py`). It is tested on
synthetic signals only; it is not part of the noise-suppression results above.

## Reproduce

```bash
make all        # everything: download (2.3 GB, checked), tests, both models, final tests, figures
make second     # only the second model: about 15 hours on an M2. Stop at any time, start again, and it goes on where it was
make test       # the tests, without the data
```

Needs Python 3.12 through `uv` and a C compiler.

| File | What is in it |
|---|---|
| `reports/v2/results.json`, `test_per_recording.csv` | Every number of the second model, and all 824 recordings one by one |
| `reports/v2/PLAN.md`, `choice.json`, `night.log` | The rules, the choice and the training log |
| `models/second_int8.onnx` | The trained second model |

## Data

VoiceBank+DEMAND (Valentini-Botinhao and others, University of Edinburgh), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): 11,572 recordings
of 28 speakers for training, 824 of two other speakers for the test. Two of the 28 are the practice speakers. Downloaded from the Hugging Face copy
`JacobLinCool/VoiceBank-DEMAND-16k` (16 kHz, fixed revision, checksums in `SHA256SUMS`). Its number of recordings and its speakers match the official
release. This repository holds only the five recordings of the sound page, with their cleaned versions.
