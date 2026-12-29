# Plan for the second speech model, written on 28 December 2026 before any training

**Starting point.** The first model (GRU, INT8) lifts PESQ from 1.97 to 2.67 on the 824 test recordings. It only scales each frequency and
keeps the noisy phase, it was trained once, and always on the same pairs of voice and noise.

**Question.** How much better can a model get that still runs live, in 10 ms steps, on one processor core?

## Rules

| | Fixed now |
|---|---|
| Data for all decisions | The training speakers, and the two validation speakers p226 and p287. The test speakers p232 and p257 stay closed |
| Main number | Mean PESQ (wideband) on all validation recordings |
| Also watched | STOI and SI-SDR. A change that lowers one of them clearly is not kept |
| An idea is kept if | PESQ rises by at least 0.03 on the validation recordings |
| Must stay true | Same 20 ms delay as before, no look into the future, at most 2 ms of work per 10 ms on one core of this laptop |
| Final test | One run on the 824 test recordings, with the exported INT8 model, frame by frame, after the choice is written below |
| Luck | The chosen model is trained three times with different random starts. All three results are reported, and the main one is the first |
| Compared with | Noisy sound, Wiener filter, and the first model. 95% ranges over recordings |
| Publishing | The result is published either way |

**What is already known.** The test recordings were used once before, to report the first model. No choice for the second one uses them.

## Changes

- 28 December 2026, 10:00, before any training, after reading about the best small live models.
  - The network follows the published FastEnhancer idea (Ahn and others, 2025): a strided convolution over frequency, then blocks that follow
    each band over time (GRU) and look across the bands of one frame (attention), then the way back. My first draft is not used.
  - The delay may grow from 20 ms to 32 ms, because published small models use 32 ms frames. Both are trained. The longer frame is kept only if
    it gains at least 0.05 PESQ on the validation recordings. Both cost the same amount of work per second.
  - **PESQ is never used for training.** Published work shows that a model can learn to please PESQ and sound worse, and listeners
    preferred models trained without it. So the result is not directly comparable with models that were trained on PESQ.
  - PESQ on part of the validation recordings still picks the best moment of a training.
  - The goal is a PESQ of about 3.0 on the test recordings.
- 28 December 2026, 10:15, before any training. An LSTM replaces the GRU: it trains several times faster on this Mac. The training runs at night
  (`python -m src.night`), which decides by itself with these rules:

| Step | What | Rule |
|---|---|---|
| 1 | Four short trainings (5,000 updates each, same random start): `long` (32 ms frames), `short` (20 ms frames), `mixed` (half of the recordings get the noise of another one), `several` (also compares the sound with two other frame lengths) | Judged on all validation recordings |
| 2 | Frame length | 32 ms only if `long` beats `short` by at least 0.05 PESQ, else 20 ms |
| 3 | `mixed`, `several` | Kept if PESQ rises by at least 0.03 against `long`, STOI falls by at most 0.002 and SI-SDR by at most 0.2 dB |
| 4 | Final training with what was kept | 28,000 updates, three random starts: 0, 1, 2. The main result is start 0, whatever the others give |

## The choice, written on 29 December 2026, 13:51, before the final test

**Four short trainings, all validation recordings** (`choice.json`, decided by the program):

| Training | PESQ | STOI | SI-SDR | Rule | Decision |
|---|---|---|---|---|---|
| `long`, 32 ms frames | 2.413 | 0.858 | 14.3 dB | at least 0.05 PESQ above `short` | kept (+0.055) |
| `short`, 20 ms frames | 2.358 | 0.853 | 13.7 dB | | |
| `mixed` | 2.420 | 0.858 | 14.2 dB | at least 0.03 PESQ above `long` | dropped (+0.007) |
| `several` | 2.418 | 0.858 | 14.3 dB | at least 0.03 PESQ above `long` | dropped (+0.005) |

So the final trainings use 32 ms frames and none of the other two ideas. The delay grows from 20 ms to 32 ms.

**INT8.** Four ways to turn the weights into INT8 were compared with start 0 on every 20th validation recording. One scale for a whole matrix
loses 0.013 PESQ, one scale per column loses 0.002, for 8 KB more. The second way is used. It was not part of the plan from yesterday.

**The final test:** `python -m src.final_eval2 test 1 final_0 final_1 final_2`, once. The main result is `final_0` in INT8, live, frame by frame.

## The result, 29 December 2026, 14:06. Run once

Mean over the 824 test recordings, live, frame by frame, INT8. In brackets: 95% range over recordings.

| | PESQ | STOI | SI-SDR |
|---|---|---|---|
| First model | 2.668 | 0.937 | 17.1 dB |
| **Second model, start 0 (main result)** | **2.921** | **0.944** | **18.9 dB** |
| Start 1 | 2.942 | 0.945 | 18.9 dB |
| Start 2 | 2.943 | 0.944 | 18.9 dB |
| Main result against the first model | +0.253 (0.235 to 0.271) | +0.007 (0.006 to 0.007) | +1.8 dB (1.7 to 1.9) |

- **The goal of about 3.0 was missed.** The main result is the lowest of the three starts and stays the main result, as written above.
- The new model has the higher PESQ on 86% of the recordings.
- The first model's published scores came out again exactly, so both are measured in the same way.
- INT8 costs 0.005 PESQ. One 16 ms step takes 0.24 ms on one processor core.
