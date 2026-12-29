import numpy as np
import pytest
import torch

from src import dsp, export2, model2, train2


@pytest.fixture(scope="module", params=[320, 512])
def exported(request, tmp_path_factory):
    """A small random model, as saved by the training, and its two exported files."""
    torch.manual_seed(0)
    cfg = train2.DEFAULT | dict(size=request.param)
    model = train2.build(cfg)
    torch.nn.init.normal_(model.end.weight, std=0.3)      # so that it really changes the sound
    model.train()
    for _ in range(3):                                    # gives the normalisation layers real statistics
        model(torch.randn(4, 20, request.param // 2 + 1, 2), model.empty(4))
    path = tmp_path_factory.mktemp("model") / "m.pt"
    torch.save({"model": model.state_dict(), "cfg": cfg}, path)
    return export2.export(path)


def noisy(speech):
    return (speech[:20000] + 0.03 * np.random.default_rng(0).normal(size=20000)).astype(np.float32)


@pytest.mark.parametrize("size", [320, 512])
def test_an_untrained_model_changes_nothing(speech, size):
    model = model2.Denoiser(size=size).eval()
    torch.nn.init.zeros_(model.end.weight)
    x = speech.astype(np.float32)
    top = np.abs(dsp.stft(x, size))[:, -1].max()          # only the highest bin is dropped
    assert np.abs(model2.enhance(model, x) - x).max() < 1e-3 + top


@pytest.mark.parametrize("size", [320, 512])
def test_the_spectrum_is_the_one_of_the_first_version(speech, size):
    x = speech[:9999].astype(np.float32)
    a, b = dsp.stft(x, size), model2.stft(torch.from_numpy(x)[None], size)[0].numpy()
    assert a.shape == b.shape[:2] and np.abs(a - (b[..., 0] + 1j * b[..., 1])).max() < 1e-4
    assert np.abs(model2.istft(torch.from_numpy(b)[None], len(x))[0].numpy() - x).max() < 1e-5


def test_live_equals_whole_recording(exported, speech):
    model, fp32, _ = exported
    x = noisy(speech)
    whole, live = model2.enhance(model, x), export2.Live(fp32).whole(x)
    assert np.abs(whole - x).max() > 0.01                 # the model does something
    assert np.abs(whole - live).max() < 1e-4


def test_int8_is_close_and_really_int8(exported, speech):
    import onnx
    _, fp32, int8 = exported
    x = noisy(speech)
    a, b = export2.Live(fp32).whole(x), export2.Live(int8).whole(x)
    assert 10 * np.log10((a ** 2).mean() / ((a - b) ** 2).mean()) > 15
    ops = [n.op_type for n in onnx.load(int8).graph.node]
    assert ops.count("MatMulInteger") >= 6 and "LSTM" not in ops


def test_it_never_looks_ahead(exported, speech):
    model, fp32, _ = exported
    x = noisy(speech)
    y = x.copy()
    y[12000:] = 0.5
    for f in (lambda s: model2.enhance(model, s), export2.Live(fp32).whole):
        assert np.abs(f(x)[:12000 - model.size] - f(y)[:12000 - model.size]).max() < 1e-6


def test_a_new_recording_starts_with_an_empty_memory(exported, speech):
    live, x = export2.Live(exported[1]), noisy(speech)
    first = live.whole(x)
    assert np.array_equal(first, live.whole(x))


def test_a_stopped_training_goes_on_exactly_where_it_was():
    n = 6
    clean = (np.random.default_rng(0).normal(size=n * 900) * 3000).astype(np.int16)
    split = clean, clean // 2, np.arange(n + 1) * 900, [str(i) for i in range(n)]
    full = list(train2.batches(split, 4, 800, 0, range(1, 9), 0.5))
    late = list(train2.batches(split, 4, 800, 0, range(5, 9), 0.5))
    assert all(torch.equal(a, b) for x, y in zip(full[4:], late) for a, b in zip(x, y))
    assert not torch.equal(full[0][1], full[1][1])


def test_clean_command_removes_noise_from_any_wav(speech, tmp_path):
    """Stereo, 48 kHz: it comes out in mono, 16 kHz, with less noise in the pause at the start."""
    import soundfile as sf
    from scipy.signal import resample_poly

    from src import clean
    x = np.concatenate([np.zeros(16000), speech[:32000]])
    x = resample_poly(x + 0.02 * np.random.default_rng(0).normal(size=len(x)), 3, 1)
    sf.write(tmp_path / "in.wav", np.stack([x, x], 1), 48000)
    clean.main(tmp_path / "in.wav", tmp_path / "out.wav")
    y, rate = sf.read(tmp_path / "out.wav")
    before = clean.read(tmp_path / "in.wav")
    assert rate == 16000 and y.shape == before.shape
    assert 10 * np.log10((before[4000:15000] ** 2).mean() / (y[4000:15000] ** 2).mean()) > 10


def test_the_sound_page_is_chosen_by_rule():
    from src import page
    row = lambda name, snr, gain: {"id": name, "input_snr_db": str(snr), "first_pesq": "2.0", "final_0_int8_pesq": str(2 + gain)}
    rows = [row(f"{voice}_{snr}{k}", snr, gain) for snr in (0, 5, 10, 15) for voice in ("p232", "p257") for k, gain in enumerate((0.1, 0.3, 0.2))]
    rows += [row("p232_bad", 5, -0.4), row("p257_short", 15, -0.9)]
    seconds = {r["id"]: 1.0 if r["id"] == "p257_short" else 3.0 for r in rows}
    assert [r["id"] for _, r in page.choose(rows, seconds=seconds)] == ["p232_02", "p257_52", "p232_102", "p257_152", "p232_bad"]
