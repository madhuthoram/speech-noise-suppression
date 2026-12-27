"""Export a one-frame streaming model to ONNX, quantize it to INT8, and time it.

The GRU is rewritten as explicit matrix multiplies (same weights, same maths), because
ONNX Runtime's dynamic quantizer quantizes MatMul ops but not the fused GRU op.
python -m src.export [checkpoint]"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch import nn

from .model import BINS, Suppressor

OUT = Path("checkpoints")


class StreamingStep(nn.Module):
    """One 10 ms frame: noisy magnitude (1, 161) + GRU state (2, 1, H) -> gain, new state."""

    def __init__(self, m: Suppressor):
        super().__init__()
        self.m = m
        self.layers = m.gru.num_layers

    def cell(self, x, h, layer):
        g = self.m.gru
        wi, wh = getattr(g, f"weight_ih_l{layer}"), getattr(g, f"weight_hh_l{layer}")
        bi, bh = getattr(g, f"bias_ih_l{layer}"), getattr(g, f"bias_hh_l{layer}")
        xi, xh = x @ wi.T + bi, h @ wh.T + bh
        H = h.shape[-1]
        r = torch.sigmoid(xi[:, :H] + xh[:, :H])
        z = torch.sigmoid(xi[:, H:2 * H] + xh[:, H:2 * H])
        n = torch.tanh(xi[:, 2 * H:] + r * xh[:, 2 * H:])
        return (1 - z) * n + z * h

    def forward(self, mag, state):
        x = self.m.inp(self.m.features(mag))
        new = []
        for k in range(self.layers):
            x = self.cell(x, state[k], k)
            new.append(x)
        return torch.sigmoid(self.m.out(x)), torch.stack(new)


def load(ckpt):
    sd = torch.load(ckpt, map_location="cpu")
    m = Suppressor()
    m.load_state_dict(sd)
    return m.eval()


def session(path, threads=1):
    so = ort.SessionOptions()
    so.intra_op_num_threads = so.inter_op_num_threads = threads
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def time_per_frame(path, frames=3000):
    s = session(path)
    rng = np.random.default_rng(0)
    mag = np.abs(rng.normal(size=(frames, 1, BINS))).astype(np.float32) * 0.05
    st = np.zeros((2, 1, 256), np.float32)
    for f in mag[:200]:
        _, st = s.run(None, {"mag": f, "state": st})
    t = time.perf_counter()
    for f in mag:
        _, st = s.run(None, {"mag": f, "state": st})
    return (time.perf_counter() - t) / frames * 1e6          # microseconds per frame


def main(ckpt="checkpoints/best.pt", out=OUT):
    out = Path(out)
    m = load(ckpt)
    step = StreamingStep(m).eval()
    # The rewritten step must equal the original GRU, frame by frame.
    x = torch.rand(1, 50, BINS) * 0.1
    with torch.no_grad():
        ref, _ = m(x)
        st, got = torch.zeros(2, 1, 256), []
        for t in range(50):
            g, st = step(x[:, t], st)
            got.append(g)
    step_err = float((torch.stack(got, 1) - ref).abs().max())
    assert step_err < 1e-5, step_err

    fp32, int8 = out / "suppressor_fp32.onnx", out / "suppressor_int8.onnx"
    torch.onnx.export(step, (x[:, 0], torch.zeros(2, 1, 256)), fp32, dynamo=False, opset_version=17,
                      input_names=["mag", "state"], output_names=["gain", "new_state"])
    quantize_dynamic(fp32, int8, weight_type=QuantType.QInt8)
    ops = {}
    for node in onnx.load(int8).graph.node:
        ops[node.op_type] = ops.get(node.op_type, 0) + 1

    feed = {"mag": x[:, 0].numpy(), "state": np.zeros((2, 1, 256), np.float32)}
    onnx_err = float(np.abs(session(fp32).run(None, feed)[0] - got[0].numpy()).max())
    res = {"params": sum(p.numel() for p in m.parameters()),
           "step_vs_gru_max_abs_diff": step_err, "onnx_fp32_vs_torch_max_abs_diff": onnx_err,
           "fp32_kb": fp32.stat().st_size / 1024, "int8_kb": int8.stat().st_size / 1024,
           "int8_op_counts": ops,
           "fp32_us_per_frame": time_per_frame(fp32), "int8_us_per_frame": time_per_frame(int8),
           "frame_budget_us": 10000, "device": "Apple M2 CPU, 1 thread, ONNX Runtime " + ort.__version__}
    (Path("reports") / "export.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:2])
