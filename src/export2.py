"""Export the second model for live use, make an INT8 version, and time both.

  python -m src.export2 checkpoints/v2/final_0.pt        writes final_0_fp32.onnx and final_0_int8.onnx next to it

The exported network does one frame: it gets the spectrum and its memory, and gives the clean spectrum and the new memory. Its LSTM and its
convolutions of width 1 are written as plain matrix products (same weights, same maths), because ONNX Runtime can only turn those into INT8.
The few wider convolutions stay in FP32."""
import copy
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
from torch.nn.utils.fusion import fuse_conv_bn_eval

from . import dsp, train2


class PlainLSTM(nn.Module):
    """One step of nn.LSTM, written out."""

    def __init__(self, lstm):
        super().__init__()
        self.w_in, self.w_mem = nn.Parameter(lstm.weight_ih_l0.T.clone()), nn.Parameter(lstm.weight_hh_l0.T.clone())
        self.bias = nn.Parameter((lstm.bias_ih_l0 + lstm.bias_hh_l0).clone())

    def forward(self, x, memory):
        h, cell = memory
        gate_in, forget, new, gate_out = (x[:, 0] @ self.w_in + h[0] @ self.w_mem + self.bias).chunk(4, -1)
        cell = torch.sigmoid(forget) * cell[0] + torch.sigmoid(gate_in) * torch.tanh(new)
        h = torch.sigmoid(gate_out) * torch.tanh(cell)
        return h[:, None], (h[None], cell[None])


class PlainConv(nn.Module):
    """A convolution of width 1, written as a matrix product."""

    def __init__(self, conv):
        super().__init__()
        self.w, self.bias = nn.Parameter(conv.weight[:, :, 0].T.clone()), nn.Parameter(conv.bias.clone())

    def forward(self, x):
        return (x.transpose(1, 2) @ self.w + self.bias).transpose(1, 2)


class OneFrame(nn.Module):
    """(1, bins, 2) and the memory -> the same for the clean sound."""

    def __init__(self, model):
        super().__init__()
        self.model = copy.deepcopy(model).eval()
        self.rewrite(self.model)

    def rewrite(self, module):
        for name, part in module.named_children():
            if isinstance(part, nn.Sequential) and len(part) > 1 and isinstance(part[1], nn.BatchNorm1d):
                fused = fuse_conv_bn_eval(part[0], part[1])
                setattr(module, name, nn.Sequential(PlainConv(fused) if fused.kernel_size == (1,) else fused, *part[2:]))
                if isinstance(module, nn.ModuleList):
                    module[int(name)] = getattr(module, name)
            elif isinstance(part, nn.LSTM):
                setattr(module, name, PlainLSTM(part))
            else:
                self.rewrite(part)

    def forward(self, spec, memory):
        clean, memory = self.model(spec[None], memory)
        return clean[0], memory


def session(path):
    so = ort.SessionOptions()
    so.intra_op_num_threads = so.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


class Live:
    """Cleans a sound while it is recorded: give it half a frame of new samples, get back the half frame before it."""

    def __init__(self, path):
        self.net = session(path)
        spec, memory = self.net.get_inputs()
        self.size = 2 * (spec.shape[1] - 1)
        self.hop, self.window, self.shape = self.size // 2, dsp.window(self.size), memory.shape
        self.restart()

    def restart(self):
        self.memory = np.zeros(self.shape, np.float32)
        self.last_in, self.last_out = np.zeros(self.hop, np.float32), np.zeros(self.hop, np.float32)

    def push(self, new):
        z = np.fft.rfft(np.concatenate([self.last_in, new]) * self.window).astype(np.complex64)
        clean, self.memory = self.net.run(None, {"spec": z.view(np.float32).reshape(1, -1, 2), "memory": self.memory})
        y = np.fft.irfft(clean[0, :, 0] + 1j * clean[0, :, 1]).astype(np.float32) * self.window
        out = self.last_out + y[:self.hop]
        self.last_in, self.last_out = new.copy(), y[self.hop:]
        return out

    def whole(self, noisy):
        """A whole recording, piece by piece."""
        self.restart()
        n = -(-len(noisy) // self.hop) + 1
        x = np.zeros(n * self.hop, np.float32)
        x[:len(noisy)] = noisy
        return np.concatenate([self.push(p) for p in x.reshape(n, self.hop)])[self.hop:self.hop + len(noisy)]


def microseconds(path, frames=3000):
    """Per frame, on one processor core: the network alone, and everything that `Live.push` does."""
    live = Live(path)
    x = np.random.default_rng(0).normal(scale=0.05, size=(frames, live.hop)).astype(np.float32)
    for p in x[:300]:
        live.push(p)
    t = time.perf_counter()
    for p in x:
        live.push(p)
    everything = (time.perf_counter() - t) / frames * 1e6
    spec, memory = np.zeros((1, live.hop + 1, 2), np.float32) + 0.1, live.memory
    t = time.perf_counter()
    for _ in range(frames):
        _, memory = live.net.run(None, {"spec": spec, "memory": memory})
    return {"network": (time.perf_counter() - t) / frames * 1e6, "everything": everything}


def export(checkpoint):
    checkpoint = Path(checkpoint)
    model = train2.load(checkpoint)
    fp32, int8 = (checkpoint.with_name(f"{checkpoint.stem}_{kind}.onnx") for kind in ("fp32", "int8"))
    example = torch.randn(1, model.size // 2 + 1, 2) * 0.1, model.empty(1)
    torch.onnx.export(OneFrame(model), example, fp32, dynamo=False, opset_version=17, input_names=["spec", "memory"], output_names=["clean", "new_memory"])
    quantize_dynamic(fp32, int8, weight_type=QuantType.QInt8, per_channel=True, op_types_to_quantize=["MatMul"])
    return model, fp32, int8


def main(checkpoint):
    model, fp32, int8 = export(checkpoint)
    ops = [node.op_type for node in onnx.load(int8).graph.node]
    result = {"parameters": sum(p.numel() for p in model.parameters()), "frame_ms": model.size / 16, "step_ms": model.size / 32,
              "matrix_products_in_int8": ops.count("MatMulInteger"), "matrix_products_in_fp32": ops.count("MatMul"), "convolutions_in_fp32": ops.count("Conv") + ops.count("ConvTranspose"),
              **{name: {"kb": path.stat().st_size / 1024, "microseconds": microseconds(path)} for name, path in (("fp32", fp32), ("int8", int8))},
              "device": "Apple M2, one processor core, ONNX Runtime " + ort.__version__}
    print(json.dumps(result, indent=1))
    return result


if __name__ == "__main__":
    Path("reports/v2/export.json").write_text(json.dumps(main(sys.argv[1]), indent=1) + "\n")
