import torch

from src.export import StreamingStep
from src.model import BINS, Suppressor


def test_streaming_step_equals_gru():
    torch.manual_seed(0)
    m = Suppressor().eval()
    step = StreamingStep(m).eval()
    x = torch.rand(1, 30, BINS) * 0.1
    with torch.no_grad():
        ref, _ = m(x)
        st = torch.zeros(2, 1, 256)
        for t in range(30):
            g, st = step(x[:, t], st)
            assert torch.allclose(g, ref[:, t], atol=1e-5)
