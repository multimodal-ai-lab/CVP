"""flops.count: matmul class ops at 2 x MACs, every other computing op 1 FLOP per output element, views and copies 0."""
import torch

from cvp.pipeline.flops import count


def test_count_rule():
    lin, x = torch.nn.Linear(4, 3), torch.randn(2, 4)
    f, out = count(lambda: torch.softmax(torch.relu(lin(x)), -1).reshape(-1).clone())
    assert f == 2 * (2 * 4 * 3) + 2 * 3 + 2 * 3 and out.shape == (6,)   # addmm, relu, softmax; reshape and clone 0
