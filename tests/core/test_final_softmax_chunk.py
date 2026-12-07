"""final_softmax with config.final_softmax_chunk: the same estimator as the single call, evaluated in chunks of draws."""
import torch

from cvp.models.cvp.config import FinalSoftmaxApproximation, config
from cvp.models.cvp.pair import ParamPair
from cvp.models.cvp.readout import final_softmax

N_DRAWS = 20_000


def sampled(chunk: int | None) -> torch.Tensor:
    """The sampled softmax of one fixed logit pair with the draws evaluated `chunk` at a time (None: all at once)."""
    torch.manual_seed(0)
    logits = ParamPair(torch.randn(8, 10, dtype=torch.float64), torch.rand(8, 10, dtype=torch.float64) * 4)
    old = (config.final_softmax_method, config.final_softmax_samples, config.final_softmax_chunk)
    config.final_softmax_method, config.final_softmax_samples, config.final_softmax_chunk = (
        FinalSoftmaxApproximation.SAMPLING, N_DRAWS, chunk)
    torch.manual_seed(1)
    out = final_softmax(logits)
    config.final_softmax_method, config.final_softmax_samples, config.final_softmax_chunk = old
    return out


def test_one_chunk_is_the_single_call():
    assert torch.equal(sampled(None), sampled(N_DRAWS))


def test_chunks_agree_with_the_single_call_within_sampling_noise():
    a, b = sampled(None), sampled(1_000)
    assert torch.allclose(b.sum(-1), torch.ones(8, dtype=torch.float64))
    assert (a - b).abs().max() < 1e-2


def test_a_chunk_that_does_not_divide_the_draws():
    assert (sampled(None) - sampled(7_000)).abs().max() < 1e-2
