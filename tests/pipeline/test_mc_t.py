"""The MC-m family (cvp.pipeline.methods.mc) on CPU: the logit-temperature fit recovers a known T, the
posterior-tempering search recovers a known alpha (inside the first bracket and past it), and the block protocol averages metric values
over disjoint consecutive blocks (the driver's rows: test_method_conformance)."""
import math

import numpy as np
import pytest
import torch

from cvp.evaluation import fidelity, heads
from cvp.pipeline import config, energy as ED, score as SC
from cvp.pipeline.methods import mc
from cvp.sampling import FlatSampler

CPU = torch.device("cpu")


def test_fit_T_recovers_a_known_temperature():
    torch.manual_seed(0)
    z = 2.0 * torch.randn(4, 300, 10)
    target = mc.log_mix(z, 1.7).exp()
    rec = mc.fit_T(z[:, :240], z[:, 240:], target[:240], target[240:], CPU)
    assert rec["T"] == pytest.approx(1.7, rel=1e-3)
    assert rec["fit_kl"] < 1e-8 and rec["holdout_kl"] < 1e-8
    assert rec["fit_kl_T1"] > 1e-3


def test_mix_kl_of_one_draw_is_the_teacher_kl():
    """m = 1: the mixture KL is heads.teacher_kl, map_t's objective."""
    torch.manual_seed(1)
    z = torch.randn(1, 50, 6, dtype=torch.float64)
    target = torch.softmax(torch.randn(50, 6, dtype=torch.float64), -1)
    assert mc.mix_kl(target, z, 1.3).mean().item() == pytest.approx(
        heads.teacher_kl("softmax", target, z[0] / 1.3).item(), rel=1e-12)


def test_sigmoid_fit_T_recovers_a_known_temperature():
    """The sigmoid head: the Bernoulli KL of the draws' mean sigmoid, summed over answers; one draw gives
    heads.teacher_kl."""
    torch.manual_seed(2)
    z = 2.0 * torch.randn(4, 300, 7)
    target = torch.sigmoid(z.double() / 0.6).mean(0)
    rec = mc.fit_T(z[:, :240], z[:, 240:], target[:240], target[240:], CPU, "sigmoid")
    assert rec["T"] == pytest.approx(0.6, rel=1e-3)
    assert rec["fit_kl"] < 1e-8 < rec["fit_kl_T1"]
    assert mc.mix_kl(target, z[:1], 1.3, "sigmoid").mean().item() == pytest.approx(
        heads.teacher_kl("sigmoid", target, z[0].double() / 1.3).item(), rel=1e-12)


def toy(seed: int = 0):
    """A linear softmax model with a Gaussian weight posterior (sigma 0.5) and three pool batches."""
    torch.manual_seed(seed)
    net = torch.nn.Linear(5, 4, bias=False)
    with torch.no_grad():
        net.weight.copy_(torch.randn(4, 5))
    sampler = FlatSampler.from_named_variances(net, {"weight": torch.full((4, 5), 0.25)}, CPU,
        config.sampler_rng())
    batches = [torch.randn(20, 5) for _ in range(3)]
    return net, sampler, batches


@pytest.mark.parametrize("alpha_star, widened", [(2.0, False), (8.0, True)])
def test_alpha_search_recovers_a_known_alpha(alpha_star, widened):
    """The teacher is the MC-3 predictive at alpha* on the very noise the search reuses (common random numbers): the KL
    is 0 at alpha* only. alpha* = 8 lies past the first bracket [0.25, 4]: the search widens."""
    net, sampler, batches = toy()
    m = 3
    sampler.set_alpha(alpha_star)
    target = mc.log_mix(mc.pool_logits(net, sampler, batches, mc.FIT_STREAM, m, CPU), 1.0).exp()
    sampler.set_alpha(1.0)
    rec = mc.alpha_search(lambda a: mc.pool_kl(net, sampler, batches, target, mc.FIT_STREAM, m, a, CPU))
    assert math.log(rec["alpha"]) == pytest.approx(math.log(alpha_star), abs=2 * mc.ALPHA_XATOL)
    assert rec["fit_kl"] < 1e-5 < rec["fit_kl_alpha1"]
    assert (rec["widened"] > 0) == widened and not rec["at_bound"]
    assert torch.equal(sampler.sigma, sampler.base_sigma)   # alpha restored to 1
    print(f"alpha* {alpha_star}: {rec['n_evals']} evaluations")


def test_alpha_one_equals_the_T_fit_at_T_one():
    """alpha = 1 and T = 1 read the same draws (same streams and batches): the same fit KL."""
    net, sampler, batches = toy(1)
    target = torch.softmax(torch.randn(60, 4, dtype=torch.float64), -1)
    z = mc.pool_logits(net, sampler, batches, mc.FIT_STREAM, 4, CPU)
    kl_t1 = mc.mix_kl(target, z[:2]).mean().item()
    assert mc.pool_kl(net, sampler, batches, target, mc.FIT_STREAM, 2, 1.0, CPU) == pytest.approx(kl_t1, rel=1e-12)


def test_blocks_are_disjoint_and_consecutive():
    """16 test draws per calibration, all used: 16 // m blocks (m = 1: 16, 2: 8, 3: 5, 4: 4, 8: 2, 16: 1)."""
    assert [mc.n_blocks(m) for m in mc.M_VALUES] == [16, 8, 5, 4, 2, 1]
    assert [mc.n_blocks(m, "alpha") * m for m in mc.M_VALUES] == [4, 8, 9, 8, 16, 16]
    for m in mc.M_VALUES:
        b = mc.blocks(m)
        assert [s for s, _ in b] == [g * m for g in range(len(b))] and all(e - s == m for s, e in b)
        assert b[-1][1] <= mc.TEST_DRAWS < b[-1][1] + m


def test_block_out_is_the_curve_block():
    """block_out at T = 1: capture's MC-m block (draws summed in order) and MI = H(mean) - mean H."""
    torch.manual_seed(2)
    z = torch.randn(4, 7, 5)
    _, q, mi = mc.block_out("softmax", z)
    acc = 0.0
    for zk in z:
        acc = acc + torch.softmax(zk, -1)
    assert torch.equal(q, acc / 4)
    p = torch.softmax(z, -1)
    assert torch.allclose(mi, fidelity.entropy(q) - fidelity.entropy(p).mean(0), atol=1e-6)


def block_row(block: dict, ref_rec: dict) -> dict:
    """score.Scoring.blocked_row's metrics of one block."""
    return heads.from_record("softmax", block["record"], ref_rec) | {f"ed_{g}": v.mean().item()
        for g, v in block["ed"].items()}


def test_average_rows_averages_values():
    rows = [{"kl_to_mc": 1.0, "mi_pearson": None, "acc": 50.0}, {"kl_to_mc": 3.0, "mi_pearson": 0.5, "acc": 70.0}]
    assert SC.average_rows(rows) == {"kl_to_mc": 2.0, "mi_pearson": None, "acc": 60.0}


def test_method_row_is_the_mean_of_block_metrics_not_of_probabilities():
    """Blocks + heads.from_record + average_rows = the mean over blocks of fidelity.compare's values on each block's
    predictive, which differs from compare of the blocks' averaged predictive."""
    torch.manual_seed(3)
    n, k, m = 64, 5, 2
    y = torch.randint(0, k, (n,))
    ref_draws = torch.softmax(2 * torch.randn(n, 8, k), -1)
    ref = heads.reference("softmax", ref_draws.mean(1), fidelity.entropy(ref_draws).mean(1), y)
    ref_rec = heads.per_example("softmax", ref["mean"], ref["MI"], ref)
    w_t = {g: ED.pair_mean(f(ref_draws), None) for g, f in ED.GEOMS.items()}
    z = 2 * torch.randn(mc.TEST_DRAWS, n, k)
    acc = mc.Blocks("softmax")
    rows, qs, compare = [], [], []
    for g, (s, e) in enumerate(mc.blocks(m)):
        acc.add("mc2", g, z[s:e], 1.0, ref, ref_draws, w_t)
        rows.append(block_row(acc.block("mc2", g), ref_rec))
        _, q, mi = mc.block_out("softmax", z[s:e])
        qs.append(q)
        compare.append(fidelity.compare(q, mi, ref))
    row = SC.average_rows(rows)
    for key in ("kl_to_mc", "nll", "acc", "ece", "mi_absdiff", "entropy_pearson"):
        assert row[key] == pytest.approx(float(np.mean([c[key] for c in compare])), rel=1e-5, abs=1e-7)
    pooled = fidelity.compare(torch.stack(qs).mean(0), None, ref)
    assert abs(row["kl_to_mc"] - pooled["kl_to_mc"]) > 1e-3
    assert row["ed_h"] > 0 and row["ed_e"] > 0


def test_one_draw_block_is_a_point_mass():
    """m = 1: MI None (mi_* None in the row) and the ED's W_q = 0 (the V-statistic of one draw)."""
    torch.manual_seed(4)
    n, k = 32, 5
    y = torch.randint(0, k, (n,))
    ref_draws = torch.softmax(2 * torch.randn(n, 8, k), -1)
    ref = heads.reference("softmax", ref_draws.mean(1), fidelity.entropy(ref_draws).mean(1), y)
    ref_rec = heads.per_example("softmax", ref["mean"], ref["MI"], ref)
    w_t = {g: ED.pair_mean(f(ref_draws), None) for g, f in ED.GEOMS.items()}
    z = torch.randn(1, n, k)
    _, q, mi = mc.block_out("softmax", z)
    assert mi is None and torch.equal(q, torch.softmax(z[0], -1))
    acc = mc.Blocks("softmax")
    acc.add("mc1", 0, z, 1.0, ref, ref_draws, w_t)
    row = block_row(acc.block("mc1", 0), ref_rec)
    assert row["mi_absdiff"] is None and row["mi_pearson"] is None
    assert math.isfinite(row["ed_h"]) and math.isfinite(row["ed_e"])
    assert mc.within(1) == "v" and mc.within(2) == "u"
