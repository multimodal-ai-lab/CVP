"""The seed-0 lr grid: its extension rule (fitting._edge_step: a winner counts only with two fitted rungs of the rounded
1 / 3 x 10^n ladder on each side), its admissible winner (fitting.winner: below the lowest diverged rung) and the
seeded rungs."""
from cvp.pipeline.fitting import _edge_step

GRID = [3e-5, 1e-4, 3e-4, 1e-3]


def test_edge_winner_extends_twice():
    assert _edge_step(GRID, 1e-3) == 3e-3
    assert _edge_step(GRID + [3e-3], 1e-3) == 1e-2
    assert _edge_step(GRID + [3e-3, 1e-2], 1e-3) is None


def test_one_rung_short_extends():
    assert _edge_step(GRID, 3e-4) == 3e-3
    assert _edge_step(GRID + [3e-3], 3e-4) is None
    assert _edge_step(GRID, 1e-4) == 1e-5
    assert _edge_step([1e-5] + GRID, 3e-5) == 3e-6


def test_single_lr_never_extends():
    assert _edge_step([1e-2], 1e-2) is None


def _grid(losses: dict) -> dict:
    """The grid record of fitting._fit_lr over losses {lr: best holdout}, in that order."""
    from types import SimpleNamespace

    import torch

    from cvp.pipeline import fitting
    method = SimpleNamespace(name="pend2_n300", fit_one=lambda ad, lr, *a: ({"best_holdout_nll": losses[lr],
        "best_epoch": 1, "stopped_epoch": 1, "max_epochs": 1, "n_trainable": 1}, {"lr": lr}))
    grid = {}
    job = (SimpleNamespace(model="m"), 0, torch.device("cpu"), None, None, grid)
    for lr in losses:
        assert fitting._fit_lr(method, job, lr) == {"lr": lr}
    return grid


def test_diverged_rung_never_wins():
    """A rung whose holdout loss is not finite, beyond fitting.DIVERGED (Proxy-EnD2's loss is unbounded below) or above
    twice the grid's best is kept in the record but never becomes the winner, nor does a rung above the lowest diverged
    one."""
    from cvp.pipeline.fitting import winner
    grid = _grid({1e-3: 2.0, 1e-2: -1e25, 3e-2: float("nan"), 3e-3: 1.5})
    assert winner(grid) == 3e-3
    assert grid[1e-2]["diverged"] and grid[3e-2]["diverged"] and not grid[1e-3]["diverged"]


def test_winner_is_below_the_lowest_divergence():
    import pytest

    from cvp.pipeline.fitting import winner
    assert winner(_grid({1e-3: 1.0, 3e-3: 0.9, 1e-2: 0.8, 3e-2: 2e6})) == 1e-2
    assert winner(_grid({1e-3: 1.0, 3e-3: 2e6, 1e-2: 0.8})) == 1e-3   # above a diverged rung: excluded
    assert winner(_grid({1e-3: 1.0, 3e-3: 0.9, 1e-2: 0.8})) == 1e-2
    grid = _grid({1e-3: 0.1322, 3e-3: 0.13151, 1e-2: 0.13150, 3e-2: 1.12})   # c10 ResNet-20 BDK: 1.12 > 2 x best
    assert winner(grid) == 1e-2 and grid[3e-2]["diverged"] and not grid[1e-2]["diverged"]
    assert winner(_grid({1e-3: 1.0, 3e-3: 1.9})) == 1e-3   # within twice the best: not diverged
    assert winner(_grid({1e-3: -2.0, 3e-3: -0.5, 1e-2: 0.1})) == 1e-3   # a negative best: 0.1 - (-2) > 2
    low = _grid({3e-4: 0.5, 1e-3: 0.2, 3e-3: 0.21})   # a low lr far from the best: below the best, never diverged
    assert winner(low) == 1e-3 and not low[3e-4]["diverged"]
    with pytest.raises(RuntimeError, match="no admissible lr"):
        winner(_grid({1e-3: float("inf"), 3e-3: 1.0}))   # the lowest rung diverged


def test_every_rung_starts_from_the_seed():
    """_fit_lr seeds torch's generators before each rung (fresh_rng) and records the seed."""
    from types import SimpleNamespace

    import torch

    from cvp.pipeline import fitting
    method = SimpleNamespace(name="bdk", fit_one=lambda ad, lr, *a: ({"best_holdout_nll": torch.rand(1).item(),
        "best_epoch": 1, "stopped_epoch": 1, "max_epochs": 1, "n_trainable": 1}, None))
    grid = {}
    for lr in (1e-3, 3e-3):
        torch.rand(5)   # the state before a rung does not matter
        fitting._fit_lr(method, (SimpleNamespace(model="m"), 7, torch.device("cpu"), None, None, grid), lr)
    assert grid[1e-3]["best_holdout_nll"] == grid[3e-3]["best_holdout_nll"] and grid[1e-3]["torch_seed"] == 7
