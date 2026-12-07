"""Metrics for selective prediction and calibration on per-example accuracies and confidences.

A metric's ``compute(accuracies, confidences)`` (``AURC``, ``ExpectedCalibrationError``,
``AdaptiveCalibrationError``, ``CoverageAtRisk``) reads 1-D tensors of per-example accuracies and confidences;
``compute_vqav2_accuracy`` gives the per-example VQAv2 score.
"""
import itertools

import torch

# ---------------------------------------------------------------------------
# Accuracy helpers
# ---------------------------------------------------------------------------

def compute_vqav2_accuracy(predictions: torch.Tensor, soft_labels: torch.Tensor) -> torch.Tensor:
    """Per-sample VQAv2 accuracy scores in [0, 100]."""
    return 100 * soft_labels[torch.arange(predictions.shape[0]), torch.argmax(predictions, dim=-1)]


# ---------------------------------------------------------------------------
# Sorting / risk helpers (pure functions)
# ---------------------------------------------------------------------------

def sort_by_confidence(accuracies: torch.Tensor, confidences: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Sort accuracies and confidences by *descending* confidence."""
    sorted_confidences, sorted_indices = torch.sort(confidences, descending=True, stable=True)
    return accuracies[sorted_indices], sorted_confidences


TIE_TOL = 1e-6   # confidences closer than this are one group; see group_boundaries()


def group_boundaries(sorted_confidences: torch.Tensor, tol: float = TIE_TOL) -> torch.Tensor:
    """-> mask of the last index in each run of equal confidences (input sorted descending).

    A selective classifier accepts every example with confidence >= tau, so examples sharing
    a confidence are admitted together: no threshold splits a tie group. Only the states
    after a whole group has been admitted are reachable, and those are the last index of
    each run.

    Keeping the intermediate indices makes the metric depend on the order tied examples
    happen to sit in the file — reproducibly, since the sort is stable, but arbitrarily.
    """
    return torch.cat([
        torch.diff(sorted_confidences) < -tol,
        torch.tensor([True], dtype=torch.bool, device=sorted_confidences.device),
    ])


def compute_risk_coverage(
    accuracies: torch.Tensor, confidences: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Empirical risk and coverage at all confidence levels.

    Returns:
        (empirical_risks, coverages, sorted_confidences) — all length N.
    """
    accuracies_sorted, confidences_sorted = sort_by_confidence(accuracies, confidences)
    n = len(accuracies_sorted)
    sample_counts = torch.arange(1, n + 1, dtype=accuracies_sorted.dtype, device=accuracies_sorted.device)
    coverages = sample_counts / n
    empirical_risks = 1 - torch.cumsum(accuracies_sorted, dim=0) / sample_counts
    return empirical_risks, coverages, confidences_sorted


# ---------------------------------------------------------------------------
# Metric classes (pure compute, no TorchMetrics inheritance)
# ---------------------------------------------------------------------------

class AURC:
    def compute(self, accuracies: torch.Tensor, confidences: torch.Tensor) -> torch.Tensor:
        empirical_risks, coverages, conf_sorted = compute_risk_coverage(accuracies, confidences)
        # Integrate over reachable coverages only, the same restriction CoverageAtRisk
        # applies. Without it a tie group contributes interior points that no threshold can
        # produce, and their order — hence the area — comes from the input ordering.
        keep = group_boundaries(conf_sorted)
        return 100 * torch.trapezoid(empirical_risks[keep], coverages[keep])


class ExpectedCalibrationError:
    def __init__(self, n_bins: int = 15):
        self.n_bins = n_bins

    def compute(self, accuracies: torch.Tensor, confidences: torch.Tensor) -> torch.Tensor:
        bin_edges = torch.linspace(0, 1, self.n_bins + 1)

        def calibration_error(bin_lower, bin_upper):
            in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
            bin_acc = accuracies[in_bin].mean().nan_to_num()
            bin_conf = confidences[in_bin].mean().nan_to_num()
            weight = in_bin.float().mean()
            return weight * (bin_acc - bin_conf).abs()

        return 100 * sum(calibration_error(lo, hi) for lo, hi in itertools.pairwise(bin_edges))


class AdaptiveCalibrationError:
    """ECE with equal-count bins instead of equal-width bins."""

    def __init__(self, n_bins: int = 15):
        self.n_bins = n_bins

    def compute(self, accuracies: torch.Tensor, confidences: torch.Tensor) -> torch.Tensor:
        sorted_conf, sort_idx = torch.sort(confidences, stable=True)
        sorted_acc = accuracies[sort_idx]
        bin_boundaries = torch.linspace(0, len(sorted_conf), self.n_bins + 1).long()

        def calibration_error(lo, hi):
            if hi <= lo:
                return torch.tensor(0.0, device=accuracies.device)
            bin_acc = sorted_acc[lo:hi].mean()
            bin_conf = sorted_conf[lo:hi].mean()
            weight = (hi - lo) / len(accuracies)
            return weight * (bin_acc - bin_conf).abs()

        return 100 * sum(
            calibration_error(int(bin_boundaries[i]), int(bin_boundaries[i + 1]))
            for i in range(self.n_bins)
        )


class CoverageAtRisk:
    def __init__(self, risk_levels: list[float]):
        self.risk_levels = risk_levels

    def compute(self, accuracies: torch.Tensor, confidences: torch.Tensor) -> dict[str, torch.Tensor]:
        risks, coverages, conf_sorted = compute_risk_coverage(accuracies, confidences)
        keep = group_boundaries(conf_sorted)
        filtered_risks = risks[keep]
        filtered_coverages = coverages[keep]

        def find_coverage(risk_level: float) -> torch.Tensor:
            below = filtered_risks < risk_level
            if not below.any():
                return torch.tensor(0.0, device=accuracies.device)
            return 100 * filtered_coverages[below.nonzero()[-1].item()]

        return {f"C@{r}": find_coverage(r) for r in self.risk_levels}
