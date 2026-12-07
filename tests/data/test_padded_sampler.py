"""PaddedSampler must never hand out an index past the end of its split.

It pads the last batch so every batch is full, and the eval accumulators drop the
duplicates by question_id. The pad is (batch_size - size % batch_size) % batch_size,
which EXCEEDS the split whenever the split is shorter than one batch — the old
`range(self.pad)` then indexed past the end and the DataLoader raised IndexError.
Production splits are far larger than a batch, so only a truncated (smoke) run
reached it.
"""

import pytest

from cvp.data.base import PaddedSampler


@pytest.mark.parametrize(
    ("size", "batch"),
    [
        (64, 256),    # the smoke case: pad 192 > size, wrapped three times
        (64, 512),    # pad 448 > size
        (1, 8),       # degenerate: one example, pad 7
        (10, 4),      # pad 2 < size, the ordinary case
        (256, 256),   # exact multiple: no padding at all
        (1000, 128),
    ],
)
def test_indices_stay_in_range_and_fill_every_batch(size: int, batch: int):
    indices = list(PaddedSampler(size, batch))

    assert all(0 <= i < size for i in indices), "index past the end of the split"
    assert len(indices) == len(PaddedSampler(size, batch)), "__len__ disagrees with __iter__"
    assert len(indices) % batch == 0, "last batch is not full"
    # Every real example is still visited, and exactly the pad is duplicated.
    assert set(indices) == set(range(size))
    assert len(indices) - size == PaddedSampler(size, batch).pad


def test_padding_is_a_prefix_when_it_fits():
    """The ordinary case keeps its old behaviour: pad from the start of the split."""
    assert list(PaddedSampler(10, 4)) == list(range(10)) + [0, 1]
