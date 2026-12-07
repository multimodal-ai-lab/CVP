"""CIFAR-100 (cvp.data.images.CIFAR): the 224 px setting is byte-identical to its reference, and 32 px keeps the split.

The reference hashes were recorded from the 224 path without the image_size option, so
the first test fails if the default preprocessing ever drifts.
"""
import hashlib

import pytest
import torch

from cvp.data.base import task_data

REF_224 = {
    "train_pixels": "b5eaf781448a3da2", "train_labels": "dea74bf304c95f57",
    "val_pixels": "466ed28d7e7da9b1", "val_labels": "75dc2a721a4c45a8", "val_ids": "fece8d601cd4c902",
}


def _h(x: torch.Tensor) -> str:
    return hashlib.sha256(x.numpy().tobytes()).hexdigest()[:16]


def _first_batches(image_size: int):
    dm = task_data({224: "cifar100_224", 32: "cifar100"}[image_size], batch_size=8, num_workers=0).setup(0)
    torch.manual_seed(0)
    return dm, next(iter(dm.train_loader())), next(iter(dm.eval_loader(dm.val)))


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_224_default_is_byte_identical():
    _, tb, vb = _first_batches(224)
    got = {
        "train_pixels": _h(tb["pixel_values"]), "train_labels": _h(tb["labels"]),
        "val_pixels": _h(vb["pixel_values"]), "val_labels": _h(vb["labels"]), "val_ids": _h(vb["question_ids"]),
    }
    assert got == REF_224


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_32_path_same_split_and_labels():
    dm224, tb224, vb224 = _first_batches(224)
    dm32, tb32, vb32 = _first_batches(32)
    assert tb32["pixel_values"].shape == (8, 3, 32, 32)
    # Same seed, same split: the shuffled train order and the val rows/ids agree across sizes.
    assert torch.equal(tb32["labels"], tb224["labels"])
    assert torch.equal(vb32["labels"], vb224["labels"])
    assert torch.equal(vb32["question_ids"], vb224["question_ids"])
    assert dm32.train["fine_label"] == dm224.train["fine_label"]
    assert dm32.val["fine_label"] == dm224.val["fine_label"]
    # Eval transform is deterministic and roughly standardised.
    assert torch.equal(next(iter(dm32.eval_loader(dm32.val)))["pixel_values"], vb32["pixel_values"])
    assert vb32["pixel_values"].abs().mean() < 3.0
