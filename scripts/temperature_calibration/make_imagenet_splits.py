#!/usr/bin/env python3
"""
Create 5 stratified, non-overlapping ImageNet validation splits.

The 50K ILSVRC val set has exactly 50 images per class (1000 classes).
Split 0 is the pre-existing split in data/imagenet/{validate,test}_indices.json
(10 per class in val, 40 per class in test).  Splits 1-4 partition those 40
per-class test images into 4 further groups of 10, so each split has a disjoint
10K validation set and a complementary 40K test set.

Output layout (all files are JSON lists of 0-based global indices):
    data/imagenet/split_0/validate_indices.json   ← copy of existing split-0 val
    data/imagenet/split_0/test_indices.json        ← copy of existing split-0 test
    data/imagenet/split_{1..4}/validate_indices.json
    data/imagenet/split_{1..4}/test_indices.json

The five validation sets are pairwise disjoint and together cover all 50K images.
"""

# ══════════════════════════════════════════════════════════════════════
# HYPERPARAMETERS
# ══════════════════════════════════════════════════════════════════════
GT_FILE         = "data/imagenet/ILSVRC2012_validation_ground_truth.txt"
VAL_IDX_FILE    = "data/imagenet/validate_indices.json"
TEST_IDX_FILE   = "data/imagenet/test_indices.json"
OUT_DIR         = "data/imagenet"
N_SPLITS        = 5          # total number of splits (split 0 already exists)
VAL_PER_CLASS   = 10         # images per class in each validation set
# ══════════════════════════════════════════════════════════════════════

import json
from collections import defaultdict
from pathlib import Path


def load_json(path: str) -> list[int]:
    with open(path) as f:
        return json.load(f)


def save_json(data: list[int], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(sorted(data), f)
    print(f"  saved {len(data):6d} indices → {path}")


def main() -> None:
    with open(GT_FILE) as fh:
        labels = [int(line.strip()) for line in fh]
    n_total = len(labels)
    print(
        f"Ground truth: {n_total} images, "
        f"{len(set(labels))} classes"
    )

    val0 = load_json(VAL_IDX_FILE)
    tst0 = load_json(TEST_IDX_FILE)
    assert set(val0).isdisjoint(set(tst0)), "split-0 val/test overlap"
    assert len(set(val0) | set(tst0)) == n_total, "split-0 doesn't cover all images"
    print(f"Split 0 (existing): {len(val0)} val, {len(tst0)} test")

    # ── group split-0 test images by class ──────────────────────────────
    by_class: dict[int, list[int]] = defaultdict(list)
    for idx in tst0:
        by_class[labels[idx]].append(idx)

    classes = sorted(by_class.keys())
    per_class_counts = [len(by_class[c]) for c in classes]
    assert min(per_class_counts) == max(per_class_counts) == (N_SPLITS - 1) * VAL_PER_CLASS, (
        f"Expected {(N_SPLITS-1)*VAL_PER_CLASS} test images per class, "
        f"got min={min(per_class_counts)} max={max(per_class_counts)}"
    )

    # ── partition each class's test images into (N_SPLITS-1) groups ─────
    # Sort within each class for determinism (no random seed dependency).
    groups: list[list[int]] = [[] for _ in range(N_SPLITS - 1)]
    for c in classes:
        imgs = sorted(by_class[c])          # deterministic order
        for k in range(N_SPLITS - 1):
            groups[k].extend(imgs[k * VAL_PER_CLASS : (k + 1) * VAL_PER_CLASS])

    # ── sanity checks ────────────────────────────────────────────────────
    all_group_idx = [idx for g in groups for idx in g]
    assert len(all_group_idx) == len(set(all_group_idx)) == len(tst0), \
        "groups don't partition the test set exactly"
    for k, g in enumerate(groups):
        assert len(g) == len(val0), f"group {k+1} has {len(g)} images, expected {len(val0)}"

    # ── write split 0 (copy existing files into the split_0/ subdir) ────
    print("\nWriting split_0 (copy of existing files):")
    save_json(val0, Path(OUT_DIR) / "split_0" / "validate_indices.json")
    save_json(tst0, Path(OUT_DIR) / "split_0" / "test_indices.json")

    # ── write splits 1-4 ─────────────────────────────────────────────────
    for k, val_k in enumerate(groups, start=1):
        test_k = sorted(set(val0) | set(all_group_idx) - set(val_k))
        assert len(test_k) == len(tst0), f"split {k} test size mismatch"
        assert set(val_k).isdisjoint(set(test_k)), f"split {k} overlap"

        print(f"\nWriting split_{k}:")
        save_json(val_k,  Path(OUT_DIR) / f"split_{k}" / "validate_indices.json")
        save_json(test_k, Path(OUT_DIR) / f"split_{k}" / "test_indices.json")

    # ── cross-split non-overlap check ────────────────────────────────────
    all_val_sets = [set(val0)] + [set(g) for g in groups]
    for i in range(N_SPLITS):
        for j in range(i + 1, N_SPLITS):
            overlap = all_val_sets[i] & all_val_sets[j]
            assert not overlap, f"splits {i} and {j} share {len(overlap)} val images"
    combined = set().union(*all_val_sets)
    assert combined == set(range(n_total)), "5 val sets don't cover all 50K images"
    print(
        f"\nAll {N_SPLITS} validation sets are pairwise disjoint "
        f"and together cover all {n_total} images."
    )


if __name__ == "__main__":
    main()
