#!/usr/bin/env python3
"""
Download HuggingFace imagenet-1k validation images in streaming order and save
them to data/imagenet/val/ as ILSVRC2012_val_00000001.JPEG ... 00050000.JPEG.

The labels file (ILSVRC2012_validation_ground_truth.txt) was already fetched in
the same streaming order, so after this script the image files and labels are
correctly aligned. The folder is then packed into data/imagenet/val.bytes +
val.index.npz (cvp.data.imagenet.packed) and the loose files removed.

Run:
    uv run python scripts/_download_imagenet_val_hf.py
"""
import shutil
import time
from pathlib import Path

from cvp.data.imagenet import pack_dir

# ══════════════════════════════════════════════════════════════════════════════
# HYPERPARAMETERS
# ══════════════════════════════════════════════════════════════════════════════
HF_DATASET  = "ILSVRC/imagenet-1k"
VAL_DIR     = "data/imagenet/val"
JPEG_QUALITY = 95
LOG_EVERY    = 1000
# ══════════════════════════════════════════════════════════════════════════════

N_VAL = 50_000


def main():
    val_dir = Path(VAL_DIR)

    # Remove existing images
    if val_dir.exists():
        print(f"Removing existing contents of {val_dir} ...")
        shutil.rmtree(val_dir)
    val_dir.mkdir(parents=True)

    from datasets import load_dataset

    print(f"Streaming {HF_DATASET} validation split ...")
    ds = load_dataset(HF_DATASET, split="validation", streaming=True)

    t0 = time.time()
    count = 0
    labels = []
    for example in ds:
        labels.append(example["label"] + 1)
        img = example["image"]          # PIL Image
        fname = val_dir / f"ILSVRC2012_val_{count + 1:08d}.JPEG"
        img.convert("RGB").save(fname, format="JPEG", quality=JPEG_QUALITY)
        count += 1
        if count % LOG_EVERY == 0 or count == N_VAL:
            elapsed = time.time() - t0
            eta = elapsed / count * (N_VAL - count)
            print(
                f"  [{count:>6}/{N_VAL}]  elapsed {elapsed/60:.1f}m  ETA {eta/60:.1f}m",
                flush=True,
            )

    assert count == N_VAL, f"Expected {N_VAL} images, got {count}"
    print(f"\nDone. {count} images saved to {val_dir}/")
    print(f"packed {pack_dir(val_dir)} images into {val_dir}.bytes")
    shutil.rmtree(val_dir)
    labels_file = Path("data/imagenet/ILSVRC2012_validation_ground_truth.txt")
    labels_file.write_text("".join(f"{x}\n" for x in labels))
    print(f"wrote {len(labels)} labels (1-based, in image order) to {labels_file}")


if __name__ == "__main__":
    main()
