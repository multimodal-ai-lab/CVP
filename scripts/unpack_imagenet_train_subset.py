"""Unpack a class-balanced SUBSET of ImageNet train from the shared tar.

The label-free fits need unlabelled train inputs only, so PER_CLASS images per synset suffice. The script streams
the outer tar once and takes the first PER_CLASS members of each synset's inner tar (deterministic, no stored list).
It writes no labels: the val labels use the devkit order, a different permutation from sorted wnids.
It packs the folder into <out>.bytes + <out>.index.npz (cvp.data.imagenet.packed): read it with list_images.

    uv run scripts/unpack_imagenet_train_subset.py
    uv run scripts/unpack_imagenet_train_subset.py --per_class 30 --out data/imagenet/train_subset30   # a 30 k pool
"""
import argparse
import shutil
import tarfile
import time
from pathlib import Path

from cvp.data.imagenet import is_packed, pack_dir

# ══════════════════════════════════════════════════════════════════════════════
# HYPERPARAMETERS — edit before running
# ══════════════════════════════════════════════════════════════════════════════

TAR       = Path("data/imagenet/ILSVRC2012_img_train.tar")   # repo-relative: a link to the ImageNet train tar
OUT       = Path("data/imagenet/train_subset")   # <wnid>/<name>.JPEG, ImageFolder-shaped
PER_CLASS = 10          # images per synset; 10 -> 10,000 images (~1.1 GiB, ~11 k inodes)
                        # 10 (the distillation pool) / 20 (a 20 k pool) / 1 (a smoke test)
REPORT_EVERY = 50       # progress line every this many synsets

# ══════════════════════════════════════════════════════════════════════════════


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per_class", type=int, default=PER_CLASS)
    parser.add_argument("--out", type=Path, default=OUT, help="repo-relative ImageFolder root to write")
    args = parser.parse_args()
    per_class = args.per_class
    out = Path(__file__).resolve().parents[1] / args.out
    if is_packed(out):
        raise SystemExit(f"{out} is already packed")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n_cls = n_img = n_bytes = 0
    # stream mode: the outer tar is read once, front to back, without building a member index
    with tarfile.open(Path(__file__).resolve().parents[1] / TAR, mode="r|") as outer:
        for member in outer:
            if not member.name.endswith(".tar"):
                continue
            wnid = member.name.split("/")[-1][:-4]
            dest = out / wnid
            existing = sorted(dest.glob("*.JPEG")) if dest.exists() else []
            if len(existing) >= per_class:
                n_cls += 1
                n_img += len(existing)
                continue
            dest.mkdir(parents=True, exist_ok=True)
            stream = outer.extractfile(member)
            with tarfile.open(fileobj=stream, mode="r|") as inner:
                taken = 0
                for img in inner:
                    if taken >= per_class:
                        break
                    if not img.name.endswith(".JPEG"):
                        continue
                    data = inner.extractfile(img).read()
                    (dest / Path(img.name).name).write_bytes(data)
                    taken += 1
                    n_bytes += len(data)
            n_cls += 1
            n_img += taken
            if n_cls % REPORT_EVERY == 0:
                el = time.time() - t0
                print(f"  {n_cls}/1000 synsets, {n_img} images, {n_bytes / 1024**3:.2f} GiB  "
                    f"[{el / 60:.1f} min elapsed, ETA {el / n_cls * (1000 - n_cls) / 60:.1f} min]",
                    flush=True)
    print(f"{n_cls} synsets, {n_img} images, {n_bytes / 1024**3:.2f} GiB, "
        f"-> {out}  [{(time.time() - t0) / 60:.1f} min]", flush=True)
    print(f"packed {pack_dir(out)} images into {out}.bytes", flush=True)
    shutil.rmtree(out)


if __name__ == "__main__":
    main()
