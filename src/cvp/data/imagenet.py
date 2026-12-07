"""The ImageNet sets of the ResNet-50 runs, read from packed image folders.

A folder <root>/ is packed into <root>.bytes (every JPEG's bytes back to back, in sorted relative-path order) and
<root>.index.npz (relative paths + byte offsets), so a 50k-image folder costs two inodes. list_images(root) returns
the sorted paths a listing of the folder gave, open_image(path) decodes the stored bytes as Image.open(path) decoded
the file; each process maps a pack on first use. FlatDirDataset serves the validation images at the fold's indices
with their labels, TrainSubsetDataset the train subset with a stable id per image, imagenet_transform the eval
transform (resize 256, centre crop 224). The paths are relative to the repo root.

    test = FlatDirDataset(REPO / VAL_DIR, load_val_labels(REPO / VAL_LABELS), json.loads((REPO / TEST_IDX).read_text()),
        imagenet_transform())
"""
import io
import os
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

_PACKS: dict[str, tuple[np.memmap, dict[str, tuple[int, int]]]] = {}   # pack root -> (bytes, rel -> span)
_ROOT_OF: dict[str, str] = {}                                          # image dir -> its pack root


def pack_dir(root) -> int:
    """Write <root>.bytes and <root>.index.npz from every *.JPEG under root; returns the image count."""
    base = Path(root)
    rels = sorted(str(p.relative_to(base)) for p in base.rglob("*.JPEG"))
    offsets = np.zeros(len(rels) + 1, dtype=np.int64)
    with open(f"{os.path.abspath(root)}.bytes", "wb") as f:
        for i, rel in enumerate(rels):
            data = (base / rel).read_bytes()
            f.write(data)
            offsets[i + 1] = offsets[i] + len(data)
    np.savez(f"{os.path.abspath(root)}.index.npz", rel=np.array(rels), offset=offsets)
    return len(rels)


def is_packed(root) -> bool:
    return os.path.exists(f"{os.path.abspath(root)}.index.npz")


def _load(root: str):
    if root not in _PACKS:
        with np.load(f"{root}.index.npz") as z:
            rels, off = z["rel"].tolist(), z["offset"]
        spans = {r: (int(off[i]), int(off[i + 1])) for i, r in enumerate(rels)}
        _PACKS[root] = (np.memmap(f"{root}.bytes", dtype=np.uint8, mode="r"), spans)
    return _PACKS[root]


def _locate(path) -> tuple[str, str]:
    """(pack root, relative path) of an image path; the dir -> root lookup is cached, so it stats once per dir."""
    path = os.path.abspath(path)
    d = os.path.dirname(path)
    if d not in _ROOT_OF:
        root = d
        while not os.path.exists(f"{root}.index.npz"):
            if root == os.path.dirname(root):
                raise FileNotFoundError(f"{path} lies in no packed folder")
            root = os.path.dirname(root)
        _ROOT_OF[d] = root
    root = _ROOT_OF[d]
    return root, os.path.relpath(path, root)


def list_images(root) -> list[Path]:
    """Every image of the packed folder root, as root / <relative path>, sorted by relative path."""
    _, spans = _load(os.path.abspath(root))
    return [Path(root) / r for r in spans]


def read_bytes(path) -> bytes:
    root, rel = _locate(path)
    blob, spans = _load(root)
    a, b = spans[rel]
    return blob[a:b].tobytes()


def open_image(path) -> Image.Image:
    return Image.open(io.BytesIO(read_bytes(path)))


SPLIT = 0   # the validation fold split (data/imagenet/split_0 .. split_4)
VAL_DIR = "data/imagenet/val"
VAL_LABELS = "data/imagenet/ILSVRC2012_validation_ground_truth.txt"
VAL_IDX = f"data/imagenet/split_{SPLIT}/validate_indices.json"
TEST_IDX = f"data/imagenet/split_{SPLIT}/test_indices.json"
TRAIN_SUBSET_DIR = "data/imagenet/train_subset"


def imagenet_transform():
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def load_val_labels(path) -> list[int]:
    """The 0-based class of every validation image, in file order."""
    return [int(line.strip()) - 1 for line in Path(path).read_text().strip().splitlines()]


class FlatDirDataset(Dataset):
    """(image, label) of the validation images at `indices` (all when None), in that order."""

    def __init__(self, val_dir, labels: list[int], indices: list[int] | None = None, transform=None):
        paths = list_images(val_dir)
        if len(paths) != len(labels):
            raise ValueError(f"Found {len(paths)} images but {len(labels)} labels.")
        if indices is not None:
            paths = [paths[i] for i in indices]
            labels = [labels[i] for i in indices]
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = open_image(self.paths[idx]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, self.labels[idx]


class TrainSubsetDataset(Dataset):
    """(image, class rank of its wnid, stable id) of the train subset. The id is the image's position in the sorted
    (wnid, filename) listing, so a teacher capture and a fit on any subset of the folder name the same image."""

    def __init__(self, root, indices: list[int] | None = None, transform=None):
        paths = list_images(root)   # sorted (wnid, filename)
        wnids = sorted({q.parent.name for q in paths})
        rank = {w: i for i, w in enumerate(wnids)}
        self.all_paths = paths
        self.ids = list(range(len(paths))) if indices is None else list(indices)
        self.paths = [paths[i] for i in self.ids]
        self.labels = [rank[q.parent.name] for q in self.paths]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = open_image(self.paths[idx]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, self.labels[idx], self.ids[idx]
