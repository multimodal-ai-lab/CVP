"""cvp.data.imagenet: a packed folder lists and decodes exactly like the loose one."""
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from cvp.data.imagenet import is_packed, list_images, open_image, pack_dir, read_bytes


def _write_jpegs(root, rels):
    rng = np.random.default_rng(0)
    for rel in rels:
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        size = tuple(int(s) for s in rng.integers(20, 60, 2))
        Image.fromarray(rng.integers(0, 256, (*size, 3), dtype=np.uint8)).save(p, quality=90)


class _Pixels(Dataset):
    def __init__(self, paths, opener):
        self.paths, self.opener = paths, opener

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return torch.from_numpy(np.asarray(self.opener(self.paths[i]).convert("RGB").resize((16, 16))).copy())


def test_flat_folder_lists_and_decodes_like_the_loose_one(tmp_path):
    root = tmp_path / "val"
    _write_jpegs(root, [f"ILSVRC2012_val_{i:08d}.JPEG" for i in (3, 1, 10, 2)])
    loose = sorted(root.glob("*.JPEG"))
    assert not is_packed(root)
    assert pack_dir(root) == 4 and is_packed(root)
    assert list_images(root) == loose
    for p in loose:
        assert read_bytes(p) == p.read_bytes()
        assert np.array_equal(np.asarray(open_image(p)), np.asarray(Image.open(p)))


def test_nested_folder_keeps_the_wnid_filename_order(tmp_path):
    root = tmp_path / "train_subset"
    _write_jpegs(root, [f"{w}/{w}_{n}.JPEG" for w in ("n02000000", "n01000000") for n in (12, 3)])
    pack_dir(root)
    wnids = sorted(d.name for d in root.iterdir() if d.is_dir())
    assert list_images(root) == [q for w in wnids for q in sorted((root / w).glob("*.JPEG"))]


def test_shuffled_worker_loader_matches_the_loose_folder(tmp_path):
    root = tmp_path / "val"
    _write_jpegs(root, [f"ILSVRC2012_val_{i:08d}.JPEG" for i in range(1, 41)])
    pack_dir(root)
    paths = list_images(root)
    batches = []
    for opener in (Image.open, open_image):
        g = torch.Generator().manual_seed(0)
        batches.append(list(DataLoader(_Pixels(paths, opener), 8, shuffle=True, num_workers=2, generator=g)))
    for a, b in zip(*batches):
        assert torch.equal(a, b)
