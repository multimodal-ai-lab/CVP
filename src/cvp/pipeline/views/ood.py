"""OOD as a view (fidelity only): the model's test set replaced by an OOD set.

view(ad, set) is the adapter copy whose test images are the OOD images through the ID test set's own transform; the
labels are placeholders. The captures live in <report dir>/ood_<set>/ (the MAP and the MC reference with its draws,
no MC-m curve). The reports are unlabelled and named ood_<set>_seed<N>.json. The fits are the model's own, never
refitted. The sets: SVHN's test split, the other CIFAR test set, and the MedMNIST dermamnist and pathmnist test
splits. A new set is one LOADERS entry.

    uv run -m cvp.pipeline.run --models cifar10_resnet20_ivon --seeds 0 --view ood:svhn --steps capture score
"""
import copy

import datasets as hf
import numpy as np
import torch
from torch.utils.data import Dataset

from cvp.pipeline import views
from cvp.pipeline.adapters.cnn import CNNAdapter, test_dataset
from cvp.pipeline.adapters.vit import ViTAdapter
from cvp.pipeline.config import OOD_STREAM

NO_CURVE   = ((), 0)   # the view's MC-m curve: none
ID_DATASETS = ("cifar10", "cifar100")   # the ID datasets with OOD sets (their CNNs and ViTs)
HF_CIFAR = {"cifar10": "cifar10", "cifar100": "uoft-cs/cifar100"}   # hub names of the CIFAR sets (the ViTs' route)
MEDMNIST_REPO = ("albertvillanova/medmnist-v2", "f6dd981c7400b3e3738bde12ff948b7cc8f0d623")   # (HF repo, revision)


class ImageOnly(Dataset):
    """An HF image dataset served as (transform(image), -1), the (image, label) tuple of a test set; the label is a
    placeholder, OOD labels are never read."""

    def __init__(self, dataset, transform):
        self.dataset, self.transform = dataset, transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.transform(self.dataset[idx]["image"].convert("RGB")), -1


class MedMNIST(Dataset):
    """A MedMNIST v2 test split (28 x 28 RGB, CC BY 4.0) served as (transform(image), -1): each image upsampled to
    `size` px (bicubic) before the ID model's own transform, so a 32 px CIFAR model sees it at its input size.
    Far-OOD medical images: dermamnist (dermatoscopy, 2,005 test images), pathmnist (colon pathology, 7,180).
    The npz is MedMNIST's own release file (Zenodo record 6496656) as mirrored on the HF hub (MEDMNIST_REPO): the
    same bytes (sha256) as the data/medmnist/<name>.npz copy."""

    def __init__(self, name: str, transform, size: int = 32):
        from huggingface_hub import hf_hub_download
        repo, revision = MEDMNIST_REPO
        path = hf_hub_download(repo, f"data/{name}.npz", repo_type="dataset", revision=revision)
        with np.load(path) as z:
            self.images = z["test_images"]
        self.transform, self.size = transform, size

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        from PIL import Image
        img = Image.fromarray(self.images[idx]).convert("RGB").resize((self.size, self.size), Image.BICUBIC)
        return self.transform(img), -1


class Unlabelled(Dataset):
    """A labelled test set served as (image, -1)."""

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx][0], -1


def hub(name: str, transform) -> ImageOnly:
    """A CIFAR test set from the hub through `transform`."""
    return ImageOnly(hf.load_dataset(HF_CIFAR[name], split="test").rename_column("img", "image"), transform)


def id_dataset(ad) -> str:
    if isinstance(ad, CNNAdapter):
        return ad.dataset
    if isinstance(ad, ViTAdapter):
        return ad.H.DATASET
    raise NotImplementedError(f"{ad.model}: no OOD view (the CIFAR CNNs and the CIFAR-100 ViTs have one)")


def id_transform(ad, seed: int):
    """The transform object of the ID test set: a CNN's test.transform; the ViTs' 32 px CIFAR eval transform,
    checked to reproduce the first 16 cached test images through the hub route."""
    if isinstance(ad, CNNAdapter):
        return ad.test_images(seed).transform
    from cvp.data.images import cifar32_transforms
    tfm = cifar32_transforms(100)[1]
    own = hub(ad.H.DATASET, tfm)
    if not torch.equal(torch.stack([own[i][0] for i in range(16)]), ad.test_images(seed).x[:16]):
        raise RuntimeError(f"{ad.model}: the hub images through the eval transform differ from the cached test set")
    return tfm


def cifar(name: str):
    """The loader of a CIFAR test set: a CNN's torchvision set with the ID transform, a ViT's from the hub."""
    def load(ad, tfm) -> Dataset:
        if not isinstance(ad, CNNAdapter):
            return hub(name, tfm)
        ds = copy.copy(test_dataset(name))
        ds.transform = tfm
        return Unlabelled(ds)
    return load


LOADERS = {   # OOD set -> loader(the base adapter, the ID transform) -> Dataset of (image, -1): one entry per new set
    "svhn": lambda ad, tfm: ImageOnly(hf.load_dataset("ufldl-stanford/svhn", "cropped_digits", split="test"), tfm),
    "cifar10": cifar("cifar10"),
    "cifar100": cifar("cifar100"),
    "dermamnist": lambda ad, tfm: MedMNIST("dermamnist", tfm),
    "pathmnist": lambda ad, tfm: MedMNIST("pathmnist", tfm),
}
SETS = {d: tuple(n for n in LOADERS if n != d) for d in ID_DATASETS}   # ID dataset -> its OOD sets (all but itself)


def view(ad, name: str):
    """The adapter copy whose test set is OOD set `name` (module docstring)."""
    sets = SETS.get(id_dataset(ad))
    if sets is None or name not in sets:
        raise ValueError(f"{ad.model}: OOD set {name!r} not in {sets}")
    cache = {}

    def test_images(seed: int) -> Dataset:   # every seed shares the one ID test set, so one OOD set
        if "set" not in cache:
            cache["set"] = LOADERS[name](ad, id_transform(ad, seed))
        return cache["set"]
    return views.derive(ad, views.View(f"ood_{name}", False, OOD_STREAM, NO_CURVE), test_images=test_images)
