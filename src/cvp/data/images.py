"""The image classification sets: CIFAR-10 / CIFAR-100, DTD, RESISC45, ImageNet-R, ISIC 2019 and EyePACS.

ImageTask holds what they share: RGB images and integer labels from two columns of an HF dataset, and a pair of
transforms (train, eval) that map a list of images to pixel_values. The default pair is the ViT-B/16 processor for
both (resize to 224 and its normalisation, no augmentation). A new set is a subclass with its splits and, where they
differ, its columns and transforms, plus a REGISTRY line in cvp.data.base.

    dm = CIFAR(n_classes=100, image_size=32, split="random").setup(seed)
"""
from functools import cache
from pathlib import Path

import datasets
import numpy as np
import torch
import torchvision.transforms as T
from torchvision.transforms import v2
from transformers import AutoImageProcessor

from cvp.data.base import TaskData

DATA = Path(__file__).resolve().parents[3] / "data"
VIT_B = "google/vit-base-patch16-224"
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


@cache
def vit_b_processor():
    return AutoImageProcessor.from_pretrained(VIT_B, use_fast=True)


class ViTB:
    """Images -> pixel_values through the ViT-B/16 processor."""

    def __call__(self, images):
        return vit_b_processor()(images, return_tensors="pt")["pixel_values"]


class Each:
    """Images -> pixel_values: one torchvision transform per image, stacked."""

    def __init__(self, tfm):
        self.tfm = tfm

    def __call__(self, images):
        return torch.stack([self.tfm(img) for img in images])


class ImageTask(TaskData):
    """Rows with an image column and an integer label column; n_classes classes."""

    image_col, label_col = "image", "label"
    n_classes = 0

    def __init__(self, batch_size: int = 16, num_workers: int = 4):
        super().__init__(batch_size, num_workers)
        self.train_tfm, self.eval_tfm = self.transforms()

    def transforms(self) -> tuple:
        """(train, eval) transforms: images -> pixel_values."""
        return ViTB(), ViTB()

    def labels(self, batch: dict) -> torch.Tensor:
        return torch.tensor(batch[self.label_col], dtype=torch.long)

    def preprocess(self, batch: dict, train: bool) -> dict:
        images = [img.convert("RGB") if img.mode != "RGB" else img for img in batch[self.image_col]]
        return {"pixel_values": (self.train_tfm if train else self.eval_tfm)(images), "labels": self.labels(batch)}


# ── CIFAR ────────────────────────────────────────────────────────────────────

HOLD_PER_CLASS = 1000   # CIFAR's stratified splits: images per class held out (10,000 in all on CIFAR-10)
CIFAR_SOURCES = {   # HF name, revision, label column
    10: ("uoft-cs/cifar10", "0b2714987fa478483af9968de7c934580d0bb9a2", "label"),
    100: ("uoft-cs/cifar100", "aadb3af77e9048adbea6b47c21a81e47dd092ae5", "fine_label")}
CIFAR_STATS = {10: ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    100: ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762))}   # per-channel mean, std of the training images


def cifar32_transforms(n_classes: int) -> tuple:
    """(train, eval) torchvision transforms of 32 px CIFAR: flip + crop(32, padding 4) in training, then the
    dataset's per-channel normalisation."""
    norm = [T.ToTensor(), T.Normalize(*CIFAR_STATS[n_classes])]
    return T.Compose([T.RandomHorizontalFlip(), T.RandomCrop(32, padding=4), *norm]), T.Compose(norm)


class CIFAR(ImageTask):
    """CIFAR-10 or CIFAR-100: the official 10,000 test images, and a validation split held out of the 50,000
    training images by `split`:

        random              train_test_split(test_size=0.2): 40,000 / 10,000 rows in its own order
        stratified          hold_per_class images per class, a prefix of one seeded permutation per class (classes in
                            order); train and validation rows in class-by-class order
        stratified_sorted   the same draw, train and validation rows in dataset order

    The split's seed is the training seed of setup(seed), or split_seed when given (SUQ's split: 42). image_size 32:
    cifar32_transforms; 224: the ViT-B/16 processor, no augmentation.
    """

    image_col = "img"

    def __init__(self, n_classes: int, image_size: int, split: str, split_seed: int | None = None,
            hold_per_class: int = HOLD_PER_CLASS, batch_size: int = 16, num_workers: int = 4):
        if image_size not in (32, 224) or split not in ("random", "stratified", "stratified_sorted"):
            raise ValueError(f"image_size {image_size} (32 / 224), split {split!r}")
        self.n_classes, self.image_size, self.split = n_classes, image_size, split
        self.split_seed, self.hold_per_class = split_seed, hold_per_class
        self.source, self.revision, self.label_col = CIFAR_SOURCES[n_classes]
        super().__init__(batch_size, num_workers)

    def transforms(self) -> tuple:
        if self.image_size == 224:
            return ViTB(), ViTB()
        return tuple(Each(t) for t in cifar32_transforms(self.n_classes))

    def splits(self, seed: int) -> tuple:
        ds = datasets.load_dataset(self.source, revision=self.revision)
        seed = seed if self.split_seed is None else self.split_seed
        if self.split == "random":
            split = ds["train"].train_test_split(test_size=0.2, seed=seed)
            return split["train"], split["test"], ds["test"]
        rng = torch.Generator().manual_seed(seed)
        labels = ds["train"][self.label_col]
        train_idx, val_idx = [], []
        for c in range(self.n_classes):
            idx = [i for i, y in enumerate(labels) if y == c]
            idx = [idx[k] for k in torch.randperm(len(idx), generator=rng).tolist()]
            val_idx += idx[:self.hold_per_class]
            train_idx += idx[self.hold_per_class:]
        if self.split == "stratified_sorted":
            train_idx, val_idx = sorted(train_idx), sorted(val_idx)
        return ds["train"].select(train_idx), ds["train"].select(val_idx), ds["test"]


# ── fine-tuning sets with their own splits ───────────────────────────────────

class DTD(ImageTask):
    """Describable Textures (jxie/dtd), 47 classes: the official train / validation / test split (1,880 each)."""

    n_classes = 47

    def splits(self, seed: int) -> tuple:
        ds = datasets.load_dataset("jxie/dtd")
        return ds["train"], ds["validation"], ds["test"]


class RESISC45(ImageTask):
    """NWPU-RESISC45 remote-sensing scenes (timm/resisc45), 45 classes: the official split (18,900 / 6,300 /
    6,300)."""

    n_classes = 45

    def splits(self, seed: int) -> tuple:
        ds = datasets.load_dataset("timm/resisc45")
        return ds["train"], ds["validation"], ds["test"]


class ImageNetR(ImageTask):
    """ImageNet-R (axiong/imagenet-r, one HF split of 30,000 images) split 80 / 10 / 10 with seed 42.

    n_classes 200: every class, labelled by its rank among the sorted class names. 100: SUQ's subset
    (examples/prepare_dataset.py): np.random.seed(42) draws 100 of the 200 sorted class names, the kept images are
    labelled in draw order and shuffled (seed 42) before the split.
    """

    def __init__(self, n_classes: int, batch_size: int = 16, num_workers: int = 4):
        if n_classes not in (100, 200):
            raise ValueError(f"n_classes={n_classes}; expected 200 (all) or 100 (SUQ's seed-42 draw)")
        self.n_classes = n_classes
        super().__init__(batch_size, num_workers)

    def splits(self, seed: int) -> tuple:
        ds = datasets.load_dataset("axiong/imagenet-r")
        class_names = sorted(set(ds["test"]["class_name"]))
        if self.n_classes == 100:
            np.random.seed(42)
            drawn = [class_names[i] for i in np.random.choice(list(range(len(class_names))), size=100, replace=False)]
            self.class_to_idx = {name: i for i, name in enumerate(drawn)}
            names = ds["test"]["class_name"]
            pool = ds["test"].select([i for i, n in enumerate(names) if n in self.class_to_idx]).shuffle(seed=42)
        else:
            self.class_to_idx = {name: i for i, name in enumerate(class_names)}
            pool = ds["test"]
        split = pool.train_test_split(test_size=0.2, seed=42)
        test_val = split["test"].train_test_split(test_size=0.5, seed=42)
        return split["train"], test_val["train"], test_val["test"]

    def labels(self, batch: dict) -> torch.Tensor:
        return torch.tensor([self.class_to_idx[n] for n in batch["class_name"]], dtype=torch.long)


# ── medical sets ─────────────────────────────────────────────────────────────

CNN_SIZE = 224
CNN_CROP_SCALE = (0.5, 1.0)


class Medical(ImageTask):
    """A medical set packed under data/<NAME>/hf (train / validation / test; image / label / image_id).

    transform "vit": the ViT-B/16 processor; "cnn" (a ResNet trained from scratch): in training a RandomResizedCrop
    over CNN_CROP_SCALE of the stored 384 px square plus horizontal and vertical flips (these images have no canonical
    orientation), in evaluation the whole square resized to 224; ImageNet normalisation.
    """

    NAME = ""

    def __init__(self, transform: str = "vit", batch_size: int = 16, num_workers: int = 4):
        if transform not in ("vit", "cnn"):
            raise ValueError(f"transform {transform!r} (vit / cnn)")
        self.transform = transform
        super().__init__(batch_size, num_workers)

    def transforms(self) -> tuple:
        if self.transform == "vit":
            return ViTB(), ViTB()
        tail = [v2.ToImage(), v2.ToDtype(torch.float32, scale=True), v2.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
        train = v2.Compose([v2.RandomResizedCrop(CNN_SIZE, scale=CNN_CROP_SCALE, antialias=True),
            v2.RandomHorizontalFlip(), v2.RandomVerticalFlip(), *tail])
        return Each(train), Each(v2.Compose([v2.Resize((CNN_SIZE, CNN_SIZE), antialias=True), *tail]))

    def splits(self, seed: int) -> tuple:
        ds = datasets.load_from_disk(str(DATA / self.NAME / "hf"))
        return ds["train"], ds["validation"], ds["test"]


class ISIC2019(Medical):
    """ISIC 2019 dermatoscopy, 8 classes: train / validation a class-stratified 90 / 10 split of the 25,331 training
    images (22,799 / 2,532), test the 6,191 official test images of the 8 classes (the 2,047 UNK test images are the
    packed "unk" split, not loaded here)."""

    NAME, n_classes = "isic2019", 8


class EyePACS(Medical):
    """Kaggle EyePACS diabetic retinopathy, 5 ICDR grades: the RETINA split (35,126 / 10,906 / 42,670)."""

    NAME, n_classes = "eyepacs", 5
