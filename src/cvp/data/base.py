"""TaskData, the base of every dataset: its train / validation / test splits, its preprocessing and its loaders.

A subclass implements splits(seed) and preprocess(batch, train), and sets collate where batches need more than the
default (text: dynamic padding). REGISTRY names every dataset setting; task_data(name, **kw) builds one. Also here:
the padded samplers of the eval loaders and stratified_split, the class-stratified fit / holdout draw.

    dm = task_data("dtd", batch_size=64, num_workers=0).setup(seed)
    loader = dm.eval_loader(dm.test)
"""
import importlib
import random
from functools import partial

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Sampler
from torch.utils.data.distributed import DistributedSampler

ROW_ID = "__sample_idx__"   # the column eval_view adds: the row's position in its split

REGISTRY = {   # name -> (module of cvp.data, class, options): one line per dataset setting
    "cifar10":      ("images", "CIFAR", {"n_classes": 10, "image_size": 32, "split": "stratified"}),
    "cifar100":     ("images", "CIFAR", {"n_classes": 100, "image_size": 32, "split": "random"}),
    "cifar100_224": ("images", "CIFAR", {"n_classes": 100, "image_size": 224, "split": "random"}),
    "suqcifar10":   ("images", "CIFAR", {"n_classes": 10, "image_size": 224, "split": "random", "split_seed": 42}),
    "suqcifar100":  ("images", "CIFAR", {"n_classes": 100, "image_size": 224, "split": "random", "split_seed": 42}),
    "dtd":          ("images", "DTD", {}),
    "resisc45":     ("images", "RESISC45", {}),
    "imagenetr100": ("images", "ImageNetR", {"n_classes": 100}),
    "isic2019":     ("images", "ISIC2019", {}),
    "eyepacs":      ("images", "EyePACS", {}),
    "vqav2":        ("vqa", "VQAv2", {}),
    "nlvr2":        ("vqa", "NLVR2", {}),
}


def task_data(name: str, **kw) -> "TaskData":
    """The TaskData of setting `name` (REGISTRY), its options updated by kw. Raises KeyError for an unknown name."""
    module, cls, options = REGISTRY[name]
    return getattr(importlib.import_module(f"cvp.data.{module}"), cls)(**{**options, **kw})


class TaskData:
    """One dataset: setup(seed) sets train / val / test (HF datasets) from splits(seed); preprocess(batch, train)
    turns a batch of raw rows into tensors; collate (None: torch's default) stacks the preprocessed items."""

    collate = None

    def __init__(self, batch_size: int = 16, num_workers: int = 4):
        self.batch_size, self.num_workers = batch_size, num_workers

    def splits(self, seed: int) -> tuple:
        """(train, validation, test) of the training seed `seed`."""
        raise NotImplementedError

    def preprocess(self, batch: dict, train: bool) -> dict:
        raise NotImplementedError

    def setup(self, seed: int) -> "TaskData":
        self.train, self.val, self.test = self.splits(seed)
        return self

    def with_preprocess(self, ds, train: bool):
        return ds.with_transform(partial(self.preprocess, train=train))

    def eval_view(self, ds):
        """ds under the eval preprocess, with question_ids = the row's position where the preprocess sets none, so
        the eval loops' deduplication drops only the padded rows."""
        indexed = ds.add_column(ROW_ID, list(range(len(ds))))

        def transform(batch: dict) -> dict:
            out = self.preprocess(batch, train=False)
            if "question_ids" not in out:
                out["question_ids"] = torch.tensor(batch[ROW_ID], dtype=torch.long)
            return out
        return indexed.with_transform(transform)

    def train_loader(self) -> DataLoader:
        return DataLoader(self.with_preprocess(self.train, True), batch_size=self.batch_size,
            num_workers=self.num_workers, pin_memory=True, shuffle=True, collate_fn=self.collate)

    def eval_loader(self, ds) -> DataLoader:
        """eval_view(ds) in row order, the last batch padded to batch_size (also on every rank under DDP)."""
        if dist.is_initialized() and dist.get_world_size() > 1:
            sampler = PaddedDistributedSampler(ds, self.batch_size)
        else:
            sampler = PaddedSampler(len(ds), self.batch_size)
        return DataLoader(self.eval_view(ds), batch_size=self.batch_size, sampler=sampler, pin_memory=True,
            num_workers=self.num_workers, prefetch_factor=4 if self.num_workers > 0 else None,
            persistent_workers=self.num_workers > 0, shuffle=False, collate_fn=self.collate)


class PaddedSampler(Sampler):
    """Every index in order, then indices from the start (wrapping) until the last batch is full."""

    def __init__(self, dataset_size: int, batch_size: int):
        self.dataset_size = dataset_size
        self.pad = (batch_size - dataset_size % batch_size) % batch_size

    def __iter__(self):
        return iter(list(range(self.dataset_size)) + [i % self.dataset_size for i in range(self.pad)])

    def __len__(self):
        return self.dataset_size + self.pad


class PaddedDistributedSampler(DistributedSampler):
    """DistributedSampler whose slice on every rank is padded to a multiple of batch_size."""

    def __init__(self, dataset, batch_size: int, **kwargs):
        super().__init__(dataset, **kwargs)
        remainder = self.num_samples % batch_size
        if remainder:
            self.num_samples += batch_size - remainder
            self.total_size = self.num_samples * self.num_replicas


def stratified_split(items, labels, n: int, hold_frac: float, seed: int):
    """(fit, holdout): disjoint class-stratified draws of a total budget of n items.

    `labels[item]` is the class of an item. Each class gets n / n_classes items, the remainder going to the first
    classes. The holdout is round(n * hold_frac) items of the same shuffle; hold_frac = 0 gives holdout None.
    """
    items = list(items)
    rng = random.Random(seed)
    by_class: dict = {}
    for it in items:
        by_class.setdefault(labels[it], []).append(it)
    classes = sorted(by_class)
    for c in classes:
        rng.shuffle(by_class[c])
    cursor = {c: 0 for c in classes}

    def take(k: int) -> list:
        base, rem = divmod(k, len(classes))
        out = []
        for j, c in enumerate(classes):
            m = base + (1 if j < rem else 0)
            out += by_class[c][cursor[c]: cursor[c] + m]
            cursor[c] += m
        rng.shuffle(out)
        return out

    n_hold = round(n * hold_frac) if hold_frac else 0
    return take(n - n_hold), (take(n_hold) if hold_frac else None)
