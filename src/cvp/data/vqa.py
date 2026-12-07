"""The image + text sets of the VLMs: VQAv2 and NLVR2 for ViLT or BEiT-3, read from data/<set>/processed.

VisionText picks the model's processor by the checkpoint name. ViLT's processor does all the preprocessing; BEiT-3
tokenizes with its processor and transforms the images itself (beit3_transforms: RandomAugment in training).
VQAv2's labels are soft scores over the answer vocabulary, NLVR2's are 0 / 1. The parquets store each image path
relative to IMAGES (data/images, a link to the cluster's dataset folder); open_image reads one.

    dm = VQAv2(processor_checkpoint="dandelin/vilt-b32-finetuned-vqa").setup(seed)
"""
import json
from pathlib import Path

import cv2
import datasets
import numpy as np
import torch
from timm.data.transforms import RandomResizedCropAndInterpolation
from torchvision import transforms
from transformers import Beit3Config, Beit3Processor, ViltConfig, ViltProcessor

from cvp.data.base import TaskData

DATA = Path(__file__).resolve().parents[3] / "data"
IMAGES = DATA / "images"   # holds COCO2014/ and NLVR2/; a link to the cluster's dataset folder
IMAGE = datasets.Image()   # decodes a file as the parquets' Image feature does


def open_image(cell: dict):
    """The PIL image of a parquet image cell ({"bytes": None, "path": relative to IMAGES})."""
    return IMAGE.decode_example({"path": str(IMAGES / cell["path"]), "bytes": None})


def raw_images(ds: datasets.Dataset, columns: tuple) -> datasets.Dataset:
    """ds with its image columns undecoded: rows hold the cells, preprocess opens them with open_image."""
    for column in columns:
        ds = ds.cast_column(column, datasets.Image(decode=False))
    return ds


# ── RandomAugment: two of ten ops (each applied with probability 0.5) at level 7 of 10, on uint8 HWC arrays ──

def autocontrast(img):
    """PIL.ImageOps.autocontrast without cutoff: each channel stretched to 0..255."""
    def tune_channel(ch):
        high, low = ch.max(), ch.min()
        if high <= low:
            table = np.arange(256)
        else:
            high = np.clip(high, 0, 255)
            low = np.clip(low, 0, high)
            with np.errstate(over="ignore"):
                scale = 255 / (high - low)
                offset = -low * scale
                table = np.arange(256) * scale + offset
            table[table < 0] = 0
            table[table > 255] = 255
        return table.clip(0, 255).astype(np.uint8)[ch]
    return cv2.merge([tune_channel(ch) for ch in cv2.split(img)])


def equalize(img):
    """PIL.ImageOps.equalize (not cv2.equalizeHist)."""
    def tune_channel(ch):
        hist = cv2.calcHist([ch], [0], None, [256], [0, 256])
        non_zero_hist = hist[hist != 0].reshape(-1)
        step = np.sum(non_zero_hist[:-1]) // 255
        if step == 0:
            return ch
        n = np.empty_like(hist)
        n[0] = step // 2
        n[1:] = hist[:-1]
        return (np.cumsum(n) // step).clip(0, 255).astype(np.uint8)[ch]
    return cv2.merge([tune_channel(ch) for ch in cv2.split(img)])


def rotate(img, degree, fill):
    H, W = img.shape[0], img.shape[1]
    return cv2.warpAffine(img, cv2.getRotationMatrix2D((W / 2, H / 2), degree, 1), (W, H), borderValue=fill)


def brightness(img, factor):
    return (np.arange(256, dtype=np.float32) * factor).clip(0, 255).astype(np.uint8)[img]


def sharpness(img, factor):
    """PIL.ImageEnhance.Sharpness up to the 1-pixel border."""
    kernel = np.ones((3, 3), dtype=np.float32)
    kernel[1][1] = 5
    kernel /= 13
    degenerate = cv2.filter2D(img, -1, kernel)
    if factor == 0.0:
        return degenerate
    if factor == 1.0:
        return img
    out = img.astype(np.float32)
    degenerate = degenerate.astype(np.float32)[1:-1, 1:-1, :]
    out[1:-1, 1:-1, :] = degenerate + factor * (out[1:-1, 1:-1, :] - degenerate)
    return out.astype(np.uint8)


def affine(img, M, fill):
    H, W = img.shape[0], img.shape[1]
    return cv2.warpAffine(img, np.float32(M), (W, H), borderValue=fill, flags=cv2.INTER_LINEAR).astype(np.uint8)


def signed(level):
    return -level if np.random.random() > 0.5 else level


MAX_LEVEL, FILL = 10, (128, 128, 128)
RAND_OPS = {   # name -> (img, level) -> img; the level's sign is drawn before the op runs
    "Identity": lambda img, lv: img,
    "AutoContrast": lambda img, lv: autocontrast(img),
    "Equalize": lambda img, lv: equalize(img),
    "Brightness": lambda img, lv: brightness(img, lv / MAX_LEVEL * 1.8 + 0.1),
    "Sharpness": lambda img, lv: sharpness(img, lv / MAX_LEVEL * 1.8 + 0.1),
    "ShearX": lambda img, lv: affine(img, [[1, signed(lv / MAX_LEVEL * 0.3), 0], [0, 1, 0]], FILL),
    "ShearY": lambda img, lv: affine(img, [[1, 0, 0], [signed(lv / MAX_LEVEL * 0.3), 1, 0]], FILL),
    "TranslateX": lambda img, lv: affine(img, [[1, 0, -signed(lv / MAX_LEVEL * 10.0)], [0, 1, 0]], FILL),
    "TranslateY": lambda img, lv: affine(img, [[1, 0, 0], [0, 1, -signed(lv / MAX_LEVEL * 10.0)]], FILL),
    "Rotate": lambda img, lv: rotate(img, -(lv / MAX_LEVEL * 30) if np.random.random() < 0.5 else lv / MAX_LEVEL * 30,
        FILL),
}


class RandomAugment:
    """N ops drawn from RAND_OPS (numpy's global RNG), each applied with probability 0.5 at level M; PIL in, array
    out."""

    def __init__(self, N: int = 2, M: int = 7):
        self.N, self.M, self.ops = N, M, list(RAND_OPS)

    def __call__(self, img):
        img = np.array(img)
        for name in np.random.choice(self.ops, self.N):
            if np.random.random() > 0.5:
                continue
            img = RAND_OPS[name](img, self.M)
        return img


def beit3_transforms(size: int) -> tuple:
    """(train, eval) image transforms of BEiT-3 at size x size px, normalised to [-1, 1]."""
    norm = [transforms.ToTensor(), transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))]
    train = transforms.Compose([RandomResizedCropAndInterpolation(size, scale=(0.5, 1.0), interpolation="bicubic"),
        transforms.RandomHorizontalFlip(), RandomAugment(2, 7), *norm])
    return train, transforms.Compose([transforms.Resize((size, size), interpolation=3), *norm])


class VisionText(TaskData):
    """Image + text rows for ViLT or BEiT-3 (the processor checkpoint's name says which); BEiT-3 images at
    image_size px."""

    image_size = 224

    def __init__(self, processor_checkpoint: str, batch_size: int = 16, num_workers: int = 4):
        super().__init__(batch_size, num_workers)
        if "vilt" in processor_checkpoint:
            self.model = "vilt"
            self.config = ViltConfig.from_pretrained(processor_checkpoint)
            self.processor = ViltProcessor.from_pretrained(processor_checkpoint, use_fast=True)
        elif "beit3" in processor_checkpoint:
            self.model = "beit3"
            self.config = Beit3Config.from_pretrained(processor_checkpoint)
            self.processor = Beit3Processor.from_pretrained(processor_checkpoint, use_fast=True, from_slow=True,
                model_max_length=64)
        else:
            raise ValueError(f"Unsupported processor checkpoint: {processor_checkpoint}")
        self.train_tfm, self.eval_tfm = beit3_transforms(self.image_size)


class VQAv2(VisionText):
    """VQAv2 (data/vqav2/processed: train and validation parquet). The validation questions are split by the id
    files in data/vqav2/splits: train = the training questions + selector_train (40 % of validation), validation =
    selector_validation (10 %), test = selector_test (50 %). The split does not depend on the seed."""

    image_size = 480

    def __init__(self, processor_checkpoint: str = "dandelin/vilt-b32-finetuned-vqa", batch_size: int = 16,
            num_workers: int = 4):
        super().__init__(processor_checkpoint, batch_size, num_workers)
        processed = DATA / "vqav2" / "processed"
        self.data_files = {s: str(processed / f"{s}.parquet") for s in ("train", "validation")}

    def _questions(self, name: str) -> datasets.Dataset:
        """The validation questions whose ids data/vqav2/splits/<name>.txt lists (one per line or a JSON list)."""
        text = (DATA / "vqav2" / "splits" / f"{name}.txt").read_text()
        ids = {int(q) for q in (json.loads(text) if text.lstrip().startswith("[") else text.splitlines())}
        ds = raw_images(datasets.load_dataset("parquet", data_files=self.data_files, split="validation"), ("image",))
        keep = ds.select_columns(["question_id"]).to_pandas()["question_id"].isin(ids).to_numpy()
        return ds.select(np.flatnonzero(keep).tolist())

    def splits(self, seed: int) -> tuple:
        train = raw_images(datasets.load_dataset("parquet", data_files=self.data_files, split="train"), ("image",))
        return (datasets.concatenate_datasets([train, self._questions("selector_train")]),
            self._questions("selector_validation"), self._questions("selector_test"))

    def preprocess(self, batch: dict, train: bool) -> dict:
        images = [open_image(cell).convert("RGB") for cell in batch["image"]]
        if self.model == "beit3":
            enc = self.processor.tokenizer(text=batch["cls_question"], return_tensors="pt", padding="max_length",
                max_length=32)
            enc = {**enc, "pixel_values": torch.stack([(self.train_tfm if train else self.eval_tfm)(img)
                for img in images])}
        else:
            enc = self.processor(text=batch["cls_question"], images=images, return_tensors="pt",
                padding="max_length", max_length=32)
        # soft multi-hot labels: each answer's score at its row of the answer vocabulary
        enc["labels"] = torch.zeros(len(batch["cls_answers"]), len(self.config.label2id))
        for i, (answers, scores) in enumerate(zip(batch["cls_answers"], batch["cls_scores"])):
            idx = torch.tensor([self.config.label2id[a] for a in answers])
            enc["labels"][i].scatter_(0, idx, torch.tensor(scores))
        enc["question_ids"] = batch["question_id"]
        enc["image_ids"] = batch["image_id"]
        return enc


class NLVR2(VisionText):
    """NLVR2 (data/nlvr2/processed: train / validation / test parquet, the official splits): a sentence about an
    image pair, label 0 / 1."""

    def __init__(self, processor_checkpoint: str = "dandelin/vilt-b32-finetuned-nlvr2", batch_size: int = 16,
            num_workers: int = 4):
        super().__init__(processor_checkpoint, batch_size, num_workers)
        processed = DATA / "nlvr2" / "processed"
        self.data_files = {s: str(processed / f"{s}.parquet") for s in ("train", "validation", "test")}

    def splits(self, seed: int) -> tuple:
        return tuple(raw_images(datasets.load_dataset("parquet", data_files=self.data_files, split=s),
            ("image1", "image2")) for s in ("train", "validation", "test"))

    def preprocess(self, batch: dict, train: bool) -> dict:
        pairs = [(open_image(a).convert("RGB"), open_image(b).convert("RGB")) for a, b in zip(batch["image1"],
            batch["image2"])]
        if self.model == "beit3":
            tfm = self.train_tfm if train else self.eval_tfm
            enc = self.processor.tokenizer(text=batch["sentence"], return_tensors="pt", padding="max_length",
                max_length=64)
            enc = {**enc, "pixel_values": torch.stack([torch.stack([tfm(a), tfm(b)]) for a, b in pairs])}
        else:
            enc = self.processor(text=batch["sentence"], images=[[a for a, _ in pairs], [b for _, b in pairs]],
                return_tensors="pt", padding="max_length", max_length=64)
        enc["labels"] = torch.tensor(batch["label"], dtype=torch.long)
        if "identifier" in batch:
            enc["identifiers"] = batch["identifier"]
        return enc
