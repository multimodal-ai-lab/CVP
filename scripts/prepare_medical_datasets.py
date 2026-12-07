"""Pack the medical image datasets into HF datasets on disk (a few arrow files each, not one file per image).

The datasets: ISIC 2019 dermatoscopy (8 classes), Kaggle EyePACS diabetic retinopathy (5 grades) and APTOS 2019
(the same grades, a shift set). One function per dataset (`isic2019`, `eyepacs`, `aptos2019`) defines the splits;
`square` crops each image and `build` writes data/<name>/hf with the columns image, label, image_id.
The script reads the archives in data/<name>/ in place. It is CPU-bound: about 50 ms per EyePACS image per process.

    uv run scripts/prepare_medical_datasets.py                 # all three
    uv run scripts/prepare_medical_datasets.py --only isic2019  # one
"""
import argparse
import csv
import io
import time
import zipfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

# ══════════════════════════════════════════════════════════════════════════════
# HYPERPARAMETERS — edit before running
# ══════════════════════════════════════════════════════════════════════════════

DATA = Path(__file__).resolve().parents[1] / "data"
SIZE = 384                           # stored side length (px): ViT-B/16 resizes to 224; 384 leaves room for CNNs
JPEG_QUALITY = 95
CROP_THRESHOLD = 20                  # fundus crop: grey level above which a pixel belongs to the retina
ISIC_FRACTIONS = (0.9, 0.1)          # train / validation of the 25,331 ISIC 2019 training images (test: official)
SPLIT_SEED = 0
WORKERS = 16
ISIC_CLASSES = ("MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC")
GRADES = ("no DR", "mild", "moderate", "severe", "proliferative")

# ══════════════════════════════════════════════════════════════════════════════


class Concat(io.RawIOBase):
    """Several files read as one seekable stream (a zip split into byte-ranges)."""

    def __init__(self, parts):
        self.parts = [open(p, "rb") for p in parts]
        self.sizes = [p.stat().st_size for p in parts]
        self.starts = np.cumsum([0, *self.sizes])
        self.pos = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: int(self.starts[-1]) + off}[whence]
        return self.pos

    def readinto(self, b):
        if self.pos >= self.starts[-1]:
            return 0
        i = int(np.searchsorted(self.starts, self.pos, side="right")) - 1
        f = self.parts[i]
        f.seek(self.pos - int(self.starts[i]))
        n = f.readinto(memoryview(b)[: min(len(b), int(self.starts[i + 1]) - self.pos)])
        self.pos += n
        return n


def open_zip(source):
    return zipfile.ZipFile(source if isinstance(source, Path) else io.BufferedReader(Concat(source), 1 << 20))


def square(img, fundus: bool):
    """A square crop: the retina's bounding box padded with black (fundus), or the centre (dermatoscopy)."""
    from PIL import Image
    if fundus:
        a = np.asarray(img.convert("L"))
        rows, cols = np.where(a.max(1) > CROP_THRESHOLD)[0], np.where(a.max(0) > CROP_THRESHOLD)[0]
        if len(rows) and len(cols):
            img = img.crop((cols[0], rows[0], cols[-1] + 1, rows[-1] + 1))
        w, h = img.size
        s = max(w, h)
        canvas = Image.new("RGB", (s, s))
        canvas.paste(img, ((s - w) // 2, (s - h) // 2))
        return canvas
    w, h = img.size
    s = min(w, h)
    return img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))


_ZIP = None


def _init(source):
    global _ZIP
    _ZIP = open_zip(source)


def _convert(job):
    """(member, image id, label, fundus) -> (image id, label, JPEG bytes)."""
    from PIL import Image
    member, image_id, label, fundus = job
    with _ZIP.open(member) as f:
        img = Image.open(f).convert("RGB")
        img.load()
    img = square(img, fundus).resize((SIZE, SIZE), Image.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=JPEG_QUALITY)
    return image_id, label, buf.getvalue()


def build(name: str, splits: dict, fundus: bool, classes) -> None:
    """splits: split -> (zip source, [(zip member, image id, label)]); writes data/<name>/hf."""
    import datasets
    out = DATA / name / "hf"
    feats = datasets.Features({"image": datasets.Image(), "label": datasets.ClassLabel(names=list(classes)),
        "image_id": datasets.Value("string")})
    total, t0, done = sum(len(items) for _, items in splits.values()), time.time(), 0
    dd = {}
    for split, (source, items) in splits.items():
        with Pool(WORKERS, initializer=_init, initargs=(source,)) as pool:
            rows = {"image": [], "label": [], "image_id": []}
            for image_id, label, data in pool.imap(_convert, [(m, i, lab, fundus) for m, i, lab in items], chunksize=16):
                rows["image"].append({"bytes": data, "path": None})
                rows["label"].append(label)
                rows["image_id"].append(image_id)
                done += 1
                if done % 2000 == 0:
                    rate = done / (time.time() - t0)
                    print(f"  {name}: {done}/{total} ({100 * done / total:.0f} %), {rate:.0f} img/s, "
                        f"ETA {(total - done) / rate / 60:.1f} min", flush=True)
            dd[split] = datasets.Dataset.from_dict(rows, features=feats)
    datasets.DatasetDict(dd).save_to_disk(str(out))
    counts = {s: np.bincount([x for x in d["label"] if x >= 0], minlength=len(classes)).tolist() + [sum(x < 0 for x in d["label"])]
        for s, d in dd.items()}   # last entry: unlabelled (-1)
    print(f"{name}: {total} images in {(time.time() - t0) / 60:.1f} min -> {out}; per class {counts}", flush=True)


def isic2019() -> None:
    """The official split: train / validation = a class-stratified ISIC_FRACTIONS split of the 25,331
    training images, test = the official test images of the 8 classes, unk = its 2,047 UNK images (none of the 8,
    label -1): an in-domain OOD set."""
    root = DATA / "isic2019"

    def table(name):
        with open(root / f"ISIC_2019_{name}_GroundTruth.csv") as f:
            rows = list(csv.DictReader(f))
        return [(r["image"], int(np.argmax([float(r[c]) for c in ISIC_CLASSES])) if not float(r["UNK"]) else -1)
            for r in rows]
    train, test = table("Training"), table("Test")
    if any(lab < 0 for _, lab in train):
        raise SystemExit("ISIC 2019: a training image is UNK")
    labels = np.array([lab for _, lab in train])
    rng = np.random.default_rng(SPLIT_SEED)
    parts = {"train": [], "validation": []}
    for c in range(len(ISIC_CLASSES)):   # class-stratified
        idx = rng.permutation(np.flatnonzero(labels == c))
        a = round(ISIC_FRACTIONS[0] * len(idx))
        parts["train"] += idx[:a].tolist()
        parts["validation"] += idx[a:].tolist()
    src_tr, src_te = root / "ISIC_2019_Training_Input.zip", root / "ISIC_2019_Test_Input.zip"
    splits = {s: (src_tr, [(f"ISIC_2019_Training_Input/{train[i][0]}.jpg", train[i][0], train[i][1]) for i in sorted(v)])
        for s, v in parts.items()}
    splits["test"] = (src_te, [(f"ISIC_2019_Test_Input/{i}.jpg", i, lab) for i, lab in test if lab >= 0])
    splits["unk"] = (src_te, [(f"ISIC_2019_Test_Input/{i}.jpg", i, lab) for i, lab in test if lab < 0])
    build("isic2019", splits, False, ISIC_CLASSES)


def eyepacs() -> None:
    """The RETINA / TFDS split: train = Kaggle's 35,126 training images, validation = the 10,906 "Public" test
    images, test = the 42,670 "Private" ones (labels: retinopathy_solution.csv). The volumes train.zip.00N and
    test.zip.00N form one zip split by bytes; the script reads each as one stream."""
    root = DATA / "eyepacs"
    with zipfile.ZipFile(root / "trainLabels.csv.zip") as z:
        train = {r["image"]: int(r["level"]) for r in csv.DictReader(io.TextIOWrapper(z.open("trainLabels.csv")))}
    with open(root / "retinopathy_solution.csv") as f:
        sol = list(csv.DictReader(f))
    labels = {"train": ("train", train),
        "validation": ("test", {r["image"]: int(r["level"]) for r in sol if r["Usage"] == "Public"}),
        "test": ("test", {r["image"]: int(r["level"]) for r in sol if r["Usage"] == "Private"})}
    vols = {part: sorted((root / "vol").glob(f"{part}.zip.0*")) for part in ("train", "test")}   # unwrapped volumes
    members = {part: {Path(m).stem: m for m in open_zip(v).namelist() if m.endswith(".jpeg")} for part, v in vols.items()}
    missing = {s: sum(i not in members[part] for i in lab) for s, (part, lab) in labels.items()}
    if any(missing.values()):
        raise SystemExit(f"EyePACS: labelled images without a file: {missing}")
    build("eyepacs", {s: (vols[part], [(members[part][i], i, lab[i]) for i in sorted(lab)])
        for s, (part, lab) in labels.items()}, True, GRADES)


def aptos2019() -> None:
    """The 3,662 labelled APTOS 2019 images (India, other cameras) as one "test" split: the shift set."""
    root = DATA / "aptos2019"
    zpath = root / "aptos2019-blindness-detection.zip"
    with zipfile.ZipFile(zpath) as z:
        rows = list(csv.DictReader(io.TextIOWrapper(z.open("train.csv"))))
    build("aptos2019", {"test": (zpath, [(f"train_images/{r['id_code']}.png", r["id_code"], int(r["diagnosis"]))
        for r in rows])}, True, GRADES)


def main() -> None:
    jobs = {"isic2019": isic2019, "eyepacs": eyepacs, "aptos2019": aptos2019}
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=sorted(jobs), nargs="+", help="narrows the run to these datasets")
    for name in parser.parse_args().only or jobs:
        jobs[name]()


if __name__ == "__main__":
    main()
