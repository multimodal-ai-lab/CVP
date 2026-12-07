import argparse
import json
from collections.abc import Generator
from pathlib import Path

import datasets

# ══════════════════════════════════════════════════════════════════════════════
# HYPERPARAMETERS — edit before running
# ══════════════════════════════════════════════════════════════════════════════
DATA_ROOT  = Path("data/images")            # the image root the loaders read (cvp.data.vqa.IMAGES): NLVR2/
OUTPUT_DIR = Path("data/nlvr2/processed")
# ══════════════════════════════════════════════════════════════════════════════

# NLVR2's release layout, so every path below follows from DATA_ROOT.
# Each split is (annotations, images directory). The parquets store the image paths relative
# to the root, which the loaders resolve against data/images.
LAYOUT = {
    "train": ("NLVR2/nlvr/nlvr2/data/train.json", "NLVR2/images/train"),
    "val":   ("NLVR2/nlvr/nlvr2/data/dev.json",   "NLVR2/dev"),
    "test":  ("NLVR2/nlvr/nlvr2/data/test1.json", "NLVR2/test1"),
}


class ParserNamespace(argparse.Namespace):
    train_annotations: Path | None
    train_images: str | None
    val_annotations: Path | None
    val_images: str | None
    test_annotations: Path | None
    test_images: str | None
    output_dir: Path


def _resolve(root: Path, split: str) -> tuple[Path, Path]:
    """-> (annotations, images directory relative to root) for one split, checked against disk.

    Raises naming the missing path rather than skipping the split: a silently absent split
    would produce a dataset quietly short of one of its three parts.
    """
    annotations, images = root / LAYOUT[split][0], Path(LAYOUT[split][1])
    for path in (annotations, root / images):
        if not path.exists():
            raise SystemExit(
                f"nlvr2/{split}: expected {path} under --data-root {root}.\n"
                "See the dataset layout in README.md, or pass --data-root."
            )
    return annotations, images


def parse_args() -> ParserNamespace:
    parser = argparse.ArgumentParser(
        description="Preprocess NLVR2 into data/nlvr2/processed. "
                    "Runs with no arguments; edit the hyperparameter block to change defaults."
    )
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT,
                        help="Root holding NLVR2/; the image paths are stored relative to it, and the loaders "
                            "resolve them against data/images (default: %(default)s)")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR,
                        help="Output directory (default: %(default)s)")
    args = parser.parse_args(namespace=ParserNamespace)

    for split in LAYOUT:
        annotations, images = _resolve(args.data_root, split)
        setattr(args, f"{split}_annotations", annotations)
        setattr(args, f"{split}_images", images)
    return args


def sample_generator(annotations_path: Path, images_path: Path) -> Generator[dict]:
    for line in annotations_path.read_text().splitlines():
        annotation = json.loads(line)
        image_base_dir = images_path / str(annotation["directory"]) if "directory" in annotation else images_path
        split, set_id, pair_id, _sentence_id = annotation["identifier"].split("-")

        yield {
            "identifier": annotation["identifier"],
            "sentence": annotation["sentence"],
            "image1": str(image_base_dir / f"{split}-{set_id}-{pair_id}-img0.png"),
            "image2": str(image_base_dir / f"{split}-{set_id}-{pair_id}-img1.png"),
            "label": annotation["label"],
        }


def create_dataset(annotations_path: Path, images_path: Path, split: datasets.Split) -> datasets.Dataset:
    return datasets.Dataset.from_generator(
        sample_generator,
        features=datasets.Features(
            {
                "identifier": datasets.Value("string"),
                "sentence": datasets.Value("string"),
                "image1": datasets.Image(),
                "image2": datasets.Image(),
                "label": datasets.ClassLabel(names=["False", "True"]),
            }
            #     "image_id": datasets.Value(dtype="int64"),
            #     "question_id": datasets.Value(dtype="int64"),
            #     # When using save_to_disk, then datasets.Value(dtype="string") seems like the better choice as otherwise Images are embedded. They are not embedded when using to_parquet.
            #     "image": datasets.Image(),
            #     "question": datasets.Value(dtype="string"),
            #     "answers": datasets.Sequence(feature=datasets.Value(dtype="string"), length=10),
            #     "cls_question": datasets.Value(dtype="string"),
            #     "cls_answers": datasets.Sequence(feature=datasets.Value(dtype="string")),
            #     "cls_scores": datasets.Sequence(feature=datasets.Value(dtype="float32")),
            # }
        ),
        gen_kwargs={
            "annotations_path": annotations_path,
            "images_path": images_path,
        },
        split=split,
    )


def main():
    args = parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.train_annotations:
        create_dataset(
            annotations_path=args.train_annotations,
            images_path=args.train_images,
            split=datasets.Split.TRAIN,
        ).to_parquet(args.output_dir / "train.parquet")

    if args.val_annotations:
        create_dataset(
            annotations_path=args.val_annotations,
            images_path=args.val_images,
            split=datasets.Split.VALIDATION,
        ).to_parquet(args.output_dir / "validation.parquet")

    if args.test_annotations:
        create_dataset(
            annotations_path=args.test_annotations,
            images_path=args.test_images,
            split=datasets.Split.TEST,
        ).to_parquet(args.output_dir / "test.parquet")


if __name__ == "__main__":
    main()
