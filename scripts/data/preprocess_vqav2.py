import argparse
import json
from collections import Counter
from collections.abc import Generator
from pathlib import Path

import datasets
from transformers import ViltConfig
from vqav2_preprocessing import answer_processor, question_processor

# ══════════════════════════════════════════════════════════════════════════════
# HYPERPARAMETERS — edit before running
# ══════════════════════════════════════════════════════════════════════════════
DATA_ROOT = Path("data/images")   # the image root the loaders read (cvp.data.vqa.IMAGES): COCO2014/ and AdVQA/
DATASET   = "vqav2"            # "vqav2" (train + val) / "advqa" (val only)
OUTPUT_DIR = None              # None -> data/<dataset>/processed
# ══════════════════════════════════════════════════════════════════════════════

# The archives have a fixed published layout, so every path below follows from DATA_ROOT.
# Each split is (annotations, questions, image template); the template's {id:012d} is
# replaced with the image id. AdVQA ships only questions and annotations — its images are
# COCO's val2014, which is why both datasets resolve against the same root. The parquets
# store the image template relative to the root, which the loaders resolve against data/images.
LAYOUT = {
    "vqav2": {
        "train": (
            "COCO2014/vqa/v2_mscoco_train2014_annotations.json",
            "COCO2014/vqa/v2_OpenEnded_mscoco_train2014_questions.json",
            "COCO2014/train2014/COCO_train2014_{id:012d}.jpg",
        ),
        "val": (
            "COCO2014/vqa/v2_mscoco_val2014_annotations.json",
            "COCO2014/vqa/v2_OpenEnded_mscoco_val2014_questions.json",
            "COCO2014/val2014/COCO_val2014_{id:012d}.jpg",
        ),
    },
    "advqa": {
        "val": (
            "AdVQA/v1_mscoco_val2017_advqa_annotations.json",
            "AdVQA/v1_OpenEnded_mscoco_val2017_advqa_questions.json",
            "COCO2014/val2014/COCO_val2014_{id:012d}.jpg",
        ),
    },
}


class ParserNamespace(argparse.Namespace):
    train_annotations: Path | None
    train_questions: Path | None
    train_images: str | None
    val_annotations: Path | None
    val_questions: Path | None
    val_images: str | None
    output_dir: Path


def _resolve(root: Path, dataset: str, split: str) -> tuple[Path, Path, str]:
    """-> (annotations, questions, image template relative to root) for one split, checked against disk.

    Raises naming the missing path rather than skipping the split: a silently absent split
    would produce a dataset that is quietly short of half its examples.
    """
    annotations, questions, images = LAYOUT[dataset][split]
    annotations, questions = root / annotations, root / questions
    for path in (annotations, questions, (root / images).parent):
        if not path.exists():
            raise SystemExit(
                f"{dataset}/{split}: expected {path} under --data-root {root}.\n"
                "See the dataset layout in README.md, or pass --data-root."
            )
    return annotations, questions, images


def parse_args() -> ParserNamespace:
    parser = argparse.ArgumentParser(
        description="Preprocess VQAv2 or AdVQA into data/<dataset>/processed. "
                    "Runs with no arguments; edit the hyperparameter block to change defaults."
    )
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT,
                        help="Root holding COCO2014/ and AdVQA/; the image paths are stored relative to it, and "
                            "the loaders resolve them against data/images (default: %(default)s)")
    parser.add_argument("--dataset", choices=sorted(LAYOUT), default=DATASET,
                        help="Which dataset to build (default: %(default)s)")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR,
                        help="Output directory (default: data/<dataset>/processed)")
    args = parser.parse_args(namespace=ParserNamespace)

    splits = LAYOUT[args.dataset]
    for split in ("train", "val"):
        resolved = _resolve(args.data_root, args.dataset, split) if split in splits else (None, None, None)
        for attr, value in zip((f"{split}_annotations", f"{split}_questions", f"{split}_images"), resolved):
            setattr(args, attr, value)

    if args.output_dir is None:
        args.output_dir = Path("data") / args.dataset / "processed"
    return args


def vqav2_sample_generator(
    annotations_path: Path, questions_path: Path, images_template_path: str
) -> Generator[dict]:
    labels = ViltConfig.from_pretrained("dandelin/vilt-b32-finetuned-vqa").id2label.values()
    score_dict = {0: 0, 1: 0.3, 2: 0.6, 3: 0.9, 4: 1.0, 5: 1.0, 6: 1.0, 7: 1.0, 8: 1.0, 9: 1.0, 10: 1.0}

    annotations = json.loads(annotations_path.read_text())["annotations"]
    questions_by_id = {
        question["question_id"]: question["question"]
        for question in json.loads(questions_path.read_text())["questions"]
    }

    for annotation in annotations:
        question = questions_by_id[annotation["question_id"]]
        answers = [answer_dict["answer"] for answer_dict in annotation["answers"]]
        counter = Counter([answer_processor(answer) for answer in answers])
        answers_with_scores = {answer: score_dict[count] for answer, count in counter.items() if answer in labels}

        yield {
            "question_id": annotation["question_id"],
            "image_id": annotation["image_id"],
            "image": images_template_path.format(id=annotation["image_id"]),
            "question": question,
            "answers": answers,
            "cls_question": question_processor(question),
            "cls_answers": list(answers_with_scores.keys()),
            "cls_scores": list(answers_with_scores.values()),
        }


def create_dataset(
    annotations_path: Path, questions_path: Path, images_template_path: str, split: datasets.Split
) -> datasets.Dataset:
    return datasets.Dataset.from_generator(
        vqav2_sample_generator,
        features=datasets.Features(
            {
                "image_id": datasets.Value(dtype="int64"),
                "question_id": datasets.Value(dtype="int64"),
                # When using save_to_disk, then datasets.Value(dtype="string") seems like the better choice as otherwise Images are embedded. They are not embedded when using to_parquet.
                "image": datasets.Image(),
                "question": datasets.Value(dtype="string"),
                "answers": datasets.Sequence(feature=datasets.Value(dtype="string"), length=10),
                "cls_question": datasets.Value(dtype="string"),
                "cls_answers": datasets.Sequence(feature=datasets.Value(dtype="string")),
                "cls_scores": datasets.Sequence(feature=datasets.Value(dtype="float32")),
            }
        ),
        gen_kwargs={
            "annotations_path": annotations_path,
            "questions_path": questions_path,
            "images_template_path": images_template_path,
        },
        split=split,
    )


def main():
    args = parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.train_annotations:
        create_dataset(
            annotations_path=args.train_annotations,
            questions_path=args.train_questions,
            images_template_path=args.train_images,
            split=datasets.Split.TRAIN,
        ).to_parquet(args.output_dir / "train.parquet")

    if args.val_annotations:
        create_dataset(
            annotations_path=args.val_annotations,
            questions_path=args.val_questions,
            images_template_path=args.val_images,
            split=datasets.Split.VALIDATION,
        ).to_parquet(args.output_dir / "validation.parquet")


if __name__ == "__main__":
    main()
