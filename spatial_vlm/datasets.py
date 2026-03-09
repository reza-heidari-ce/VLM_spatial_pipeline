from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from datasets import load_dataset
from PIL import Image
from tqdm import tqdm

from .utils import ensure_dir, write_jsonl, read_jsonl


DATASET_REGISTRY = {
    "gqa": {
        "repo": "lmms-lab/GQA",
        "default_split": "testdev",
        "image_col": "image",
        "question_col": "question",
        "answer_col": "answer",
        "id_col": "question_id",
    },
    "vizwiz": {
        "repo": "lmms-lab/VizWiz-VQA",
        "default_split": "validation",
        "image_col": "image",
        "question_col": "question",
        "answer_col": "answers",
        "id_col": "question_id",
    },
    "vqa_v2": {
        "repo": "HuggingFaceM4/VQAv2",
        "default_split": "validation",
        "image_col": "image",
        "question_col": "question",
        "answer_col": "answers",
        "id_col": "question_id",
    },
}


@dataclass
class Sample:
    id: str
    image_path: str
    question: str
    answer: str
    answers: list[str]
    metadata: dict

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "image_path": self.image_path,
            "question": self.question,
            "answer": self.answer,
            "answers": self.answers,
            "metadata": self.metadata,
        }


def _pick_answer(value) -> tuple[str, list[str]]:
    if isinstance(value, str):
        return value, [value]
    if isinstance(value, list):
        if not value:
            return "", []
        if isinstance(value[0], str):
            return value[0], value
        if isinstance(value[0], dict):
            answers = [str(v.get("answer", "")).strip() for v in value if str(v.get("answer", "")).strip()]
            return (answers[0] if answers else ""), answers
    return str(value), [str(value)]


def download_dataset(dataset_name: str, split: str | None, limit: int, data_dir: str | Path) -> Path:
    if dataset_name not in DATASET_REGISTRY:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    cfg = DATASET_REGISTRY[dataset_name]
    split = split or cfg["default_split"]
    target_dir = ensure_dir(Path(data_dir) / dataset_name / split)
    images_dir = ensure_dir(target_dir / "images")
    samples_path = target_dir / "samples.jsonl"

    ds = load_dataset(cfg["repo"], split=split)
    if limit > 0:
        ds = ds.select(range(min(limit, len(ds))))

    rows = []
    for idx, row in enumerate(tqdm(ds, desc=f"download:{dataset_name}:{split}")):
        qid = str(row.get(cfg["id_col"], idx))
        image = row[cfg["image_col"]]
        if not isinstance(image, Image.Image):
            image = image.convert("RGB") if hasattr(image, "convert") else Image.open(image).convert("RGB")
        else:
            image = image.convert("RGB")
        image_path = images_dir / f"{qid}.jpg"
        image.save(image_path, quality=95)
        answer, answers = _pick_answer(row.get(cfg["answer_col"], ""))
        rows.append(
            Sample(
                id=qid,
                image_path=str(image_path),
                question=str(row[cfg["question_col"]]).strip(),
                answer=answer,
                answers=answers,
                metadata={"dataset": dataset_name, "split": split},
            ).to_dict()
        )
    write_jsonl(samples_path, rows)
    return samples_path


def load_local_samples(data_dir: str | Path, dataset_name: str, split: str | None = None) -> list[dict]:
    cfg = DATASET_REGISTRY[dataset_name]
    split = split or cfg["default_split"]
    path = Path(data_dir) / dataset_name / split / "samples.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Missing local sample file: {path}. Run the download command first.")
    return list(read_jsonl(path))
