from __future__ import annotations

from collections import Counter
from statistics import mean
from typing import Iterable

from .utils import normalize_answer


def exact_match(pred: str, gt: str) -> float:
    return float(normalize_answer(pred) == normalize_answer(gt))


def token_f1(pred: str, gt: str) -> float:
    pred_tokens = normalize_answer(pred).split()
    gt_tokens = normalize_answer(gt).split()
    if not pred_tokens and not gt_tokens:
        return 1.0
    if not pred_tokens or not gt_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gt_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gt_tokens)
    return 2 * precision * recall / (precision + recall)


def summarize_predictions(rows: Iterable[dict]) -> dict:
    rows = list(rows)
    ems = [exact_match(r["prediction"], r["answer"]) for r in rows]
    f1s = [token_f1(r["prediction"], r["answer"]) for r in rows]
    return {
        "n": len(rows),
        "exact_match": round(mean(ems), 6) if ems else 0.0,
        "token_f1": round(mean(f1s), 6) if f1s else 0.0,
    }
