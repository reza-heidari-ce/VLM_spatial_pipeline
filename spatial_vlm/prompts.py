from __future__ import annotations

from typing import Sequence


def format_groundings(groundings: Sequence[dict], include_confidence: bool) -> str:
    if not groundings:
        return "No grounded regions were detected."
    lines = ["Detected regions:"]
    for g in groundings:
        x1, y1, x2, y2 = [round(float(v), 1) for v in g["box"]]
        base = f'- {g["label"]}: box=({x1}, {y1}, {x2}, {y2})'
        if include_confidence:
            base += f', confidence={float(g["score"]):.3f}'
        lines.append(base)
    return "\n".join(lines)


def build_prompt(question: str, condition: str, groundings: Sequence[dict] | None = None) -> str:
    if condition == "baseline":
        return f"Question: {question}\nAnswer briefly with the final answer only."
    if condition == "grounded":
        context = format_groundings(groundings or [], include_confidence=False)
        return (
            f"{context}\n\n"
            f"Question: {question}\n"
            f"Use the detected regions if relevant. Answer briefly with the final answer only."
        )
    if condition == "grounded_conf":
        context = format_groundings(groundings or [], include_confidence=True)
        return (
            f"{context}\n\n"
            f"Question: {question}\n"
            f"Prefer higher-confidence detections when they are useful. "
            f"Answer briefly with the final answer only."
        )
    raise ValueError(f"Unknown condition: {condition}")
