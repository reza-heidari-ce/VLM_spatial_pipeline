from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Sequence

import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor


@dataclass
class GroundingResult:
    label: str
    score: float
    box: list[float]


class SimpleEntityExtractor:
    def __init__(self, model_name: str = "en_core_web_sm") -> None:
        import spacy
        self.nlp = spacy.load(model_name)
        self.blacklist = {"what", "which", "where", "who", "is", "are", "was", "were", "does", "do", "did"}

    def extract(self, question: str, max_entities: int = 4) -> list[str]:
        doc = self.nlp(question)
        ents: list[str] = []
        for chunk in doc.noun_chunks:
            text = chunk.text.strip().lower()
            if text and text not in self.blacklist and len(text) > 1:
                ents.append(text)
        if not ents:
            for token in doc:
                if token.pos_ in {"NOUN", "PROPN"}:
                    text = token.text.strip().lower()
                    if text not in self.blacklist:
                        ents.append(text)
        deduped = []
        seen = set()
        for e in ents:
            if e not in seen:
                seen.add(e)
                deduped.append(e)
        return deduped[:max_entities]


class GroundingDINO:
    def __init__(
        self,
        model_name: str = "IDEA-Research/grounding-dino-base",
        device: str | None = None,
        box_threshold: float = 0.3,
        text_threshold: float = 0.25,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_name).to(self.device)

    def predict(self, image: Image.Image, queries: Sequence[str], top_k: int = 5) -> list[GroundingResult]:
        prompt = ". ".join([q.strip() for q in queries if q.strip()]) + "."
        if prompt == ".":
            return []
        inputs = self.processor(images=image, text=prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
        results = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            box_threshold=self.box_threshold,
            text_threshold=self.text_threshold,
            target_sizes=[image.size[::-1]],
        )[0]
        out: list[GroundingResult] = []
        for box, score, label in zip(results["boxes"], results["scores"], results["labels"]):
            out.append(GroundingResult(label=str(label), score=float(score), box=[float(v) for v in box.tolist()]))
        out.sort(key=lambda x: x.score, reverse=True)
        return out[:top_k]
