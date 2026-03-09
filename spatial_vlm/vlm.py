from __future__ import annotations

from dataclasses import dataclass

import torch
from PIL import Image
from transformers import AutoProcessor


@dataclass
class VLMOutput:
    text: str


class BaseVLM:
    def generate_answer(self, image: Image.Image, prompt: str, max_new_tokens: int = 32) -> str:
        raise NotImplementedError


class QwenVL(BaseVLM):
    def __init__(self, model_name: str) -> None:
        from transformers import Qwen2VLForConditionalGeneration
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype="auto",
            device_map="auto",
        )
        self.processor = AutoProcessor.from_pretrained(model_name)

    def generate_answer(self, image: Image.Image, prompt: str, max_new_tokens: int = 32) -> str:
        messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[image], return_tensors="pt")
        inputs = {k: v.to(self.model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        with torch.no_grad():
            generated_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens)
        trimmed = generated_ids[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()


class OptionalModelStub(BaseVLM):
    def __init__(self, name: str) -> None:
        self.name = name

    def generate_answer(self, image: Image.Image, prompt: str, max_new_tokens: int = 32) -> str:
        raise NotImplementedError(
            f"{self.name} backend is scaffolded only. Add the model-specific loading code in spatial_vlm/vlm.py."
        )


def load_vlm(model_key: str) -> BaseVLM:
    mapping = {
        "qwen3_vl_4b": "Qwen/Qwen3-VL-4B-Instruct",
        "qwen2_vl_7b": "Qwen/Qwen2-VL-7B-Instruct",
    }
    if model_key in mapping:
        return QwenVL(mapping[model_key])
    if model_key == "internvl2_5_4b":
        return OptionalModelStub("internvl2_5_4b")
    if model_key == "phi3_vision":
        return OptionalModelStub("phi3_vision")
    raise ValueError(f"Unknown model_key: {model_key}")
