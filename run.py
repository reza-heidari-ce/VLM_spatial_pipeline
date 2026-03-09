from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from spatial_vlm.datasets import download_dataset, load_local_samples
from spatial_vlm.eval import summarize_predictions
from spatial_vlm.grounding import GroundingDINO, SimpleEntityExtractor
from spatial_vlm.prompts import build_prompt
from spatial_vlm.utils import ensure_dir, read_jsonl, write_json, write_jsonl
from spatial_vlm.vlm import load_vlm


def cmd_download(args: argparse.Namespace) -> None:
    samples_path = download_dataset(args.dataset, args.split, args.limit, args.data_dir)
    print(samples_path)


def cmd_run(args: argparse.Namespace) -> None:
    samples = load_local_samples(args.data_dir, args.dataset, args.split)
    if args.limit > 0:
        samples = samples[: args.limit]

    out_dir = ensure_dir(Path(args.output_dir) / args.dataset / args.model / args.condition)
    pred_path = out_dir / "predictions.jsonl"

    vlm = load_vlm(args.model)
    extractor = SimpleEntityExtractor() if args.condition != "baseline" else None
    grounder = None
    if args.condition != "baseline":
        if args.grounder != "grounding_dino":
            raise ValueError("Only grounding_dino is currently implemented.")
        grounder = GroundingDINO(
            box_threshold=args.box_threshold,
            text_threshold=args.text_threshold,
        )

    rows = []
    for sample in tqdm(samples, desc=f"run:{args.dataset}:{args.model}:{args.condition}"):
        image = Image.open(sample["image_path"]).convert("RGB")
        groundings = []
        if grounder is not None and extractor is not None:
            queries = extractor.extract(sample["question"], max_entities=args.max_entities)
            groundings = [
                {"label": g.label, "score": g.score, "box": g.box}
                for g in grounder.predict(image, queries, top_k=args.top_k_boxes)
            ]
        prompt = build_prompt(sample["question"], args.condition, groundings)
        pred = vlm.generate_answer(image, prompt, max_new_tokens=args.max_new_tokens)
        row = {
            **sample,
            "prediction": pred,
            "condition": args.condition,
            "model": args.model,
            "groundings": groundings,
            "prompt": prompt,
        }
        rows.append(row)

    write_jsonl(pred_path, rows)
    summary = summarize_predictions(rows)
    write_json(out_dir / "metrics.json", summary)
    print(summary)


def cmd_evaluate(args: argparse.Namespace) -> None:
    rows = list(read_jsonl(args.predictions))
    summary = summarize_predictions(rows)
    print(summary)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    p_download = sub.add_parser("download")
    p_download.add_argument("--dataset", choices=["gqa", "vizwiz", "vqa_v2"], required=True)
    p_download.add_argument("--split", default=None)
    p_download.add_argument("--limit", type=int, default=1000)
    p_download.add_argument("--data-dir", type=str, default="./data")
    p_download.set_defaults(func=cmd_download)

    p_run = sub.add_parser("run")
    p_run.add_argument("--dataset", choices=["gqa", "vizwiz", "vqa_v2"], required=True)
    p_run.add_argument("--split", default=None)
    p_run.add_argument("--limit", type=int, default=200)
    p_run.add_argument("--data-dir", type=str, default="./data")
    p_run.add_argument("--output-dir", type=str, default="./outputs")
    p_run.add_argument("--model", choices=["qwen3_vl_4b", "qwen2_vl_7b", "internvl2_5_4b", "phi3_vision"], required=True)
    p_run.add_argument("--condition", choices=["baseline", "grounded", "grounded_conf"], required=True)
    p_run.add_argument("--grounder", choices=["grounding_dino"], default="grounding_dino")
    p_run.add_argument("--box-threshold", type=float, default=0.3)
    p_run.add_argument("--text-threshold", type=float, default=0.25)
    p_run.add_argument("--max-entities", type=int, default=4)
    p_run.add_argument("--top-k-boxes", type=int, default=5)
    p_run.add_argument("--max-new-tokens", type=int, default=32)
    p_run.set_defaults(func=cmd_run)

    p_eval = sub.add_parser("evaluate")
    p_eval.add_argument("--predictions", required=True)
    p_eval.set_defaults(func=cmd_evaluate)

    return parser


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)
