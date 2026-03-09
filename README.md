# spatial-vlm-pipeline

A small, unified codebase for evaluating whether spatial grounding improves modern vision-language models.

## Features

- One CLI entrypoint for dataset download, preprocessing, inference, and evaluation
- Unified sample format across datasets
- GroundingDINO-based text-conditioned grounding with confidence scores
- Prompt conditions: `baseline`, `grounded`, `grounded_conf`
- VLM backends: `qwen3_vl_4b`, `qwen2_vl_7b`, `internvl2_5_4b` (stub), `phi3_vision` (stub)
- Datasets: `gqa`, `vqa_v2`, `vizwiz`
- Outputs saved as jsonl + summary metrics csv/json

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 1) Download a dataset subset

```bash
python run.py download --dataset gqa --split validation --limit 2000 --data-dir ./data
```

### 2) Run baseline

```bash
python run.py run \
  --dataset gqa \
  --split validation \
  --limit 200 \
  --data-dir ./data \
  --output-dir ./outputs \
  --model qwen3_vl_4b \
  --condition baseline
```

### 3) Run grounded + confidence

```bash
python run.py run \
  --dataset gqa \
  --split validation \
  --limit 200 \
  --data-dir ./data \
  --output-dir ./outputs \
  --model qwen3_vl_4b \
  --condition grounded_conf \
  --grounder grounding_dino \
  --box-threshold 0.3 \
  --text-threshold 0.25
```

### 4) Evaluate a prediction file

```bash
python run.py evaluate --predictions ./outputs/gqa/qwen3_vl_4b/grounded_conf/predictions.jsonl
```

## Unified sample format

Each dataset is normalized into:

```json
{
  "id": "sample-id",
  "image_path": "/abs/or/rel/path.jpg",
  "question": "What is to the left of the car?",
  "answer": "tree",
  "answers": ["tree"],
  "metadata": {
    "dataset": "gqa",
    "split": "validation"
  }
}
```

## Recommended first experiments

- `gqa` + `qwen3_vl_4b` + `baseline`
- `gqa` + `qwen3_vl_4b` + `grounded`
- `gqa` + `qwen3_vl_4b` + `grounded_conf`

Then add:

- `vizwiz` + `qwen3_vl_4b`
- `vqa_v2` + `qwen3_vl_4b`

## Notes

- `GroundingDINO` needs entity queries. This code extracts lightweight noun phrases with spaCy.
- If a dataset has multiple human answers, the default metric is normalized exact match against the canonical answer and token F1 against the canonical answer. You can extend it for official VQA scoring later.
- `internvl2_5_4b` and `phi3_vision` backends are scaffolded but marked as optional because model APIs can vary by release.
