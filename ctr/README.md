# Complex Table Reasoning (CTR) on TRIFLE

Batch inference of end-to-end VLMs that answer TRIFLE questions directly from the table image (the "End-to-end VLMs" block of Table 10).

| File | Purpose |
|---|---|
| `run_batch.py` | Runs one VLM over all TRIFLE QA pairs, saving after every sample so `--resume` works |
| `single_image/*.py` | Standalone single-image / single-prompt scripts per model, useful for debugging |

Supported `--model` values: `qwen3vl`, `gemma4v`, `glm41v`, `llama32v`, `molmo`, `phi4mm`, `deepseekvl2`.

## Setup

Download each model from Hugging Face into `checkpoints/vlms/` (folder names in `checkpoints/README.md`), or pass `--model-path`. TRIFLE images go in `data/TRIFLE/images/{hin,tel,pun}/` and the QA file at `data/TRIFLE/trifle_qa.json`:

```json
[ { "index": 0, "image_name": "hin-1.png", "question": "...", "answer": "53.80%" }, ... ]
```

## Run

```bash
python ctr/run_batch.py --model qwen3vl
python ctr/run_batch.py --model qwen3vl --lang hin tel --gpu 0 --resume
```

Predictions are written to `outputs/ctr/<model>[_<langs>]_preds.json` with `index`, `image_name`, `question`, `gt` and `pred`. Entries whose image is missing are skipped.

Model-specific notes: Llama-3.2-Vision, Phi-4 and DeepSeek-VL2 use stricter "answer only" prompts; GLM-4.1V-Thinking's `<think>` block is stripped and the boxed answer extracted. DeepSeek-VL2 needs its own environment with the source cloned to `third_party/DeepSeek-VL2`:

```bash
git clone https://github.com/deepseek-ai/DeepSeek-VL2.git third_party/DeepSeek-VL2
```
