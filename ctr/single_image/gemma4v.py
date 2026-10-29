"""
Gemma-4-12B (vision) inference v2 — stops the chat-template loop.

What changed vs gemma4v.py:
  * eos_token_id wired up at generate() time so the model actually stops at
    <end_of_turn> instead of looping into a fresh user/model turn.
  * max_new_tokens default 256 -> 64 (answers are short; less rope = less loop).
  * Output split on BOTH <end_of_turn> and <start_of_turn> after decode, since
    skip_special_tokens=True can leak the literal text either way.
  * Strips a leading "उत्तर:" / "Answer:" prefix the model sometimes adds.

Usage:
    python gemma4v.py --image ../../data/TRIFLE/images/hin/hin-1.png \
        --prompt "कुल औसत स्टंटेड और वेस्टेड बच्चों का प्रतिशत कितना है?"
"""

import argparse
import re
import time
import warnings

warnings.filterwarnings("ignore", category=FutureWarning, module="transformers")
warnings.filterwarnings("ignore", category=FutureWarning, module="huggingface_hub")

import torch
from PIL import Image
from transformers import AutoProcessor

try:
    from transformers import AutoModelForMultimodalLM as ModelCls
except ImportError:
    from transformers import AutoModelForImageTextToText as ModelCls

import os
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODEL_PATH = os.path.join(REPO_ROOT, "checkpoints", "vlms", "Gemma-4-12B")

PROMPT_TEMPLATE = (
    "Look at the table in the image and answer the following question concisely. "
    "Give only the answer, no explanation.\n"
    "Question: {question}\n"
    "Answer:"
)


def clean_answer(text: str) -> str:
    for marker in ("<end_of_turn>", "<start_of_turn>"):
        if marker in text:
            text = text.split(marker, 1)[0]
    text = re.sub(r"^\s*(उत्तर|Answer)\s*[:：]\s*", "", text)
    return text.strip()


def print_gpu_info():
    n = torch.cuda.device_count()
    print(f"GPUs available: {n}")
    for i in range(n):
        props = torch.cuda.get_device_properties(i)
        print(f"  cuda:{i} — {props.name}, {props.total_memory / 1e9:.1f} GB")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image",          required=True)
    p.add_argument("--prompt",         required=True)
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--model-path",     default=MODEL_PATH)
    args = p.parse_args()

    print_gpu_info()
    image = Image.open(args.image).convert("RGB")

    print(f"\nLoading {args.model_path} (using {ModelCls.__name__}) ...")
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(args.model_path)
    model = ModelCls.from_pretrained(
        args.model_path, dtype=torch.bfloat16, device_map="auto"
    ).eval()
    print(f"Model loaded in {time.time()-t0:.1f}s")

    first_device = next(model.parameters()).device
    prompt_text = (
        f"<bos><start_of_turn>user\n<|image|>\n"
        f"{PROMPT_TEMPLATE.format(question=args.prompt)}"
        f"<end_of_turn>\n<start_of_turn>model\n"
    )
    inputs = processor(
        text=prompt_text, images=[image], return_tensors="pt", max_image_size=512,
    ).to(first_device)

    # <end_of_turn> is multi-token in Gemma-4's vocab, so it can't be passed as
    # a single eos id. Stop at newline (id 107) which immediately follows the
    # answer, plus the canonical eos.
    newline_id = processor.tokenizer.convert_tokens_to_ids("\n")
    eos_id     = processor.tokenizer.eos_token_id
    stop_ids   = list({newline_id, eos_id} - {None})

    print("-" * 60)
    t1 = time.time()
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            eos_token_id=stop_ids,
        )
    elapsed = time.time() - t1

    new_tokens = out[:, inputs["input_ids"].shape[1]:]
    text = processor.batch_decode(
        new_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False,
    )[0]
    answer = clean_answer(text)
    print(answer)
    print("-" * 60)
    n_new = new_tokens.shape[1]
    print(f"[done] {n_new} tokens in {elapsed:.1f}s ({n_new/elapsed:.1f} tok/s)")


if __name__ == "__main__":
    main()

