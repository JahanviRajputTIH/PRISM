"""
GLM-4.1V-9B-Thinking inference v2 — recovers from <think> truncation.

What changed vs glm41v.py:
  * max_new_tokens 2048 -> 4096 so long thinking chains close
  * Robust answer extraction: tries <|begin_of_box|> first, then text after
    </think>, then mines "the answer is X" patterns from a truncated think
    block. Returns "" only when nothing extractable was generated.

Usage:
    python glm41v.py --image ../../data/TRIFLE/images/hin/hin-1.png \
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
from transformers import AutoProcessor, Glm4vForConditionalGeneration

import os
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODEL_PATH = os.path.join(REPO_ROOT, "checkpoints", "vlms", "GLM-4.1V-9B-Thinking")

PROMPT_TEMPLATE = (
    "Look at the table in the image and answer the following question concisely. "
    "Give only the answer, no explanation.\n"
    "Question: {question}\n"
    "Answer:"
)


def extract_answer(text: str) -> str:
    # Happy path: model emitted <answer><|begin_of_box|>X<|end_of_box|></answer>
    box = re.search(r"<\|begin_of_box\|>(.*?)<\|end_of_box\|>", text, re.DOTALL)
    if box:
        return box.group(1).strip()

    # <think> closed but no box tags — take what comes after.
    if "</think>" in text:
        tail = text.split("</think>", 1)[1]
        tail = re.sub(r"<[^>]+>", "", tail).strip()
        if tail:
            return tail

    # Truncated mid-think — mine for "the answer is X" inside the reasoning.
    body = re.sub(r"<think>", "", text)
    patterns = [
        r"[Tt]he answer is[:\s]+([^\n.]+?)(?:[.\n]|$)",
        r"[Ss]o (?:the )?(?:answer|result)[\s\w]*(?:is|=)[:\s]+([^\n.]+?)(?:[.\n]|$)",
        r"[Aa]nswer[:\s]+([^\n.]+?)(?:[.\n]|$)",
    ]
    for pat in patterns:
        m = re.search(pat, body)
        if m:
            return m.group(1).strip(" '\"")
    return ""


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
    p.add_argument("--max-new-tokens", type=int, default=4096)
    p.add_argument("--model-path",     default=MODEL_PATH)
    args = p.parse_args()

    print_gpu_info()
    image = Image.open(args.image).convert("RGB")

    print(f"\nLoading {args.model_path} ...")
    t0 = time.time()
    model = Glm4vForConditionalGeneration.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, device_map="auto"
    ).eval()
    processor = AutoProcessor.from_pretrained(args.model_path, use_fast=False)
    print(f"Model loaded in {time.time()-t0:.1f}s")

    first_device = next(model.parameters()).device
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text",  "text":  PROMPT_TEMPLATE.format(question=args.prompt)},
    ]}]
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt",
    ).to(first_device)
    inputs.pop("token_type_ids", None)

    print("-" * 60)
    t1 = time.time()
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            use_cache=True,
        )
    elapsed = time.time() - t1

    new_tokens = out[:, inputs["input_ids"].shape[1]:]
    full = processor.batch_decode(new_tokens, skip_special_tokens=True,
                                   clean_up_tokenization_spaces=False)[0].strip()
    answer = extract_answer(full)
    print(answer)
    print("-" * 60)
    n_new = new_tokens.shape[1]
    closed = "</think>" in full
    print(f"[done] {n_new} tokens in {elapsed:.1f}s ({n_new/elapsed:.1f} tok/s) "
          f"think_closed={closed}")


if __name__ == "__main__":
    main()

