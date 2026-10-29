
"""
Qwen3-VL-8B-Instruct inference.

Usage:
    python qwen3vl.py --image testDataImages/foo.png --prompt "Describe this image."
"""

import argparse
import time
import warnings

warnings.filterwarnings("ignore", category=FutureWarning, module="transformers")
warnings.filterwarnings("ignore", category=FutureWarning, module="huggingface_hub")

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

import os
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODEL_PATH = os.path.join(REPO_ROOT, "checkpoints", "vlms", "Qwen3-VL-8B-Instruct")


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
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--model-path",     default=MODEL_PATH)
    args = p.parse_args()

    print_gpu_info()
    image = Image.open(args.image).convert("RGB")

    # --- Load ---
    print(f"\nLoading {args.model_path} ...")
    t0 = time.time()
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="sequential",
    ).eval()
    processor = AutoProcessor.from_pretrained(args.model_path)
    print(f"Model loaded in {time.time()-t0:.1f}s")
    if hasattr(model, "hf_device_map"):
        print(f"Device map: {model.hf_device_map}")

    # --- Inputs ---
    first_device = next(model.parameters()).device
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text",  "text":  args.prompt},
    ]}]
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(first_device)

    # --- Generate ---
    print("-" * 60)
    t1 = time.time()
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
    elapsed = time.time() - t1

    # --- Decode ---
    new_tokens = out[:, inputs["input_ids"].shape[1]:]
    text = processor.batch_decode(
        new_tokens,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]
    print(text)
    print("-" * 60)
    n_new = new_tokens.shape[1]
    print(f"[done] {n_new} tokens in {elapsed:.1f}s ({n_new/elapsed:.1f} tok/s)")


if __name__ == "__main__":
    main()
