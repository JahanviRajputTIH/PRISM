"""
Llama-3.2-11B-Vision-Instruct inference.

Usage:
    python llama32v.py --image testDataImages/foo.png --prompt "Describe this image."
"""

import argparse
import time

import torch
from PIL import Image
from transformers import AutoProcessor, MllamaForConditionalGeneration

import os
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODEL_PATH = os.path.join(REPO_ROOT, "checkpoints", "vlms", "Llama-3.2-11B-Vision-Instruct")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image",  required=True)
    p.add_argument("--prompt", required=True)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--model-path", default=MODEL_PATH)
    args = p.parse_args()

    image = Image.open(args.image).convert("RGB")

    print(f"Loading {args.model_path} ...")
    t0 = time.time()
    model = MllamaForConditionalGeneration.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    ).eval()
    processor = AutoProcessor.from_pretrained(args.model_path)
    print(f"Model loaded in {time.time()-t0:.1f}s")

    # Llama-3.2-V wants an empty {"type": "image"} placeholder + images= passed separately
    messages = [{"role": "user", "content": [
        {"type": "image"},
        {"type": "text", "text": args.prompt},
    ]}]
    text = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(
        images=image,
        text=text,
        add_special_tokens=False,
        return_tensors="pt",
    ).to(model.device)

    print("-" * 60)
    t1 = time.time()
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
    elapsed = time.time() - t1

    new_tokens = out[:, inputs["input_ids"].shape[1]:]
    response = processor.batch_decode(new_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    print(response)
    print("-" * 60)
    n_new = new_tokens.shape[1]
    print(f"[done] {n_new} tokens in {elapsed:.1f}s ({n_new/elapsed:.1f} tok/s)")


if __name__ == "__main__":
    main()
