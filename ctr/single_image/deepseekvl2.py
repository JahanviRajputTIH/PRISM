"""
DeepSeek-VL2-Tiny (MoE) inference.

Requires the deepseek_vl package, NOT pure transformers:
    git clone https://github.com/deepseek-ai/DeepSeek-VL2.git
    pip install -e DeepSeek-VL2

Usage:
    python deepseekvl2.py --image testDataImages/foo.png --prompt "Describe this image."
"""

import argparse
import time
import warnings

warnings.filterwarnings("ignore", category=FutureWarning, module="transformers")
warnings.filterwarnings("ignore", category=FutureWarning, module="huggingface_hub")

import torch
from PIL import Image
from transformers import AutoModelForCausalLM
from deepseek_vl2.models import DeepseekVLV2Processor

import os
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODEL_PATH = os.path.join(REPO_ROOT, "checkpoints", "vlms", "deepseek-vl2-tiny")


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
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--model-path",     default=MODEL_PATH)
    args = p.parse_args()

    print_gpu_info()
    image = Image.open(args.image).convert("RGB")

    # --- Load ---
    print(f"\nLoading {args.model_path} ...")
    t0 = time.time()
    processor = DeepseekVLV2Processor.from_pretrained(args.model_path)
    tokenizer = processor.tokenizer
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    ).cuda().eval()
    print(f"Model loaded in {time.time()-t0:.1f}s")

    # --- Prepare inputs ---
    conversation = [
        {"role": "<|User|>", "content": f"<image>\n{args.prompt}", "images": [image]},
        {"role": "<|Assistant|>", "content": ""},
    ]
    prepare = processor(
        conversations=conversation,
        images=[image],
        force_batchify=True,
        system_prompt="",
    ).to(model.device)
    inputs_embeds = model.prepare_inputs_embeds(**prepare)

    # --- Generate ---
    print("-" * 60)
    t1 = time.time()
    with torch.inference_mode():
        out = model.language.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=prepare.attention_mask,
            pad_token_id=tokenizer.eos_token_id,
            bos_token_id=tokenizer.bos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            use_cache=True,
        )
    elapsed = time.time() - t1

    # --- Decode ---
    text = tokenizer.decode(out[0], skip_special_tokens=True)
    print(text)
    print("-" * 60)
    n_new = out.shape[1]
    print(f"[done] {n_new} tokens in {elapsed:.1f}s ({n_new/elapsed:.1f} tok/s)")


if __name__ == "__main__":
    main()
