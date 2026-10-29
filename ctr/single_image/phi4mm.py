"""
Phi-4-multimodal-instruct inference.

Usage:
    python phi4mm.py --image testDataImages/foo.png --prompt "Describe this image."
"""

import argparse
import time
import warnings

warnings.filterwarnings("ignore", category=FutureWarning, module="transformers")
warnings.filterwarnings("ignore", category=FutureWarning, module="huggingface_hub")

import torch

# ── Patch: allow .item() on meta tensors during Phi-4-MM audio encoder init ──
# def _patched_meta_scalar(a):
#     if a.device.type == 'meta':
#         return 0
#     from torch._meta_registrations import meta_local_scalar_dense
#     return meta_local_scalar_dense(a)

# torch.ops.aten._local_scalar_dense.default = _patched_meta_scalar
# ─────────────────────────────────────────────────────────────────────────────

from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor, GenerationConfig

import os
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODEL_PATH = os.path.join(REPO_ROOT, "checkpoints", "vlms", "Phi-4-multimodal-instruct")


def print_gpu_info():
    n = torch.cuda.device_count()
    print(f"GPUs available: {n}")
    for i in range(n):
        props = torch.cuda.get_device_properties(i)
        print(f"  cuda:{i} — {props.name}, {props.total_memory / 1e9:.1f} GB")


def get_attn_impl():
    if not torch.cuda.is_available():
        return "eager"
    if torch.cuda.get_device_capability(0)[0] < 8:
        return "eager"
    try:
        import flash_attn  # noqa: F401
        return "flash_attention_2"
    except ImportError:
        print("flash_attn not installed, falling back to eager")
        return "eager"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image",          required=True)
    p.add_argument("--prompt",         required=True)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--model-path",     default=MODEL_PATH)
    args = p.parse_args()

    print_gpu_info()
    image = Image.open(args.image).convert("RGB")
    attn_impl = get_attn_impl()

    # --- Load ---
    print(f"\nLoading {args.model_path} (attn={attn_impl}) ...")
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(
        args.model_path,
        trust_remote_code=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        _attn_implementation=attn_impl,
        device_map={"": "cuda:0"},
    ).eval()
    gen_cfg = GenerationConfig.from_pretrained(args.model_path)
    print(f"Model loaded in {time.time()-t0:.1f}s")
    print(f"Device: {next(model.parameters()).device}")

    # --- Inputs ---
    first_device = next(model.parameters()).device
    user_text = f"<|user|><|image_1|>{args.prompt}<|end|><|assistant|>"
    inputs = processor(
        text=user_text,
        images=[image],
        return_tensors="pt",
    ).to(first_device)

    # --- Generate ---
    print("-" * 60)
    t1 = time.time()
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            generation_config=gen_cfg,
            do_sample=False,
        )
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
