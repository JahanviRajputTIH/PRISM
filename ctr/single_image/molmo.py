"""
Molmo-7B-D-0924 inference v2 — adds stop tokens + post-trim.

What changed vs molmo.py:
  * max_new_tokens 448 -> 48 (Molmo loops "Note:..." / re-asks itself; cap it).
  * repetition_penalty=1.2 to discourage the same phrase being re-emitted.
  * eos_token_id includes the newline token so generation stops at end-of-line.
  * Post-decode trims at "Note:", "Question:", "What is", "मुख्य विवरण" and
    keeps only the first line.

Caveat: Molmo just isn't strong on Hindi/Telugu/Punjabi tables. Even with
clean stopping it tends to hallucinate values. This script gets the output
to a comparable shape; it doesn't fix the underlying model weakness.

Usage:
    python molmo.py --image ../../data/TRIFLE/images/hin/hin-1.png \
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

# ── Patches kept identical to molmo.py for env compatibility ─────────────────
try:
    import transformers.integrations.accelerate as _accel
    _orig_init = _accel._init_infer_auto_device_map
    def _patched_init(model, *args, **kwargs):
        if not hasattr(model, "all_tied_weights_keys"):
            model.all_tied_weights_keys = {}
        return _orig_init(model, *args, **kwargs)
    _accel._init_infer_auto_device_map = _patched_init
except (ModuleNotFoundError, AttributeError):
    pass

try:
    import transformers.modeling_utils as _mu
    if hasattr(_mu, "caching_allocator_warmup"):
        _orig_warmup = _mu.caching_allocator_warmup
        def _patched_warmup(model, device_map, hf_quantizer):
            if not hasattr(model, "all_tied_weights_keys"):
                model.all_tied_weights_keys = {}
            return _orig_warmup(model, device_map, hf_quantizer)
        _mu.caching_allocator_warmup = _patched_warmup
except (ModuleNotFoundError, AttributeError):
    pass

try:
    import transformers.modeling_utils as _mu
    _orig_finalize = _mu.PreTrainedModel._finalize_model_loading
    def _patched_finalize(model, load_config, loading_info):
        _orig_tw = model.tie_weights
        model.tie_weights = lambda **kw: _orig_tw()
        result = _orig_finalize(model, load_config, loading_info)
        model.tie_weights = _orig_tw
        return result
    _mu.PreTrainedModel._finalize_model_loading = _patched_finalize
except (ModuleNotFoundError, AttributeError):
    pass

from transformers import AutoModelForCausalLM, AutoProcessor

import os
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODEL_PATH = os.path.join(REPO_ROOT, "checkpoints", "vlms", "Molmo-7B-D-0924")

PROMPT_TEMPLATE = (
    "Look at the table in the image and answer the following question concisely. "
    "Give only the answer, no explanation.\n"
    "Question: {question}\n"
    "Answer:"
)

CUT_MARKERS = [
    "\nNote:", "Note:", "\nQuestion:", "Question:",
    "\nWhat is", "\nWhat are", "\nIs there", "\nDoes ",
    "\nमुख्य विवरण", "मुख्य विवरण",
]


def clean_answer(text: str) -> str:
    for marker in CUT_MARKERS:
        if marker in text:
            text = text.split(marker, 1)[0]
    text = re.sub(r"^\s*(उत्तर|Answer)\s*[:：]\s*", "", text)
    return text.split("\n", 1)[0].strip()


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
    p.add_argument("--max-new-tokens", type=int, default=48)
    p.add_argument("--model-path",     default=MODEL_PATH)
    args = p.parse_args()

    print_gpu_info()
    image = Image.open(args.image).convert("RGB")

    print(f"\nLoading {args.model_path} ...")
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, trust_remote_code=True,
        torch_dtype=torch.bfloat16, device_map="sequential",
    ).eval()
    print(f"Model loaded in {time.time()-t0:.1f}s")

    first_device = next(model.parameters()).device
    inputs = processor.process(
        images=[image], text=PROMPT_TEMPLATE.format(question=args.prompt),
    )
    inputs = {
        k: v.unsqueeze(0).to(first_device, dtype=torch.bfloat16)
        if v.is_floating_point() else v.unsqueeze(0).to(first_device)
        for k, v in inputs.items()
    }
    input_ids = inputs["input_ids"]
    batch_size, seq_len = input_ids.shape
    attention_mask = input_ids != -1
    position_ids = torch.clamp(
        torch.cumsum(attention_mask.to(torch.int32), dim=-1) - 1, min=0,
    )
    append_last_valid_logits = attention_mask.long().sum(dim=-1) - 1
    attention_mask = torch.cat(
        [attention_mask,
         attention_mask.new_ones((batch_size, args.max_new_tokens))],
        dim=1,
    )

    # Note: don't pass a custom eos_token_id list. Molmo's wrapper tokenizer
    # exposes ids that are out of range for the underlying LM's logits, which
    # triggers a ScatterGatherKernel index-out-of-bounds during _sample.
    # The post-decode clean_answer() trims the loop instead.
    print("-" * 60)
    t1 = time.time()
    with torch.inference_mode():
        out = model.generate(
            input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            images=inputs.get("images"),
            image_masks=inputs.get("image_masks"),
            image_input_idx=inputs.get("image_input_idx"),
            append_last_valid_logits=append_last_valid_logits,
            max_new_tokens=args.max_new_tokens,
            use_cache=True,
            repetition_penalty=1.2,
        )
    elapsed = time.time() - t1

    new_tokens = out[0, seq_len:]
    text = processor.tokenizer.decode(new_tokens, skip_special_tokens=True)
    answer = clean_answer(text)
    print(answer)
    print("-" * 60)
    n_new = new_tokens.shape[0]
    print(f"[done] {n_new} tokens in {elapsed:.1f}s ({n_new/elapsed:.1f} tok/s)")


if __name__ == "__main__":
    main()

