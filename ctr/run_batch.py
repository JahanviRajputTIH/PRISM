"""
Batch inference runner for ComTORQUE++ evaluation.

Usage:
    python run_batch.py --model qwen3vl --gt ../data/TRIFLE/trifle_qa.json
    python run_batch.py --model qwen3vl --gt ../data/TRIFLE/trifle_qa.json --resume
    python run_batch.py --model qwen3vl --gpu 0
    python run_batch.py --model qwen3vl --lang hin
    python run_batch.py --model qwen3vl --lang hin tel

Supported models: qwen3vl, gemma4v, glm41v, llama32v, molmo, phi4mm, deepseekvl2

Note: deepseekvl2 requires its own venv and the DeepSeek-VL2 source cloned to
third_party/DeepSeek-VL2. Run from the repo root with:
    third_party/DeepSeek-VL2/.venv/bin/python3 -u ctr/run_batch.py --model deepseekvl2 --resume

Image dirs are resolved automatically by image_name prefix.
"""

import argparse
import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore", category=FutureWarning, module="transformers")
warnings.filterwarnings("ignore", category=FutureWarning, module="huggingface_hub")

# ── Image folder map ──────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
TRIFLE_DIR = os.path.join(REPO_ROOT, "data", "TRIFLE")
VLM_DIR = os.path.join(REPO_ROOT, "checkpoints", "vlms")

IMAGE_DIRS = {
    "hin": os.path.join(TRIFLE_DIR, "images", "hin"),
    "tel": os.path.join(TRIFLE_DIR, "images", "tel"),
    "pun": os.path.join(TRIFLE_DIR, "images", "pun"),
}

MODEL_PATHS = {
    "qwen3vl":     os.path.join(VLM_DIR, "Qwen3-VL-8B-Instruct"),
    "gemma4v":     os.path.join(VLM_DIR, "Gemma-4-12B"),
    "glm41v":      os.path.join(VLM_DIR, "GLM-4.1V-9B-Thinking"),
    "llama32v":    os.path.join(VLM_DIR, "Llama-3.2-11B-Vision-Instruct"),
    "molmo":       os.path.join(VLM_DIR, "Molmo-7B-D-0924"),
    "phi4mm":      os.path.join(VLM_DIR, "Phi-4-multimodal-instruct"),
    "deepseekvl2": os.path.join(VLM_DIR, "deepseek-vl2-tiny"),
}

PROMPT_TEMPLATE = (
    "Look at the table in the image and answer the following question concisely. "
    "Give only the answer, no explanation.\n"
    "Question: {question}\n"
    "Answer:"
)


def resolve_image_path(image_name: str) -> str:
    lang = image_name.split("-")[0]
    folder = IMAGE_DIRS.get(lang)
    if folder is None:
        raise ValueError(f"Unknown language prefix in image name: {image_name}")
    path = os.path.join(folder, image_name)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Image not found: {path}")
    return path


# ── Per-model loaders ─────────────────────────────────────────────────────────

def load_qwen3vl(model_path):
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, device_map="sequential"
    ).eval()
    processor = AutoProcessor.from_pretrained(model_path)
    return model, processor


def infer_qwen3vl(model, processor, image, question):
    import torch
    first_device = next(model.parameters()).device
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text",  "text": PROMPT_TEMPLATE.format(question=question)},
    ]}]
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt",
    ).to(first_device)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=128, do_sample=False)
    new_tokens = out[:, inputs["input_ids"].shape[1]:]
    return processor.batch_decode(new_tokens, skip_special_tokens=True,
                                   clean_up_tokenization_spaces=False)[0].strip()


def load_gemma4v(model_path):
    import torch
    from transformers import AutoProcessor
    try:
        from transformers import AutoModelForMultimodalLM as ModelCls
    except ImportError:
        from transformers import AutoModelForImageTextToText as ModelCls
    processor = AutoProcessor.from_pretrained(model_path)
    model = ModelCls.from_pretrained(
        model_path, dtype=torch.bfloat16, device_map="auto"
    ).eval()
    return model, processor


def infer_gemma4v(model, processor, image, question):
    import torch
    first_device = next(model.parameters()).device
    prompt_text = (
        f"<bos><start_of_turn>user\n<|image|>\n"
        f"{PROMPT_TEMPLATE.format(question=question)}"
        f"<end_of_turn>\n<start_of_turn>model\n"
    )
    inputs = processor(
        text=prompt_text, images=[image], return_tensors="pt", max_image_size=512
    ).to(first_device)
    # <end_of_turn> is multi-token in this vocab; stop at newline (id=107) instead
    newline_id = processor.tokenizer.convert_tokens_to_ids("\n")
    eos_id     = processor.tokenizer.eos_token_id
    stop_ids   = list({newline_id, eos_id} - {None})
    with torch.inference_mode():
        out = model.generate(
            **inputs, max_new_tokens=128, do_sample=False,
            eos_token_id=stop_ids,
        )
    new_tokens = out[:, inputs["input_ids"].shape[1]:]
    text = processor.batch_decode(new_tokens, skip_special_tokens=True,
                                   clean_up_tokenization_spaces=False)[0]
    text = text.split("<end_of_turn>")[0].strip()
    return text


def load_glm41v(model_path):
    import torch
    from transformers import AutoProcessor, Glm4vForConditionalGeneration
    model = Glm4vForConditionalGeneration.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, device_map="auto"
    ).eval()
    processor = AutoProcessor.from_pretrained(model_path, use_fast=False)
    return model, processor


def infer_glm41v(model, processor, image, question):
    import re
    import torch
    first_device = next(model.parameters()).device
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text",  "text": PROMPT_TEMPLATE.format(question=question)},
    ]}]
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt",
    ).to(first_device)
    inputs.pop("token_type_ids", None)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=2048, do_sample=False, use_cache=True)
    new_tokens = out[:, inputs["input_ids"].shape[1]:]
    text = processor.batch_decode(new_tokens, skip_special_tokens=True,
                                   clean_up_tokenization_spaces=False)[0].strip()
    # Strip <think>...</think> block, then extract answer from box tags
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    box = re.search(r"<\|begin_of_box\|>(.*?)<\|end_of_box\|>", text, re.DOTALL)
    if box:
        text = box.group(1).strip()
    else:
        text = re.sub(r"<[^>]+>", "", text).strip()
    return text


def load_llama32v(model_path):
    import torch
    from transformers import AutoProcessor, MllamaForConditionalGeneration
    model = MllamaForConditionalGeneration.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, device_map="auto"
    ).eval()
    processor = AutoProcessor.from_pretrained(model_path)
    return model, processor


LLAMA_PROMPT_TEMPLATE = (
    "You are a table question answering assistant. "
    "Answer the question using only the data in the table. "
    "Reply with ONLY the answer value — no sentences, no explanation, no punctuation at the end.\n"
    "Question: {question}\n"
    "Answer:"
)


def _clean_llama_output(text: str) -> str:
    import re
    text = text.strip()
    # Strip trailing punctuation
    text = text.rstrip(".")
    # If model wrote a full sentence ending in the answer after "is" or "=", extract it
    # e.g. "The value is 53.8%" -> "53.8%"  |  "... = 1192." -> "1192"
    m = re.search(r'=\s*([^\s=]+)\s*$', text)
    if m:
        return m.group(1).rstrip(".")
    m = re.search(r'\bis\s+([^\s]+)\s*$', text, re.IGNORECASE)
    if m:
        return m.group(1).rstrip(".")
    return text


def infer_llama32v(model, processor, image, question):
    import torch
    messages = [{"role": "user", "content": [
        {"type": "image"},
        {"type": "text", "text": LLAMA_PROMPT_TEMPLATE.format(question=question)},
    ]}]
    text = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(
        images=image, text=text, add_special_tokens=False, return_tensors="pt"
    ).to(model.device)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=128, do_sample=False)
    new_tokens = out[:, inputs["input_ids"].shape[1]:]
    raw = processor.batch_decode(new_tokens, skip_special_tokens=True,
                                  clean_up_tokenization_spaces=False)[0]
    return _clean_llama_output(raw)


def load_molmo(model_path):
    import torch

    # Patches required for Molmo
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
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, trust_remote_code=True,
        torch_dtype=torch.bfloat16, device_map="sequential"
    ).eval()
    return model, processor


def infer_molmo(model, processor, image, question):
    import torch
    first_device = next(model.parameters()).device
    inputs = processor.process(
        images=[image], text=PROMPT_TEMPLATE.format(question=question)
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
        torch.cumsum(attention_mask.to(torch.int32), dim=-1) - 1, min=0
    )
    append_last_valid_logits = attention_mask.long().sum(dim=-1) - 1
    attention_mask = torch.cat(
        [attention_mask, attention_mask.new_ones((batch_size, 128))], dim=1
    )
    with torch.inference_mode():
        out = model.generate(
            input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            images=inputs.get("images"),
            image_masks=inputs.get("image_masks"),
            image_input_idx=inputs.get("image_input_idx"),
            append_last_valid_logits=append_last_valid_logits,
            max_new_tokens=128,
            use_cache=True,
        )
    new_tokens = out[0, seq_len:]
    return processor.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def load_phi4mm(model_path):
    import torch
    from transformers import AutoModelForCausalLM, AutoProcessor, GenerationConfig

    def get_attn_impl():
        if not torch.cuda.is_available():
            return "eager"
        if torch.cuda.get_device_capability(0)[0] < 8:
            return "eager"
        try:
            import flash_attn  # noqa
            return "flash_attention_2"
        except ImportError:
            return "eager"

    attn_impl = get_attn_impl()
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        _attn_implementation=attn_impl,
        device_map={"": "cuda:0"},
    ).eval()
    gen_cfg = GenerationConfig.from_pretrained(model_path)
    return model, (processor, gen_cfg)


PHI4_PROMPT_TEMPLATE = (
    "You are a table question answering assistant. "
    "Answer the question using only the data in the table. "
    "Reply with ONLY the answer value. "
    "Do not add units, punctuation, or extra words unless they are part of the answer.\n"
    "Question: {question}\n"
    "Answer:"
)


def infer_phi4mm(model, processor_tuple, image, question):
    import torch
    processor, gen_cfg = processor_tuple
    first_device = next(model.parameters()).device
    user_text = (
        f"<|user|><|image_1|>"
        f"{PHI4_PROMPT_TEMPLATE.format(question=question)}"
        f"<|end|><|assistant|>"
    )
    inputs = processor(text=user_text, images=[image], return_tensors="pt").to(first_device)
    with torch.inference_mode():
        out = model.generate(
            **inputs, max_new_tokens=128, generation_config=gen_cfg, do_sample=False
        )
    new_tokens = out[:, inputs["input_ids"].shape[1]:]
    return processor.batch_decode(new_tokens, skip_special_tokens=True,
                                   clean_up_tokenization_spaces=False)[0].strip()


# ── deepseekvl2 (requires DeepSeek-VL2/ source on sys.path; run from its venv) ─

def load_deepseekvl2(model_path):
    import torch
    deepseek_src = os.path.join(REPO_ROOT, "third_party", "DeepSeek-VL2")
    if deepseek_src not in sys.path:
        sys.path.insert(0, deepseek_src)

    from transformers import AutoModelForCausalLM
    from deepseek_vl2.models import DeepseekVLV2Processor

    processor = DeepseekVLV2Processor.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    ).cuda().eval()
    return model, processor


DEEPSEEKVL2_SYSTEM = (
    "You are a table question answering assistant. "
    "Look at the table in the image and answer the question. "
    "Reply with ONLY the final answer value — no explanation, no working, no sentences."
)


def infer_deepseekvl2(model, processor, image, question):
    import torch
    tokenizer = processor.tokenizer
    prompt = (
        f"<image>\n"
        f"Question: {question}\n"
        f"Answer (give only the value, nothing else):"
    )
    conversation = [
        {"role": "<|User|>", "content": prompt, "images": [image]},
        {"role": "<|Assistant|>", "content": ""},
    ]
    prepare = processor(
        conversations=conversation,
        images=[image],
        force_batchify=True,
        system_prompt=DEEPSEEKVL2_SYSTEM,
    ).to(model.device)
    inputs_embeds = model.prepare_inputs_embeds(**prepare)

    with torch.inference_mode():
        out = model.language.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=prepare.attention_mask,
            pad_token_id=tokenizer.eos_token_id,
            bos_token_id=tokenizer.bos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            max_new_tokens=64,
            do_sample=False,
            use_cache=True,
        )
    text = tokenizer.decode(out[0], skip_special_tokens=True).strip()
    # Take only first line — kills any stray reasoning
    return text.split("\n")[0].strip()


# ── Model registry ────────────────────────────────────────────────────────────

MODELS = {
    "qwen3vl":     (load_qwen3vl,     infer_qwen3vl),
    "gemma4v":     (load_gemma4v,     infer_gemma4v),
    "glm41v":      (load_glm41v,      infer_glm41v),
    "llama32v":    (load_llama32v,    infer_llama32v),
    "molmo":       (load_molmo,       infer_molmo),
    "phi4mm":      (load_phi4mm,      infer_phi4mm),
    "deepseekvl2": (load_deepseekvl2, infer_deepseekvl2),
}


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model",      required=True, choices=list(MODELS.keys()))
    p.add_argument("--gt",         default=os.path.join(TRIFLE_DIR, "trifle_qa.json"))
    p.add_argument("--output-dir", default=os.path.join(REPO_ROOT, "outputs", "ctr"))
    p.add_argument("--model-path", default=None, help="Override default model path")
    p.add_argument("--gpu",        default=None, help="Set CUDA_VISIBLE_DEVICES (e.g. 0)")
    p.add_argument("--resume",     action="store_true", help="Skip already-completed indices")
    p.add_argument("--lang",       nargs="+", choices=["hin", "tel", "pun"], default=None,
                   help="Filter to one or more languages, e.g. --lang hin tel")
    args = p.parse_args()

    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    os.makedirs(args.output_dir, exist_ok=True)

    # Build output filename — append lang suffix when filtering
    lang_suffix = "_" + "_".join(sorted(args.lang)) if args.lang else ""
    out_path = os.path.join(args.output_dir, f"{args.model}{lang_suffix}_preds.json")

    # Load GT
    with open(args.gt) as f:
        gt_data = json.load(f)

    # Filter by language if requested
    if args.lang:
        lang_set = set(args.lang)
        gt_data = [r for r in gt_data if r["image_name"].split("-")[0] in lang_set]
        print(f"Language filter: {args.lang} → {len(gt_data)} entries")

    # Drop entries whose image file doesn't exist — never run or evaluate them
    def image_exists(image_name):
        lang = image_name.split("-")[0]
        folder = IMAGE_DIRS.get(lang)
        return folder is not None and os.path.exists(os.path.join(folder, image_name))

    before = len(gt_data)
    gt_data = [r for r in gt_data if image_exists(r["image_name"])]
    missing = before - len(gt_data)
    if missing:
        print(f"Skipped {missing} entries with missing images → {len(gt_data)} available")

    # Resume: load existing results and skip done indices
    done_indices = set()
    results = []
    if args.resume and os.path.exists(out_path):
        with open(out_path) as f:
            results = json.load(f)
        done_indices = {r["index"] for r in results}
        print(f"Resuming: {len(done_indices)} entries already done")

    pending = [r for r in gt_data if r["index"] not in done_indices]
    print(f"Pending: {len(pending)} / {len(gt_data)} entries")
    if not pending:
        print("Nothing to do.")
        return

    # Load model
    model_path = args.model_path or MODEL_PATHS[args.model]
    load_fn, infer_fn = MODELS[args.model]
    print(f"\nLoading {args.model} from {model_path} ...")
    t0 = time.time()
    model, processor = load_fn(model_path)
    print(f"Model loaded in {time.time()-t0:.1f}s\n")

    from PIL import Image

    for i, entry in enumerate(pending):
        t1 = time.time()
        try:
            img_path = resolve_image_path(entry["image_name"])
            image = Image.open(img_path).convert("RGB")
            pred = infer_fn(model, processor, image, entry["question"])
        except FileNotFoundError as e:
            print(f"  [MISSING IMAGE] index={entry['index']} — {e}")
            pred = ""
        except Exception as e:
            print(f"  [ERROR] index={entry['index']} — {e}")
            pred = ""

        elapsed = time.time() - t1
        results.append({
            "index":      entry["index"],
            "image_name": entry["image_name"],
            "question":   entry["question"],
            "gt":         entry["answer"],
            "pred":       pred,
        })

        print(f"[{i+1}/{len(pending)}] idx={entry['index']} | {entry['image_name']} | "
              f"{elapsed:.1f}s | gt={entry['answer']!r} | pred={pred!r}")

        # Save after every entry so resume works on crash
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\nDone. Results saved to {out_path}")


if __name__ == "__main__":
    main()

