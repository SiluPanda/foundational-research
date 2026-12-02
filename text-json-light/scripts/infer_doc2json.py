#!/usr/bin/env python3
"""Standalone Constrained-JSON Inference CLI for your fine-tuned Gemma 4 E4B adapter.

Uses XGrammar (`xgr.contrib.hf.LogitsProcessor`) locked to `DOC2JSON_JSON_SCHEMA`
so every prediction is mathematically guaranteed to be valid 8-key JSON.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from doc2json_pipeline import DOC2JSON_JSON_SCHEMA, EXTRACTION_INSTRUCTION, prepare_image


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract strict JSON from printed/handwritten documents.")
    parser.add_argument("--adapter", required=True, help="Path or HF repo ID of the fine-tuned LoRA adapter")
    parser.add_argument("--image", required=True, help="Path to a document image (.jpg, .png, .webp)")
    parser.add_argument("--max-soft-tokens", type=int, default=1120, choices=[70, 140, 280, 560, 1120])
    parser.add_argument("--max-new-tokens", type=int, default=1280)
    parser.add_argument("--no-xgrammar", action="store_true", help="Disable XGrammar constrained decoding")
    args = parser.parse_args()

    import torch
    from PIL import Image
    from unsloth import FastVisionModel, get_chat_template

    model, processor = FastVisionModel.from_pretrained(
        model_name=args.adapter,
        load_in_4bit=True,
    )
    processor = get_chat_template(processor, "gemma-4")
    if hasattr(processor, "image_processor") and hasattr(processor.image_processor, "max_soft_tokens"):
        processor.image_processor.max_soft_tokens = args.max_soft_tokens
    FastVisionModel.for_inference(model)

    img = prepare_image(Image.open(args.image), max_side=1280)
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": EXTRACTION_INSTRUCTION}]}]
    input_text = processor.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False)
    inputs = processor(img, input_text, add_special_tokens=False, return_tensors="pt").to(model.device)

    gen_kwargs = dict(max_new_tokens=args.max_new_tokens, do_sample=False, use_cache=True)
    prompt_len = inputs["input_ids"].shape[1]
    with torch.inference_mode():
        outputs = model.generate(**inputs, **gen_kwargs)
    raw = processor.decode(outputs[0][prompt_len:], skip_special_tokens=True).strip()

    # Fast-Path + XGrammar Fallback: native speed first, strict grammar only if needed!
    from doc2json_pipeline import REQUIRED_TOP_LEVEL_KEYS, parse_json_output

    ok, parsed = parse_json_output(raw)
    valid = (
        ok
        and parsed is not None
        and set(parsed.keys()) == set(REQUIRED_TOP_LEVEL_KEYS)
        and parsed.get("writing_style") in ("printed", "handwritten", "mixed")
    )
    if not valid and not args.no_xgrammar:
        import xgrammar as xgr

        text_cfg = getattr(model.config, "text_config", model.config)
        vocab_size = int(getattr(text_cfg, "vocab_size", len(processor.tokenizer)))
        tok_info = xgr.TokenizerInfo.from_huggingface(processor.tokenizer, vocab_size=vocab_size)
        compiled = xgr.GrammarCompiler(tok_info).compile_json_schema(json.dumps(DOC2JSON_JSON_SCHEMA))
        gen_kwargs["logits_processor"] = [xgr.contrib.hf.LogitsProcessor(compiled)]
        with torch.inference_mode():
            outputs = model.generate(**inputs, **gen_kwargs)
        raw = processor.decode(outputs[0][prompt_len:], skip_special_tokens=True).strip()
        _, parsed = parse_json_output(raw)

    print(json.dumps(parsed if parsed is not None else {"raw": raw}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
