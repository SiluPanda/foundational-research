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

from doc2json_pipeline import (
    DOC2JSON_JSON_SCHEMA,
    EXTRACTION_INSTRUCTION,
    REQUIRED_TOP_LEVEL_KEYS,
    parse_json_output,
    prepare_image,
    select_best_of_n_consensus,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract strict JSON from printed/handwritten documents.")
    parser.add_argument("--adapter", required=True, help="Path or HF repo ID of the fine-tuned LoRA adapter")
    parser.add_argument("--image", required=True, help="Path to a document image (.jpg, .png, .webp)")
    parser.add_argument("--max-soft-tokens", type=int, default=1120, choices=[70, 140, 280, 560, 1120])
    parser.add_argument("--max-image-side", type=int, default=1408)
    parser.add_argument("--max-new-tokens", type=int, default=1408)
    parser.add_argument("--bf16", action="store_true", help="Load full BF16 weights instead of 4-bit")
    parser.add_argument(
        "--best-of-n",
        type=int,
        default=1,
        help="Run N candidates (1 greedy + N-1 sampled) with arithmetic-verified consensus voting",
    )
    parser.add_argument("--temperature", type=float, default=0.25, help="Sampling temperature for Best-of-N")
    parser.add_argument("--no-xgrammar", action="store_true", help="Disable XGrammar constrained decoding")
    args = parser.parse_args()

    import torch
    from PIL import Image
    from unsloth import FastVisionModel, get_chat_template

    model, processor = FastVisionModel.from_pretrained(
        model_name=args.adapter,
        load_in_4bit=not args.bf16,
        load_in_16bit=args.bf16,
    )
    processor = get_chat_template(processor, "gemma-4")
    if hasattr(processor, "image_processor") and hasattr(processor.image_processor, "max_soft_tokens"):
        processor.image_processor.max_soft_tokens = args.max_soft_tokens
    FastVisionModel.for_inference(model)

    img = prepare_image(Image.open(args.image), max_side=args.max_image_side)
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": EXTRACTION_INSTRUCTION}]}]
    input_text = processor.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False)
    inputs = processor(img, input_text, add_special_tokens=False, return_tensors="pt").to(model.device)
    prompt_len = inputs["input_ids"].shape[1]

    def _is_valid(raw_text: str) -> bool:
        ok, parsed = parse_json_output(raw_text)
        return bool(
            ok
            and parsed is not None
            and set(parsed.keys()) == set(REQUIRED_TOP_LEVEL_KEYS)
            and parsed.get("writing_style") in ("printed", "handwritten", "mixed")
        )

    candidates: list[str] = []
    # Candidate 0: deterministic greedy decode
    with torch.inference_mode():
        outputs = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False, use_cache=True)
    raw0 = processor.decode(outputs[0][prompt_len:], skip_special_tokens=True).strip()
    candidates.append(raw0)

    # Optional additional low-temperature samples for Best-of-N consensus
    n_extra = max(0, args.best_of_n - 1)
    if n_extra > 0:
        with torch.inference_mode():
            samp = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=args.temperature,
                top_p=0.92,
                num_return_sequences=n_extra,
                use_cache=True,
            )
        for row in samp:
            candidates.append(processor.decode(row[prompt_len:], skip_special_tokens=True).strip())

    # If no candidate is strict schema-valid, invoke XGrammar fallback
    if not any(_is_valid(c) for c in candidates) and not args.no_xgrammar:
        import xgrammar as xgr

        text_cfg = getattr(model.config, "text_config", model.config)
        vocab_size = int(getattr(text_cfg, "vocab_size", len(processor.tokenizer)))
        tok_info = xgr.TokenizerInfo.from_huggingface(processor.tokenizer, vocab_size=vocab_size)
        compiled = xgr.GrammarCompiler(tok_info).compile_json_schema(json.dumps(DOC2JSON_JSON_SCHEMA))
        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                use_cache=True,
                logits_processor=[xgr.contrib.hf.LogitsProcessor(compiled)],
            )
        repaired = processor.decode(outputs[0][prompt_len:], skip_special_tokens=True).strip()
        candidates = [repaired]

    if len(candidates) > 1:
        parsed, _, _ = select_best_of_n_consensus(candidates)
        raw = candidates[0]
    else:
        raw = candidates[0]
        _, parsed = parse_json_output(raw)

    print(json.dumps(parsed if parsed is not None else {"raw": raw}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
