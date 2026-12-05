#!/usr/bin/env python3
"""Standalone Constrained-JSON Inference CLI for Gemma 4 E4B Document-to-JSON (v5 Apex).

Supports:
  1. Default Canonical 8-Key Schema (`DOC2JSON_JSON_SCHEMA` + XGrammar FSM).
  2. Dynamic Custom-Schema Mode (`--schema-template '{"vendor": "string | null", "total": "string | null"}'`).
  3. Lossless Pixel-Area Vision Budgeting (`--max-pixels 2580480` matched to Gemma 4's 1,120 soft tokens).
  4. Multi-Page Stitched Extraction (`--extra-pages page2.png page3.png`).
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
    build_custom_schema_prompt,
    parse_json_output,
    prepare_image_v5,
    select_best_of_n_consensus,
)


def _stitch_pages(images: list, max_pixels: int):
    from PIL import Image, ImageDraw

    if len(images) == 1:
        return prepare_image_v5(images[0], max_pixels=max_pixels)
    rgbs = [im.convert("RGB") for im in images]
    tw = min(max(im.size[0] for im in rgbs), 1280)
    resized = [
        im.resize((tw, max(1, int(round(im.size[1] * tw / max(1, im.size[0]))))), resample=getattr(Image, "LANCZOS", Image.BICUBIC))
        for im in rgbs
    ]
    gap = 20
    tot_h = sum(im.size[1] for im in resized) + gap * (len(resized) - 1)
    canvas = Image.new("RGB", (tw, tot_h), (225, 228, 232))
    draw = ImageDraw.Draw(canvas)
    y = 0
    for idx, im in enumerate(resized):
        canvas.paste(im, (0, y))
        y += im.size[1]
        if idx + 1 < len(resized):
            draw.line([(0, y + gap // 2), (tw, y + gap // 2)], fill=(180, 184, 190), width=2)
            y += gap
    return prepare_image_v5(canvas, max_pixels=max_pixels)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract strict JSON from printed, handwritten, or multilingual documents.")
    parser.add_argument("--adapter", required=True, help="Path or HF repo ID of the fine-tuned LoRA adapter")
    parser.add_argument("--image", required=True, help="Path to primary document image (.jpg, .png, .webp)")
    parser.add_argument("--extra-pages", nargs="*", default=[], help="Optional continuation page images to stitch")
    parser.add_argument("--schema-template", type=str, default="", help="Optional custom JSON template string or file path")
    parser.add_argument("--max-soft-tokens", type=int, default=1120, choices=[70, 140, 280, 560, 1120])
    parser.add_argument("--max-pixels", type=int, default=2_580_480, help="Pixel-area budget matched to 1,120 Gemma 4 soft tokens")
    parser.add_argument("--max-new-tokens", type=int, default=2560)
    parser.add_argument("--bf16", action="store_true", help="Load full BF16 weights instead of 4-bit")
    parser.add_argument("--best-of-n", type=int, default=1, help="Run N candidates with arithmetic-verified consensus voting")
    parser.add_argument("--temperature", type=float, default=0.25)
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

    raw_imgs = [Image.open(args.image)] + [Image.open(p) for p in args.extra_pages]
    img = _stitch_pages(raw_imgs, max_pixels=args.max_pixels)

    custom_template = None
    if args.schema_template:
        p_tmpl = Path(args.schema_template)
        raw_t = p_tmpl.read_text(encoding="utf-8") if p_tmpl.exists() else args.schema_template
        custom_template = json.loads(raw_t)
        instruction = build_custom_schema_prompt(custom_template)
    else:
        instruction = EXTRACTION_INSTRUCTION

    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": instruction}]}]
    input_text = processor.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False)
    inputs = processor(img, input_text, add_special_tokens=False, return_tensors="pt").to(model.device)
    prompt_len = inputs["input_ids"].shape[1]

    def _is_valid(raw_text: str) -> bool:
        ok, parsed = parse_json_output(raw_text)
        if not ok or parsed is None:
            return False
        if custom_template is not None:
            return set(parsed.keys()) == set(custom_template.keys())
        return (
            set(parsed.keys()) == set(REQUIRED_TOP_LEVEL_KEYS)
            and parsed.get("writing_style") in ("printed", "handwritten", "mixed")
        )

    candidates: list[str] = []
    with torch.inference_mode():
        outputs = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False, use_cache=True)
    candidates.append(processor.decode(outputs[0][prompt_len:], skip_special_tokens=True).strip())

    n_extra = max(0, args.best_of_n - 1)
    if n_extra > 0 and custom_template is None:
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

    if not any(_is_valid(c) for c in candidates) and not args.no_xgrammar and custom_template is None:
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
        candidates = [processor.decode(outputs[0][prompt_len:], skip_special_tokens=True).strip()]

    if len(candidates) > 1 and custom_template is None:
        parsed, _, _ = select_best_of_n_consensus(candidates)
        raw = candidates[0]
    else:
        raw = candidates[0]
        _, parsed = parse_json_output(raw)

    print(json.dumps(parsed if parsed is not None else {"raw": raw}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
