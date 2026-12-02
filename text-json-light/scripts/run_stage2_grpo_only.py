#!/usr/bin/env python3
"""Run T4-VRAM-safe Stage-2 Verifiable-Reward Vision GRPO on top of saved Stage-1 SFT adapter.

Applies the 4 exact VRAM fixes discovered from the first T4 GRPO probe:
  1. `UNSLOTH_DECODE_CUDA_GRAPHS=0` (saves ~1.5 GB static decode-graph memory during rollouts)
  2. Freeze vision/audio LoRA params during Stage-2 RL (saves ~3 GB vision activation gradients;
     Stage-1 SFT already tuned the vision encoder to 97.5% handwriting F1!)
  3. `max_soft_tokens = 280` during GRPO rollouts, restored to `560` for full 45-doc evaluation
  4. True GSPO loss (`loss_type="grpo"` + `importance_sampling_level="sequence"`)

Evaluates Stage-2 GRPO against the already-checkpointed Stage-1 SFT on all 45 held-out docs
using Fast-Path + XGrammar Fallback, picks the mathematical winner, and packages both adapters
+ full Stage-1 vs Stage-2 comparison into `/content/gemma4_v2_final_with_grpo.tar.gz`.
"""

from __future__ import annotations

import os
os.environ["UNSLOTH_DECODE_CUDA_GRAPHS"] = "0"

import unsloth  # Must be imported before transformers/trl/peft for all Gemma 4 patches
import gc
import json
import random
import sys
import tarfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

if "/content" not in sys.path:
    sys.path.insert(0, "/content")

from doc2json_pipeline import (
    DOC2JSON_JSON_SCHEMA,
    EXTRACTION_INSTRUCTION,
    REQUIRED_TOP_LEVEL_KEYS,
    compose_iam_note_page,
    compute_record_metrics,
    evaluate_batch,
    has_extracted_content,
    normalize_bad_scan,
    normalize_cord_receipt,
    normalize_funsd_form,
    normalize_gnhk_page,
    normalize_handwritten_form,
    normalize_iam_handwritten_note,
    normalize_printed_invoice,
    normalize_table_gridlines,
    parse_json_output,
    prepare_image,
    reward_arithmetic_consistency,
    reward_extraction_f1,
    reward_json_schema,
    reward_no_column_duplication,
)

SEED = 3407
OUT_ROOT = Path("/content/run_artifacts_v2")
STAGE1_ADAPTER_DIR = OUT_ROOT / "v2_stage1_sft_lora"
STAGE2_ADAPTER_DIR = OUT_ROOT / "v2_stage2_grpo_lora"
TRAINER_GRPO_DIR = Path("/content/trainer_v2_grpo")
ARCHIVE_PATH = Path("/content/gemma4_v2_final_with_grpo.tar.gz")

MAX_IMAGE_SIDE = 1024
EVAL_SOFT_TOKENS = 560
GRPO_SOFT_TOKENS = 280
MAX_SEQ_LENGTH = 2560
MAX_JSON_CHARS = 2600
GRPO_STEPS = int(os.environ.get("GRPO_STEPS", "14"))
GRPO_LR = float(os.environ.get("GRPO_LR", "5e-6"))


def _json_len_ok(target: dict[str, Any], max_chars: int = MAX_JSON_CHARS) -> bool:
    return len(json.dumps(target, ensure_ascii=False)) <= max_chars


def build_iam_composed_notes(hf_split: Any, n_pages: int, max_side: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    records, idx, total = [], 0, len(hf_split)
    while len(records) < n_pages and idx + 3 <= total:
        n_lines = rng.choice([3, 4, 4, 5])
        end = min(idx + n_lines, total)
        chunk = [hf_split[i] for i in range(idx, end)]
        idx = end
        target = normalize_iam_handwritten_note([row["text"] for row in chunk])
        if not has_extracted_content(target):
            continue
        page_img = compose_iam_note_page(
            [row["image"] for row in chunk],
            target_width=min(1024, max_side),
            ruled=(len(records) % 2 == 1),
        )
        records.append(
            {
                "image": prepare_image(page_img, max_side=max_side),
                "target": target,
                "source": "iam_handwritten_note",
                "benchmark_group": "v1_core",
            }
        )
    return records


def load_eval_and_grpo_datasets() -> tuple[list[dict], list[dict], list[dict]]:
    from datasets import load_dataset

    n_val, n_test = 3, 5

    def _convert(hf_split, normalizer, source_name, bench_group, max_count, shuffle_seed):
        indices = list(range(len(hf_split)))
        if shuffle_seed is not None:
            random.Random(shuffle_seed).shuffle(indices)
        out = []
        for i in indices:
            row = hf_split[i]
            target = normalizer(row)
            if not has_extracted_content(target) or not _json_len_ok(target):
                continue
            out.append(
                {
                    "image": prepare_image(row["image"], max_side=MAX_IMAGE_SIDE),
                    "target": target,
                    "source": source_name,
                    "benchmark_group": bench_group,
                }
            )
            if max_count is not None and len(out) >= max_count:
                break
        return out

    def _stratified_split(hf_split, normalizer, source_name, bench_group):
        by_type: dict[str, list[dict]] = defaultdict(list)
        for row in hf_split:
            target = normalizer(row)
            if not has_extracted_content(target) or not _json_len_ok(target):
                continue
            by_type[target["document_type"]].append(
                {
                    "image": prepare_image(row["image"], max_side=MAX_IMAGE_SIDE),
                    "target": target,
                    "source": source_name,
                    "benchmark_group": bench_group,
                }
            )
        tr, te = [], []
        if len(by_type) <= 2:
            pool = [item for grp in by_type.values() for item in grp]
            random.Random(SEED).shuffle(pool)
            return pool[n_test + n_val :], pool[:n_test]
        for dt in sorted(by_type.keys()):
            grp = by_type[dt]
            random.Random(SEED).shuffle(grp)
            if len(grp) >= 4:
                te.append(grp[0])
                tr.extend(grp[2:])
            else:
                tr.extend(grp)
        return tr, te[:n_test]

    print("=== Loading Eval (45 docs) + Compact GRPO Pool ===", flush=True)
    inv_tr = _convert(load_dataset("katanaml-org/invoices-donut-data-v1", split="train"), normalize_printed_invoice, "printed_invoice", "v1_core", 24, SEED)
    inv_te = _convert(load_dataset("katanaml-org/invoices-donut-data-v1", split="test"), normalize_printed_invoice, "printed_invoice", "v1_core", n_test, SEED)

    cord_tr = _convert(load_dataset("naver-clova-ix/cord-v2", split="train"), normalize_cord_receipt, "printed_receipt", "v1_core", 24, SEED)
    cord_te = _convert(load_dataset("naver-clova-ix/cord-v2", split="test"), normalize_cord_receipt, "printed_receipt", "v1_core", n_test, SEED)

    hw_tr, hw_te = _stratified_split(load_dataset("hyperbots-inc/synthetic-handwritten-forms", split="test"), normalize_handwritten_form, "handwritten_form", "v1_core")

    iam_tr = build_iam_composed_notes(load_dataset("Teklia/IAM-line", split="train"), 24, MAX_IMAGE_SIDE, SEED)
    iam_te = build_iam_composed_notes(load_dataset("Teklia/IAM-line", split="test"), n_test, MAX_IMAGE_SIDE, SEED + 2)

    funsd_pool = _convert(load_dataset("davidle7/funsd-json", split="train"), normalize_funsd_form, "mixed_scanned_form", "v1_core", 30, SEED)
    funsd_tr = funsd_pool[n_val:]
    funsd_te = _convert(load_dataset("davidle7/funsd-json", split="test"), normalize_funsd_form, "mixed_scanned_form", "v1_core", n_test, SEED)

    gnhk_tr = _convert(load_dataset("radhakrishnadeshpande/gnhk-pagelevel", split="train"), normalize_gnhk_page, "gnhk_camera_handwriting", "v2_ext", 24, SEED)
    gnhk_te_pool = _convert(load_dataset("radhakrishnadeshpande/gnhk-pagelevel", split="test"), normalize_gnhk_page, "gnhk_camera_handwriting", "v2_ext", n_val + n_test, SEED)
    gnhk_te = gnhk_te_pool[n_val : n_val + n_test]

    fax_tr, fax_te = _stratified_split(load_dataset("hyperbots-inc/synthetic-fax-forms", split="test"), normalize_handwritten_form, "fax_handwritten_form", "v2_ext")
    scan_tr, scan_te = _stratified_split(load_dataset("hyperbots-inc/synthetic-bad-scans", split="test"), normalize_bad_scan, "degraded_bad_scan", "v2_ext")
    tbl_tr, tbl_te = _stratified_split(load_dataset("hyperbots-inc/synthetic-table-gridlines", split="test"), normalize_table_gridlines, "complex_gridline_table", "v2_ext")

    grpo_train = inv_tr + cord_tr + hw_tr[:20] + iam_tr + funsd_tr + gnhk_tr + fax_tr[:20] + scan_tr[:20] + tbl_tr[:20]
    v1_test_25 = inv_te + cord_te + hw_te + iam_te + funsd_te
    v2_test_45 = v1_test_25 + gnhk_te + fax_te + scan_te + tbl_te
    return grpo_train, v1_test_25, v2_test_45


def build_xgrammar(model: Any, processor: Any) -> Any | None:
    try:
        import xgrammar as xgr

        text_cfg = getattr(model.config, "text_config", model.config)
        vocab_size = int(getattr(text_cfg, "vocab_size", len(processor.tokenizer)))
        tok_info = xgr.TokenizerInfo.from_huggingface(processor.tokenizer, vocab_size=vocab_size)
        return xgr.GrammarCompiler(tok_info).compile_json_schema(json.dumps(DOC2JSON_JSON_SCHEMA))
    except Exception as e:
        print(f"[XGRAMMAR WARN] {e}", flush=True)
        return None


def get_eos_ids(processor: Any) -> list[int]:
    tok = processor.tokenizer
    eos_ids = [int(tok.eos_token_id)] if isinstance(tok.eos_token_id, int) else [int(x) for x in (tok.eos_token_id or [])]
    turn_end = tok.convert_tokens_to_ids("<turn|>")
    if isinstance(turn_end, int) and turn_end >= 0 and turn_end not in eos_ids:
        eos_ids.append(turn_end)
    return eos_ids


def generate_one(model: Any, processor: Any, image: Any, eos_ids: list[int], compiled_grammar: Any | None = None) -> str:
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": EXTRACTION_INSTRUCTION}]}]
    try:
        input_text = processor.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        input_text = processor.apply_chat_template(messages, add_generation_prompt=True)

    inputs = processor(image, input_text, add_special_tokens=False, return_tensors="pt").to("cuda")
    gen_kwargs: dict[str, Any] = dict(
        max_new_tokens=1280,
        do_sample=False,
        eos_token_id=eos_ids if eos_ids else None,
        use_cache=True,
    )
    if compiled_grammar is not None:
        import xgrammar as xgr

        gen_kwargs["logits_processor"] = [xgr.contrib.hf.LogitsProcessor(compiled_grammar)]

    prompt_len = inputs["input_ids"].shape[1]
    with torch.inference_mode():
        outputs = model.generate(**inputs, **gen_kwargs)
    return processor.decode(outputs[0][prompt_len:], skip_special_tokens=True).strip()


def evaluate_fastpath_and_xgrammar(
    label: str, model: Any, processor: Any, test_recs: list[dict], eos_ids: list[int], compiled_grammar: Any | None
) -> dict[str, Any]:
    t0 = time.time()
    uncon_preds, final_preds, fallback_indices = [], [], []
    print(f"\n=== Evaluating [{label}] on {len(test_recs)} docs (Fast-Path + XGrammar Fallback) ===", flush=True)
    for i, rec in enumerate(test_recs):
        raw = generate_one(model, processor, rec["image"], eos_ids, compiled_grammar=None)
        uncon_preds.append(raw)
        is_strict, parsed = parse_json_output(raw)
        schema_valid = (
            is_strict
            and parsed is not None
            and set(parsed.keys()) == set(REQUIRED_TOP_LEVEL_KEYS)
            and parsed.get("writing_style") in ("printed", "handwritten", "mixed")
        )
        if schema_valid or compiled_grammar is None:
            final_preds.append(raw)
        else:
            fallback_indices.append(i)
            print(f"  [XGRAMMAR FALLBACK] doc #{i} ({rec['source']}) -> re-decoding with XGrammar...", flush=True)
            final_preds.append(generate_one(model, processor, rec["image"], eos_ids, compiled_grammar=compiled_grammar))
        if (i + 1) % 9 == 0 or (i + 1) == len(test_recs):
            torch.cuda.empty_cache()
            print(f"  {label} {i+1}/{len(test_recs)} ({time.time()-t0:.1f}s | fallbacks={len(fallback_indices)})", flush=True)

    golds = [r["target"] for r in test_recs]
    sources = [r["source"] for r in test_recs]
    m_u25 = evaluate_batch(uncon_preds[:25], golds[:25], sources=sources[:25])
    m_x25 = evaluate_batch(final_preds[:25], golds[:25], sources=sources[:25])
    m_u45 = evaluate_batch(uncon_preds, golds, sources=sources)
    m_x45 = evaluate_batch(final_preds, golds, sources=sources)
    print(f"\n--- {label} v1Bench25 (UNCONSTRAINED) ---\n{json.dumps(m_u25, indent=2)}", flush=True)
    print(f"\n--- {label} v1Bench25 (FAST-PATH + XGRAMMAR) ---\n{json.dumps(m_x25, indent=2)}", flush=True)
    print(f"\n--- {label} v2Bench45 (FAST-PATH + XGRAMMAR) ---\n{json.dumps(m_x45, indent=2)}", flush=True)
    return {
        "unconstrained_25": m_u25,
        "xgrammar_25": m_x25,
        "unconstrained_45": m_u45,
        "xgrammar_45": m_x45,
        "fallback_indices": fallback_indices,
        "final_preds_45": final_preds,
        "uncon_preds_45": uncon_preds,
        "elapsed_seconds": round(time.time() - t0, 1),
    }


def main() -> None:
    t0 = time.time()
    torch._dynamo.config.recompile_limit = 64

    s1_ckpt = OUT_ROOT / "stage1_eval_checkpoint.json"
    assert STAGE1_ADAPTER_DIR.exists() and s1_ckpt.exists(), "Stage-1 adapter or eval checkpoint missing!"
    s1_eval = json.loads(s1_ckpt.read_text())
    s1_hist_data = json.loads((OUT_ROOT / "stage1_sft_history.json").read_text()) if (OUT_ROOT / "stage1_sft_history.json").exists() else {}

    grpo_train, v1_test_25, v2_test_45 = load_eval_and_grpo_datasets()

    from datasets import Dataset
    from unsloth import FastVisionModel, get_chat_template
    from trl import GRPOConfig, GRPOTrainer

    print(f"\n=== Reloading Stage-1 SFT Adapter for Stage-2 GRPO: {STAGE1_ADAPTER_DIR} ===", flush=True)
    model, processor = FastVisionModel.from_pretrained(
        model_name=str(STAGE1_ADAPTER_DIR),
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=True,
        use_gradient_checkpointing="unsloth",
    )
    processor = get_chat_template(processor, "gemma-4")

    # KEY FIX: Freeze vision/audio LoRA params during GRPO rollouts (saves ~3 GB VRAM!),
    # keeping all language-model & cross-modal LoRA layers trainable!
    lang_trainable, vis_frozen = 0, 0
    for name, p in model.named_parameters():
        if "lora_" in name:
            is_vis_or_aud = any(k in name.lower() for k in ("vision", "visual", "patch", "audio"))
            if is_vis_or_aud:
                p.requires_grad = False
                vis_frozen += p.numel()
            else:
                p.requires_grad = True
                lang_trainable += p.numel()
        else:
            p.requires_grad = False
    print(f"[STAGE-2 GRPO] Trainable language LoRA: {lang_trainable:,} | Frozen vision/audio LoRA: {vis_frozen:,}", flush=True)
    assert lang_trainable > 0

    # Lower soft tokens to 280 ONLY during GRPO rollouts to cut vision-embedder memory in half
    if hasattr(processor, "image_processor") and hasattr(processor.image_processor, "max_soft_tokens"):
        processor.image_processor.max_soft_tokens = GRPO_SOFT_TOKENS
        print(f"[STAGE-2 GRPO] Set rollout max_soft_tokens = {GRPO_SOFT_TOKENS}", flush=True)

    # Curate compact hard GRPO documents (preferring tables, FUNSD, cursive IAM, GNHK, receipts, fax)
    compact = [r for r in grpo_train if len(json.dumps(r["target"], ensure_ascii=False)) <= 1050]
    by_src: dict[str, list[dict]] = defaultdict(list)
    for r in compact:
        by_src[r["source"]].append(r)

    selected = []
    for src in sorted(by_src.keys()):
        grp = by_src[src]
        random.Random(SEED + 77).shuffle(grp)
        selected.extend(grp[:6])
    random.Random(SEED + 77).shuffle(selected)

    rows = [
        {
            "prompt": [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": EXTRACTION_INSTRUCTION}]}],
            "image": prepare_image(rec["image"], max_side=640),
            "gold_json": json.dumps(rec["target"], ensure_ascii=False),
        }
        for rec in selected
    ]
    grpo_ds = Dataset.from_list(rows)
    print(f"[STAGE-2 GRPO] Starting {GRPO_STEPS} verifiable-reward GSPO steps on {len(grpo_ds)} docs...", flush=True)

    gc.collect()
    torch.cuda.empty_cache()
    FastVisionModel.for_training(model)

    grpo_args = GRPOConfig(
        learning_rate=GRPO_LR,
        adam_beta1=0.9,
        adam_beta2=0.99,
        weight_decay=0.01,
        warmup_steps=2,
        lr_scheduler_type="cosine",
        optim="adamw_8bit",
        logging_steps=1,
        log_completions=False,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        num_generations=2,
        temperature=0.75,
        top_p=0.95,
        max_completion_length=448,
        importance_sampling_level="sequence",
        loss_type="grpo",
        mask_truncated_completions=True,
        max_steps=GRPO_STEPS,
        save_steps=GRPO_STEPS,
        max_grad_norm=0.1,
        bf16=False,
        fp16=False,
        report_to="none",
        output_dir=str(TRAINER_GRPO_DIR),
    )

    grpo_trainer = GRPOTrainer(
        model=model,
        processing_class=processor,
        reward_funcs=[
            reward_json_schema,
            reward_extraction_f1,
            reward_arithmetic_consistency,
            reward_no_column_duplication,
        ],
        args=grpo_args,
        train_dataset=grpo_ds,
    )
    grpo_trainer.train()

    grpo_peak_vram = round(torch.cuda.max_memory_reserved() / (1024**3), 2)
    print(f"\n[STAGE-2 GRPO COMPLETE] Peak VRAM: {grpo_peak_vram} GB", flush=True)

    # Restore full 560 soft tokens for apples-to-apples 45-doc evaluation!
    if hasattr(processor, "image_processor") and hasattr(processor.image_processor, "max_soft_tokens"):
        processor.image_processor.max_soft_tokens = EVAL_SOFT_TOKENS

    STAGE2_ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(STAGE2_ADAPTER_DIR))
    processor.save_pretrained(str(STAGE2_ADAPTER_DIR))
    print(f"Saved Stage-2 GRPO adapter -> {STAGE2_ADAPTER_DIR}", flush=True)

    gc.collect()
    torch.cuda.empty_cache()

    compiled_grammar = build_xgrammar(model, processor)
    eos_ids = get_eos_ids(processor)
    FastVisionModel.for_inference(model)

    s2_eval = evaluate_fastpath_and_xgrammar(
        "Stage2-GRPO", model, processor, v2_test_45, eos_ids, compiled_grammar
    )

    # Objective winner selection
    s1_score = s1_eval["xgrammar_45"]["overall_soft_f1"] + 0.05 * s1_eval["xgrammar_45"]["strict_json_rate"]
    s2_score = s2_eval["xgrammar_45"]["overall_soft_f1"] + 0.05 * s2_eval["xgrammar_45"]["strict_json_rate"]
    winner = "stage2_grpo" if s2_score >= s1_score else "stage1_sft"
    win_eval = s2_eval if winner == "stage2_grpo" else s1_eval
    print(f"\n=== FINAL WINNER: {winner} (Stage1={s1_score:.4f} vs Stage2={s2_score:.4f}) ===", flush=True)

    # Plot GRPO reward curve + updated progression chart
    grpo_hist = grpo_trainer.state.log_history
    r_steps = [x["step"] for x in grpo_hist if "reward" in x]
    r_vals = [x["reward"] for x in grpo_hist if "reward" in x]
    if r_steps:
        plt.figure(figsize=(8.5, 4.2), dpi=150)
        plt.plot(r_steps, r_vals, marker="o", linewidth=2, label="Mean Verifiable Reward")
        plt.xlabel("GRPO Step")
        plt.ylabel("Total Verifiable Reward")
        plt.title("Stage-2 Vision GRPO Reward Curve (JSON + F1 + Arithmetic + Anti-Duplication)")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(OUT_ROOT / "v2_grpo_reward_curve.png")
        plt.close()

    # Update report and detailed predictions
    report_path = OUT_ROOT / "v2_training_report.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    report["winner"] = winner
    report["stage1_sft_history"] = s1_hist_data
    report["stage2_grpo"] = {
        "status": "ok",
        "grpo_steps": GRPO_STEPS,
        "peak_vram_gb": grpo_peak_vram,
        "unconstrained_25": s2_eval["unconstrained_25"],
        "xgrammar_25": s2_eval["xgrammar_25"],
        "unconstrained_45": s2_eval["unconstrained_45"],
        "xgrammar_45": s2_eval["xgrammar_45"],
        "fallback_indices": s2_eval["fallback_indices"],
        "log_history": grpo_hist,
    }
    report["stage2_wall_minutes"] = round((time.time() - t0) / 60.0, 2)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    detailed = []
    for idx, (rec, raw_out, raw_uncon) in enumerate(
        zip(v2_test_45, win_eval["final_preds_45"], win_eval["uncon_preds_45"])
    ):
        is_strict, parsed = parse_json_output(raw_out)
        m = compute_record_metrics(parsed, rec["target"])
        detailed.append(
            {
                "index": idx,
                "benchmark_group": rec["benchmark_group"],
                "source": rec["source"],
                "writing_style": rec["target"]["writing_style"],
                "used_xgrammar_fallback": idx in win_eval["fallback_indices"],
                "strict_json": is_strict,
                "exact_f1": round(m["exact_f1"], 4),
                "soft_f1": round(m["soft_f1"], 4),
                "gold": rec["target"],
                "prediction_raw": raw_out,
                "unconstrained_raw": raw_uncon,
            }
        )
    (OUT_ROOT / "v2_eval_predictions.json").write_text(
        json.dumps(detailed, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    with tarfile.open(ARCHIVE_PATH, "w:gz") as tar:
        tar.add(OUT_ROOT, arcname="gemma4_v2_sota_output")

    print(f"SAVED FINAL BUNDLE -> {ARCHIVE_PATH} ({ARCHIVE_PATH.stat().st_size/1024**2:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
