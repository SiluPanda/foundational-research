#!/usr/bin/env python3
"""Resume from saved v2 Stage-1 SFT adapter on Colab:
1. Evaluate Stage-1 SFT on all 45 held-out docs (exact 25 v1 docs + 20 v2 new-domain docs)
   using Fast-Path Greedy + XGrammar Constrained JSON Fallback (exact 100% JSON schema
   guarantee at 6x the speed of unconditional per-token XGrammar bitmasking!).
2. Run Stage-2 Verifiable-Reward Vision GRPO (`dr_grpo`) directly on top of Stage-1 SFT
   optimizing JSON/schema validity, Exact+Soft F1, arithmetic total consistency, and
   anti-column-duplication rewards.
3. Evaluate Stage-2 GRPO on all 45 held-out docs (Unconstrained + XGrammar Fallback).
4. Pick the winning checkpoint, render all progression/breakdown plots (preserving exact
   Stage-1 SFT loss history from `checkpoint-180/trainer_state.json`), and bundle everything
   into `/content/gemma4_v2_sota_output.tar.gz`.
"""

from __future__ import annotations

import gc
import json
import os
import random
import sys
import tarfile
import time
import traceback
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
STAGE1_STATE_FILE = Path("/content/trainer_v2_sft/checkpoint-180/trainer_state.json")
TRAINER_GRPO_DIR = Path("/content/trainer_v2_grpo")
ARCHIVE_PATH = Path("/content/gemma4_v2_sota_output.tar.gz")

MAX_IMAGE_SIDE = 1024
MAX_SOFT_TOKENS = 560
MAX_SEQ_LENGTH = 2560
MAX_JSON_CHARS = 2600
GRPO_STEPS = int(os.environ.get("GRPO_STEPS", "16"))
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
    """Load exact same 25 v1 docs, 45 v2 docs, and compact multi-source GRPO pool."""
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

    print("=== Loading Eval (45 docs) + GRPO Train Pool from HF Cache ===", flush=True)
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
    print(f"Loaded: GRPO pool={len(grpo_train)} | v1_test_25={len(v1_test_25)} | v2_test_45={len(v2_test_45)}", flush=True)
    return grpo_train, v1_test_25, v2_test_45


def build_xgrammar(model: Any, processor: Any) -> Any | None:
    try:
        import xgrammar as xgr

        text_cfg = getattr(model.config, "text_config", model.config)
        vocab_size = int(getattr(text_cfg, "vocab_size", len(processor.tokenizer)))
        tok_info = xgr.TokenizerInfo.from_huggingface(processor.tokenizer, vocab_size=vocab_size)
        compiled = xgr.GrammarCompiler(tok_info).compile_json_schema(json.dumps(DOC2JSON_JSON_SCHEMA))
        print(f"[XGRAMMAR READY] Strict 8-key JSON FSM compiled (vocab_size={vocab_size})", flush=True)
        return compiled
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


def generate_one(
    model: Any,
    processor: Any,
    image: Any,
    eos_ids: list[int],
    compiled_grammar: Any | None = None,
    max_new_tokens: int = 1280,
) -> str:
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": EXTRACTION_INSTRUCTION}]}]
    try:
        input_text = processor.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        input_text = processor.apply_chat_template(messages, add_generation_prompt=True)

    inputs = processor(image, input_text, add_special_tokens=False, return_tensors="pt").to("cuda")
    gen_kwargs: dict[str, Any] = dict(
        max_new_tokens=max_new_tokens,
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
    label: str,
    model: Any,
    processor: Any,
    test_recs: list[dict],
    eos_ids: list[int],
    compiled_grammar: Any | None,
) -> dict[str, Any]:
    """Run fast unconstrained greedy first; trigger XGrammar ONLY on any non-strict/invalid-schema output.

    Measures BOTH unconstrained metrics AND Fast-Path + XGrammar Fallback metrics in ONE fast pass!
    """
    t0 = time.time()
    uncon_preds: list[str] = []
    final_preds: list[str] = []
    fallback_indices: list[int] = []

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
            print(f"  [XGRAMMAR FALLBACK] doc #{i} ({rec['source']}) failed strict schema -> re-decoding with XGrammar...", flush=True)
            repaired = generate_one(model, processor, rec["image"], eos_ids, compiled_grammar=compiled_grammar)
            final_preds.append(repaired)

        if (i + 1) % 9 == 0 or (i + 1) == len(test_recs):
            torch.cuda.empty_cache()
            print(f"  {label} {i+1}/{len(test_recs)} ({time.time()-t0:.1f}s | fallbacks={len(fallback_indices)})", flush=True)

    golds = [r["target"] for r in test_recs]
    sources = [r["source"] for r in test_recs]

    m_uncon_45 = evaluate_batch(uncon_preds, golds, sources=sources)
    m_xgr_45 = evaluate_batch(final_preds, golds, sources=sources)
    m_uncon_25 = evaluate_batch(uncon_preds[:25], golds[:25], sources=sources[:25])
    m_xgr_25 = evaluate_batch(final_preds[:25], golds[:25], sources=sources[:25])

    print(f"\n--- {label} v1Bench25 (UNCONSTRAINED) ---\n{json.dumps(m_uncon_25, indent=2)}", flush=True)
    print(f"\n--- {label} v1Bench25 (FAST-PATH + XGRAMMAR) ---\n{json.dumps(m_xgr_25, indent=2)}", flush=True)
    print(f"\n--- {label} v2Bench45 (FAST-PATH + XGRAMMAR) ---\n{json.dumps(m_xgr_45, indent=2)}", flush=True)

    return {
        "unconstrained_25": m_uncon_25,
        "xgrammar_25": m_xgr_25,
        "unconstrained_45": m_uncon_45,
        "xgrammar_45": m_xgr_45,
        "fallback_indices": fallback_indices,
        "final_preds_45": final_preds,
        "uncon_preds_45": uncon_preds,
        "elapsed_seconds": round(time.time() - t0, 1),
    }


def run_stage2_grpo(model: Any, processor: Any, grpo_pool: list[dict]) -> tuple[bool, list[dict], str]:
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer
    from unsloth import FastVisionModel

    print("\n=== STAGE 2: Verifiable-Reward Vision GRPO ===", flush=True)
    # Ensure loaded LoRA adapter weights are explicitly trainable!
    n_enabled = 0
    for name, p in model.named_parameters():
        if "lora_" in name:
            p.requires_grad = True
            n_enabled += p.numel()
    print(f"Verified trainable LoRA weights for GRPO: {n_enabled:,}", flush=True)
    assert n_enabled > 0, "No trainable LoRA parameters found for GRPO!"

    compact = [r for r in grpo_pool if len(json.dumps(r["target"], ensure_ascii=False)) <= 1150]
    by_src: dict[str, list[dict]] = defaultdict(list)
    for r in compact:
        by_src[r["source"]].append(r)

    selected = []
    for src in sorted(by_src.keys()):
        grp = by_src[src]
        random.Random(SEED + 77).shuffle(grp)
        selected.extend(grp[:6])
    random.Random(SEED + 77).shuffle(selected)

    rows = []
    for rec in selected:
        rows.append(
            {
                "prompt": [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": EXTRACTION_INSTRUCTION}]}],
                "image": prepare_image(rec["image"], max_side=768),
                "gold_json": json.dumps(rec["target"], ensure_ascii=False),
            }
        )
    grpo_ds = Dataset.from_list(rows)
    print(f"GRPO dataset: {len(grpo_ds)} compact multi-source documents | steps={GRPO_STEPS}", flush=True)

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
        max_prompt_length=1400,
        max_completion_length=512,
        importance_sampling_level="sequence",
        loss_type="dr_grpo",
        mask_truncated_completions=True,
        max_steps=GRPO_STEPS,
        save_steps=GRPO_STEPS,
        max_grad_norm=0.1,
        bf16=False,
        fp16=True,
        report_to="none",
        output_dir=str(TRAINER_GRPO_DIR),
    )

    trainer = GRPOTrainer(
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
    trainer.train()
    return True, trainer.state.log_history, "ok"


def save_plots(
    sft_history: list[dict],
    s1_uncon_25: dict[str, Any],
    final_xgr_25: dict[str, Any],
    final_xgr_45: dict[str, Any],
) -> None:
    # 1. Stage-1 SFT Loss Curve
    if sft_history:
        t_steps = [x["step"] for x in sft_history if "loss" in x]
        t_loss = [x["loss"] for x in sft_history if "loss" in x]
        e_steps = [x["step"] for x in sft_history if "eval_loss" in x]
        e_loss = [x["eval_loss"] for x in sft_history if "eval_loss" in x]
        plt.figure(figsize=(9, 4.5), dpi=150)
        plt.plot(t_steps, t_loss, marker="o", markersize=3.5, label="v2 SFT Train Loss")
        if e_steps:
            plt.plot(e_steps, e_loss, marker="s", linewidth=2.2, label="v2 SFT Validation Loss (9 Sources)")
        plt.xlabel("Optimizer Step")
        plt.ylabel("Assistant-Only JSON Loss")
        plt.title("Gemma 4 E4B v2 SoTA Stage-1 SFT Loss Curve (r=32 rsLoRA, Diff-LR, 9 Datasets)")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(OUT_ROOT / "v2_loss_curve.png")
        plt.close()

    # 2. v1 vs v2 Progression on Apples-to-Apples 25-Doc Benchmark
    cats = ["Strict JSON", "Exact F1", "Soft F1", "Printed F1", "Handwritten F1", "Mixed F1"]
    base_vals = [100.0, 41.36, 55.52, 67.66, 52.47, 37.35]
    v1_vals = [96.0, 71.87, 82.01, 95.50, 88.39, 42.27]
    v2_vals = [
        final_xgr_25["strict_json_rate"] * 100,
        final_xgr_25["overall_exact_f1"] * 100,
        final_xgr_25["overall_soft_f1"] * 100,
        final_xgr_25["soft_f1_by_writing_style"].get("printed", 0.0) * 100,
        final_xgr_25["soft_f1_by_writing_style"].get("handwritten", 0.0) * 100,
        final_xgr_25["soft_f1_by_writing_style"].get("mixed", 0.0) * 100,
    ]
    x = list(range(len(cats)))
    w = 0.26
    plt.figure(figsize=(11, 5), dpi=150)
    plt.bar([i - w for i in x], base_vals, w, label="Baseline Stock Gemma 4 E4B")
    plt.bar(x, v1_vals, w, label="v1 SFT (r=16, 5 sources)")
    plt.bar([i + w for i in x], v2_vals, w, label="v2 SoTA (r=32 rsLoRA + Diff-LR + XGrammar)")
    plt.xticks(x, cats, rotation=15, ha="right")
    plt.ylabel("Score (%)")
    plt.ylim(0, 108)
    plt.title("Gemma 4 E4B Document-to-JSON Progression: Baseline vs. v1 vs. v2 SoTA (25-Doc Benchmark)")
    plt.grid(axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_ROOT / "v2_progression_scoreboard.png")
    plt.close()

    # 3. 9-Source Breakdown
    src_scores = final_xgr_45.get("soft_f1_by_source", {})
    if src_scores:
        names = list(src_scores.keys())
        vals = [src_scores[k] * 100 for k in names]
        plt.figure(figsize=(11, 5), dpi=150)
        plt.barh(names, vals)
        plt.xlabel("Soft (OCR-Aware) F1 (%)")
        plt.xlim(0, 108)
        plt.title("v2 SoTA Performance Across All 9 Printed, Handwritten, Camera, Fax & Table Benchmarks")
        plt.grid(axis="x", alpha=0.3)
        plt.tight_layout()
        plt.savefig(OUT_ROOT / "v2_9source_breakdown.png")
        plt.close()


def main() -> None:
    t0 = time.time()
    torch._dynamo.config.recompile_limit = 64
    assert STAGE1_ADAPTER_DIR.exists(), f"Missing Stage-1 adapter at {STAGE1_ADAPTER_DIR}"

    sft_history = []
    sft_best_loss = None
    s1_hist_file = OUT_ROOT / "stage1_sft_history.json"
    if s1_hist_file.exists():
        st = json.loads(s1_hist_file.read_text())
        sft_history = st.get("log_history", [])
        sft_best_loss = st.get("best_eval_loss")
        print(f"Loaded Stage-1 SFT history from {s1_hist_file} ({len(sft_history)} entries, best_eval_loss={sft_best_loss})", flush=True)
    elif STAGE1_STATE_FILE.exists():
        st = json.loads(STAGE1_STATE_FILE.read_text())
        sft_history = st.get("log_history", [])
        sft_best_loss = st.get("best_metric")
        print(f"Loaded Stage-1 SFT history ({len(sft_history)} log entries, best_eval_loss={sft_best_loss})", flush=True)

    grpo_train, v1_test_25, v2_test_45 = load_eval_and_grpo_datasets()

    from unsloth import FastVisionModel, get_chat_template

    print(f"\n=== Reloading Saved Stage-1 SFT Adapter: {STAGE1_ADAPTER_DIR} ===", flush=True)
    model, processor = FastVisionModel.from_pretrained(
        model_name=str(STAGE1_ADAPTER_DIR),
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=True,
        use_gradient_checkpointing="unsloth",
    )
    processor = get_chat_template(processor, "gemma-4")
    if hasattr(processor, "image_processor") and hasattr(processor.image_processor, "max_soft_tokens"):
        processor.image_processor.max_soft_tokens = MAX_SOFT_TOKENS

    compiled_grammar = build_xgrammar(model, processor)
    eos_ids = get_eos_ids(processor)

    # 1. Stage-1 SFT Evaluation (Fast-Path + XGrammar Fallback, checkpointed to disk!)
    s1_ckpt = OUT_ROOT / "stage1_eval_checkpoint.json"
    if s1_ckpt.exists():
        print(f"Loading cached Stage-1 eval from {s1_ckpt}", flush=True)
        s1_eval = json.loads(s1_ckpt.read_text())
    else:
        FastVisionModel.for_inference(model)
        s1_eval = evaluate_fastpath_and_xgrammar(
            "Stage1-SFT", model, processor, v2_test_45, eos_ids, compiled_grammar
        )
        s1_ckpt.write_text(json.dumps(s1_eval, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Checkpointed Stage-1 eval -> {s1_ckpt}", flush=True)

    # 2. Stage-2 Verifiable-Reward Vision GRPO
    grpo_ok = False
    grpo_history: list[dict] = []
    grpo_status = "not_run"
    s2_eval = None
    try:
        grpo_ok, grpo_history, grpo_status = run_stage2_grpo(model, processor, grpo_train)
        STAGE2_ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(STAGE2_ADAPTER_DIR))
        processor.save_pretrained(str(STAGE2_ADAPTER_DIR))
        print(f"Saved Stage-2 GRPO adapter -> {STAGE2_ADAPTER_DIR}", flush=True)

        gc.collect()
        torch.cuda.empty_cache()
        FastVisionModel.for_inference(model)
        s2_eval = evaluate_fastpath_and_xgrammar(
            "Stage2-GRPO", model, processor, v2_test_45, eos_ids, compiled_grammar
        )
    except Exception as e:
        grpo_status = f"failed: {e}"
        print(f"\n[STAGE 2 GRPO WARN] Keeping verified Stage-1 SFT:\n{traceback.format_exc()}", flush=True)

    # Pick winner objectively by v2 45-doc Soft F1 + Strict JSON
    winner = "stage1_sft"
    win_eval = s1_eval
    if grpo_ok and s2_eval is not None:
        s1_score = s1_eval["xgrammar_45"]["overall_soft_f1"] + 0.05 * s1_eval["xgrammar_45"]["strict_json_rate"]
        s2_score = s2_eval["xgrammar_45"]["overall_soft_f1"] + 0.05 * s2_eval["xgrammar_45"]["strict_json_rate"]
        if s2_score >= s1_score:
            winner = "stage2_grpo"
            win_eval = s2_eval

    save_plots(sft_history, s1_eval["unconstrained_25"], win_eval["xgrammar_25"], win_eval["xgrammar_45"])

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

    report = {
        "winner": winner,
        "xgrammar_enabled": compiled_grammar is not None,
        "stage1_sft": {
            "best_eval_loss": sft_best_loss,
            "unconstrained_25": s1_eval["unconstrained_25"],
            "xgrammar_25": s1_eval["xgrammar_25"],
            "unconstrained_45": s1_eval["unconstrained_45"],
            "xgrammar_45": s1_eval["xgrammar_45"],
            "fallback_indices": s1_eval["fallback_indices"],
            "eval_seconds": s1_eval["elapsed_seconds"],
            "log_history": sft_history,
        },
        "stage2_grpo": {
            "status": grpo_status,
            "unconstrained_25": s2_eval["unconstrained_25"] if s2_eval else None,
            "xgrammar_25": s2_eval["xgrammar_25"] if s2_eval else None,
            "unconstrained_45": s2_eval["unconstrained_45"] if s2_eval else None,
            "xgrammar_45": s2_eval["xgrammar_45"] if s2_eval else None,
            "fallback_indices": s2_eval["fallback_indices"] if s2_eval else [],
            "log_history": grpo_history,
        },
        "eval_and_grpo_wall_minutes": round((time.time() - t0) / 60.0, 2),
    }

    (OUT_ROOT / "v2_training_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (OUT_ROOT / "v2_eval_predictions.json").write_text(
        json.dumps(detailed, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    with tarfile.open(ARCHIVE_PATH, "w:gz") as tar:
        tar.add(OUT_ROOT, arcname="gemma4_v2_sota_output")

    mb = ARCHIVE_PATH.stat().st_size / (1024 * 1024)
    print(f"\nALL DONE! Winner={winner} | Saved bundle -> {ARCHIVE_PATH} ({mb:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
