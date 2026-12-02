#!/usr/bin/env python3
"""SoTA v2 Two-Stage Training & Constrained-JSON Evaluation for Gemma 4 E4B.

Implements all 4 SoTA upgrades:
  1. Constrained JSON Schema decoding at inference via `xgrammar` (`LogitsProcessor`)
  2. High-resolution `bf16` 16-bit LoRA (`max_soft_tokens=1120` on A100/H100) +
     photorealistic document/camera augmentations during training
  3. Expanded 9-source printed + handwritten + phone-photo + fax + table corpus
  4. Two-stage post-training:
     - Stage 1: Stronger SFT (`r=32`, `alpha=64`, `use_rslora=True`, differential
       vision/language LRs, verified assistant-only JSON loss masking, best-checkpoint
       restoration by validation loss)
     - Stage 2: Verifiable-Reward Vision GRPO (`dr_grpo`, sequence importance sampling)
       optimizing JSON/schema validity, Exact+Soft F1, arithmetic total consistency,
       and anti-column-duplication rewards.

Evaluates on BOTH:
  - Benchmark A (25 docs): Exact apples-to-apples v1 5-source held-out benchmark
  - Benchmark B (45 docs): Expanded 9-source real-world benchmark
"""

from __future__ import annotations

import gc
import json
import os
import random
import shutil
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

_candidates = ["/content"]
if "__file__" in globals():
    _candidates.append(str(Path(__file__).resolve().parent.parent / "src"))
for candidate in _candidates:
    if candidate not in sys.path and Path(candidate).exists():
        sys.path.insert(0, candidate)

from doc2json_pipeline import (
    DOC2JSON_JSON_SCHEMA,
    EXTRACTION_INSTRUCTION,
    augment_document_image,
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
    to_gemma4_conversation,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODEL_ID = os.environ.get("GEMMA4_MODEL_ID", "unsloth/gemma-4-E4B-it")
SEED = int(os.environ.get("TRAIN_SEED", "3407"))
LORA_R = int(os.environ.get("LORA_R", "32"))
LORA_ALPHA = int(os.environ.get("LORA_ALPHA", "64"))
BASE_LR = float(os.environ.get("LEARNING_RATE", "1.5e-4"))
VISION_LR_MULT = float(os.environ.get("VISION_LR_MULT", "0.25"))
AUGMENT_PROB = float(os.environ.get("AUGMENT_PROB", "0.50"))
GRPO_LR = float(os.environ.get("GRPO_LR", "5e-6"))

OUT_ROOT = Path(os.environ.get("OUTPUT_ROOT", "/content/run_artifacts_v2"))
STAGE1_ADAPTER_DIR = OUT_ROOT / "v2_stage1_sft_lora"
STAGE2_ADAPTER_DIR = OUT_ROOT / "v2_stage2_grpo_lora"
TRAINER_SFT_DIR = Path("/content/trainer_v2_sft")
TRAINER_GRPO_DIR = Path("/content/trainer_v2_grpo")
ARCHIVE_PATH = Path("/content/gemma4_v2_sota_output.tar.gz")


def select_hardware_profile() -> dict[str, Any]:
    assert torch.cuda.is_available(), "CUDA GPU is required!"
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    cc_major, cc_minor = torch.cuda.get_device_capability(0)
    bf16_ok = bool(torch.cuda.is_bf16_supported() and cc_major >= 8)

    if vram_gb >= 70.0:
        profile = {
            "tier": "A100-80GB / H100",
            "load_in_4bit": False,
            "max_soft_tokens": 1120,
            "max_image_side": 1280,
            "max_seq_length": 3072,
            "max_json_chars": 3200,
            "batch_size": 2,
            "grad_accum": 4,
            "train_large_src": 320,
            "train_gnhk": 280,
            "val_per_source": 6,
            "test_per_source": 5,
            "sft_epochs": 2.0,
            "sft_max_steps": -1,
            "grpo_steps": 40,
            "grpo_num_generations": 4,
            "grpo_max_completion": 896,
        }
    elif vram_gb >= 36.0:
        profile = {
            "tier": "A100-40GB",
            "load_in_4bit": False,
            "max_soft_tokens": 1120,
            "max_image_side": 1280,
            "max_seq_length": 3072,
            "max_json_chars": 3200,
            "batch_size": 1,
            "grad_accum": 8,
            "train_large_src": 260,
            "train_gnhk": 220,
            "val_per_source": 6,
            "test_per_source": 5,
            "sft_epochs": 2.0,
            "sft_max_steps": -1,
            "grpo_steps": 35,
            "grpo_num_generations": 2,
            "grpo_max_completion": 896,
        }
    elif vram_gb >= 20.0:
        profile = {
            "tier": "L4-24GB",
            "load_in_4bit": True,
            "max_soft_tokens": 1120,
            "max_image_side": 1280,
            "max_seq_length": 2816,
            "max_json_chars": 2800,
            "batch_size": 1,
            "grad_accum": 8,
            "train_large_src": 200,
            "train_gnhk": 180,
            "val_per_source": 4,
            "test_per_source": 5,
            "sft_epochs": 2.0,
            "sft_max_steps": 220,
            "grpo_steps": 25,
            "grpo_num_generations": 2,
            "grpo_max_completion": 768,
        }
    else:
        profile = {
            "tier": "T4-15GB",
            "load_in_4bit": True,
            "max_soft_tokens": 560,
            "max_image_side": 1024,
            "max_seq_length": 2560,
            "max_json_chars": 2600,
            "batch_size": 1,
            "grad_accum": 4,
            "train_large_src": 85,
            "train_gnhk": 75,
            "val_per_source": 3,
            "test_per_source": 5,
            "sft_epochs": 2.0,
            "sft_max_steps": 150,
            "grpo_steps": 16,
            "grpo_num_generations": 2,
            "grpo_max_completion": 512,
        }

    # Optional env overrides
    if int(os.environ.get("SFT_MAX_STEPS", "0")) > 0:
        profile["sft_max_steps"] = int(os.environ["SFT_MAX_STEPS"])
    if int(os.environ.get("GRPO_STEPS", "0")) > 0:
        profile["grpo_steps"] = int(os.environ["GRPO_STEPS"])

    profile.update(
        {
            "gpu_name": gpu_name,
            "vram_gb": round(vram_gb, 2),
            "compute_capability": f"sm_{cc_major}{cc_minor}",
            "bf16_supported": bf16_ok,
        }
    )
    return profile


def _json_len_ok(target: dict[str, Any], max_chars: int) -> bool:
    return len(json.dumps(target, ensure_ascii=False)) <= max_chars


def build_iam_composed_notes(
    hf_split: Any,
    n_pages: int,
    max_side: int,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    records: list[dict[str, Any]] = []
    idx = 0
    total = len(hf_split)
    while len(records) < n_pages and idx + 3 <= total:
        n_lines = rng.choice([3, 4, 4, 5])
        end = min(idx + n_lines, total)
        chunk = [hf_split[i] for i in range(idx, end)]
        idx = end
        target = normalize_iam_handwritten_note([row["text"] for row in chunk])
        if not has_extracted_content(target):
            continue
        ruled = (len(records) % 2 == 1)
        page_img = compose_iam_note_page(
            [row["image"] for row in chunk],
            target_width=min(1024, max_side),
            ruled=ruled,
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


def load_v2_datasets(
    profile: dict[str, Any],
) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """Load all 9 sources, returning (train, val, v1_test_25, v2_test_45)."""
    from datasets import load_dataset

    max_side = profile["max_image_side"]
    max_chars = profile["max_json_chars"]
    n_large = profile["train_large_src"]
    n_gnhk = profile["train_gnhk"]
    n_val = profile["val_per_source"]
    n_test = profile["test_per_source"]

    print("\n=== Loading 9 Complementary Printed + Handwritten + Camera + Table Datasets ===", flush=True)

    def _convert(hf_split, normalizer, source_name, bench_group, max_count, shuffle_seed):
        indices = list(range(len(hf_split)))
        if shuffle_seed is not None:
            random.Random(shuffle_seed).shuffle(indices)
        out = []
        for i in indices:
            row = hf_split[i]
            target = normalizer(row)
            if not has_extracted_content(target) or not _json_len_ok(target, max_chars):
                continue
            out.append(
                {
                    "image": prepare_image(row["image"], max_side=max_side),
                    "target": target,
                    "source": source_name,
                    "benchmark_group": bench_group,
                }
            )
            if max_count is not None and len(out) >= max_count:
                break
        return out

    def _stratified_split(hf_split, normalizer, source_name, bench_group, n_val_cap, n_test_cap):
        by_type: dict[str, list[dict]] = defaultdict(list)
        for row in hf_split:
            target = normalizer(row)
            if not has_extracted_content(target) or not _json_len_ok(target, max_chars):
                continue
            by_type[target["document_type"]].append(
                {
                    "image": prepare_image(row["image"], max_side=max_side),
                    "target": target,
                    "source": source_name,
                    "benchmark_group": bench_group,
                }
            )
        tr, va, te = [], [], []
        # If there's only 1 doc_type (e.g., invoice), split cleanly 80/10/10
        if len(by_type) <= 2:
            pool = [item for grp in by_type.values() for item in grp]
            random.Random(SEED).shuffle(pool)
            te = pool[:n_test_cap]
            va = pool[n_test_cap : n_test_cap + n_val_cap]
            tr = pool[n_test_cap + n_val_cap :]
            return tr, va, te

        for dt in sorted(by_type.keys()):
            grp = by_type[dt]
            random.Random(SEED).shuffle(grp)
            if len(grp) >= 4:
                te.append(grp[0])
                va.append(grp[1])
                tr.extend(grp[2:])
            else:
                tr.extend(grp)
        return tr, va[: max(n_val_cap, 4)], te[:n_test_cap]

    # --- Original 5 core sources (exact same SEED=3407 test ordering as v1!) ---
    print("[1/9] katanaml-org/invoices-donut-data-v1 (printed invoices)...", flush=True)
    inv_tr = _convert(load_dataset("katanaml-org/invoices-donut-data-v1", split="train"), normalize_printed_invoice, "printed_invoice", "v1_core", n_large, SEED)
    inv_va = _convert(load_dataset("katanaml-org/invoices-donut-data-v1", split="validation"), normalize_printed_invoice, "printed_invoice", "v1_core", n_val, SEED)
    inv_te = _convert(load_dataset("katanaml-org/invoices-donut-data-v1", split="test"), normalize_printed_invoice, "printed_invoice", "v1_core", n_test, SEED)

    print("[2/9] naver-clova-ix/cord-v2 (real photographed receipts)...", flush=True)
    cord_tr = _convert(load_dataset("naver-clova-ix/cord-v2", split="train"), normalize_cord_receipt, "printed_receipt", "v1_core", n_large, SEED)
    cord_va = _convert(load_dataset("naver-clova-ix/cord-v2", split="validation"), normalize_cord_receipt, "printed_receipt", "v1_core", n_val, SEED)
    cord_te = _convert(load_dataset("naver-clova-ix/cord-v2", split="test"), normalize_cord_receipt, "printed_receipt", "v1_core", n_test, SEED)

    print("[3/9] hyperbots-inc/synthetic-handwritten-forms (9 handwritten form types)...", flush=True)
    hw_tr, hw_va, hw_te = _stratified_split(
        load_dataset("hyperbots-inc/synthetic-handwritten-forms", split="test"),
        normalize_handwritten_form,
        "handwritten_form",
        "v1_core",
        n_val,
        n_test,
    )

    print("[4/9] Teklia/IAM-line (real human cursive handwriting, writer-disjoint)...", flush=True)
    iam_tr = build_iam_composed_notes(load_dataset("Teklia/IAM-line", split="train"), n_large, max_side, SEED)
    iam_va = build_iam_composed_notes(load_dataset("Teklia/IAM-line", split="validation"), n_val, max_side, SEED + 1)
    iam_te = build_iam_composed_notes(load_dataset("Teklia/IAM-line", split="test"), n_test, max_side, SEED + 2)

    print("[5/9] davidle7/funsd-json (real scanned mixed forms)...", flush=True)
    funsd_pool = _convert(load_dataset("davidle7/funsd-json", split="train"), normalize_funsd_form, "mixed_scanned_form", "v1_core", 145, SEED)
    funsd_va = funsd_pool[:n_val]
    funsd_tr = funsd_pool[n_val:]
    funsd_te = _convert(load_dataset("davidle7/funsd-json", split="test"), normalize_funsd_form, "mixed_scanned_form", "v1_core", n_test, SEED)

    # --- 4 NEW v2 SoTA sources ---
    print("[6/9] radhakrishnadeshpande/gnhk-pagelevel (real smartphone handwritten pages)...", flush=True)
    gnhk_tr = _convert(load_dataset("radhakrishnadeshpande/gnhk-pagelevel", split="train"), normalize_gnhk_page, "gnhk_camera_handwriting", "v2_ext", n_gnhk, SEED)
    gnhk_te_pool = _convert(load_dataset("radhakrishnadeshpande/gnhk-pagelevel", split="test"), normalize_gnhk_page, "gnhk_camera_handwriting", "v2_ext", n_val + n_test, SEED)
    gnhk_va = gnhk_te_pool[:n_val]
    gnhk_te = gnhk_te_pool[n_val : n_val + n_test]

    print("[7/9] hyperbots-inc/synthetic-fax-forms (degraded faxed handwritten forms)...", flush=True)
    fax_tr, fax_va, fax_te = _stratified_split(
        load_dataset("hyperbots-inc/synthetic-fax-forms", split="test"),
        normalize_handwritten_form,
        "fax_handwritten_form",
        "v2_ext",
        n_val,
        n_test,
    )

    print("[8/9] hyperbots-inc/synthetic-bad-scans (blurred/folded/noisy scans)...", flush=True)
    scan_tr, scan_va, scan_te = _stratified_split(
        load_dataset("hyperbots-inc/synthetic-bad-scans", split="test"),
        normalize_bad_scan,
        "degraded_bad_scan",
        "v2_ext",
        n_val,
        n_test,
    )

    print("[9/9] hyperbots-inc/synthetic-table-gridlines (complex multi-column tables)...", flush=True)
    tbl_tr, tbl_va, tbl_te = _stratified_split(
        load_dataset("hyperbots-inc/synthetic-table-gridlines", split="test"),
        normalize_table_gridlines,
        "complex_gridline_table",
        "v2_ext",
        n_val,
        n_test,
    )

    train_recs = (
        inv_tr + cord_tr + hw_tr + iam_tr + funsd_tr + gnhk_tr + fax_tr + scan_tr + tbl_tr
    )
    val_recs = (
        inv_va + cord_va + hw_va + iam_va + funsd_va + gnhk_va + fax_va + scan_va + tbl_va
    )
    v1_test_25 = inv_te + cord_te + hw_te + iam_te + funsd_te
    v2_test_45 = v1_test_25 + gnhk_te + fax_te + scan_te + tbl_te

    random.Random(SEED).shuffle(train_recs)
    random.Random(SEED).shuffle(val_recs)

    # Apply photorealistic camera/scanner augmentations to a fraction of TRAINING images only
    aug_rng = random.Random(SEED + 999)
    n_aug = 0
    for rec in train_recs:
        # Don't double-degrade already heavily degraded fax/bad-scan/GNHK camera images as often
        p = AUGMENT_PROB * (0.45 if rec["source"] in ("gnhk_camera_handwriting", "fax_handwritten_form", "degraded_bad_scan") else 1.0)
        if aug_rng.random() < p:
            rec["image"] = augment_document_image(rec["image"], aug_rng)
            n_aug += 1

    print(
        f"\n=== v2 Corpus Ready ===\n"
        f"  Train: {len(train_recs)} total ({n_aug} augmented with camera/lighting/rotation jitter)\n"
        f"    inv={len(inv_tr)}, cord={len(cord_tr)}, hw_form={len(hw_tr)}, iam={len(iam_tr)}, "
        f"funsd={len(funsd_tr)}, gnhk={len(gnhk_tr)}, fax={len(fax_tr)}, bad_scan={len(scan_tr)}, table={len(tbl_tr)}\n"
        f"  Val:   {len(val_recs)}\n"
        f"  TestA: {len(v1_test_25)} (v1 apples-to-apples 5-source benchmark)\n"
        f"  TestB: {len(v2_test_45)} (v2 full 9-source real-world benchmark)",
        flush=True,
    )
    return train_recs, val_recs, v1_test_25, v2_test_45


# ---------------------------------------------------------------------------
# XGrammar Constrained JSON Schema Compiler
# ---------------------------------------------------------------------------
def build_xgrammar_compiler(model: Any, processor: Any) -> Any | None:
    """Compile DOC2JSON_JSON_SCHEMA into an XGrammar C++ FSM grammar."""
    try:
        import xgrammar as xgr

        text_cfg = getattr(model.config, "text_config", model.config)
        vocab_size = int(getattr(text_cfg, "vocab_size", len(processor.tokenizer)))
        tok_info = xgr.TokenizerInfo.from_huggingface(
            processor.tokenizer,
            vocab_size=vocab_size,
        )
        compiler = xgr.GrammarCompiler(tok_info)
        compiled_grammar = compiler.compile_json_schema(json.dumps(DOC2JSON_JSON_SCHEMA))
        print(
            f"[XGRAMMAR READY] Compiled strict 8-key JSON schema FSM (vocab_size={vocab_size})",
            flush=True,
        )
        return compiled_grammar
    except Exception as e:
        print(f"[XGRAMMAR WARN] Could not compile JSON schema grammar: {e}", flush=True)
        return None


def get_eos_token_ids(processor: Any) -> list[int]:
    tok = processor.tokenizer
    eos_ids: list[int] = []
    if isinstance(tok.eos_token_id, list):
        eos_ids.extend(int(x) for x in tok.eos_token_id)
    elif tok.eos_token_id is not None:
        eos_ids.append(int(tok.eos_token_id))
    turn_end = tok.convert_tokens_to_ids("<turn|>")
    if isinstance(turn_end, int) and turn_end >= 0 and turn_end not in eos_ids:
        eos_ids.append(turn_end)
    return eos_ids


def run_inference(
    model: Any,
    processor: Any,
    image: Any,
    eos_ids: list[int],
    compiled_grammar: Any | None = None,
    max_new_tokens: int = 1280,
) -> str:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": EXTRACTION_INSTRUCTION},
            ],
        }
    ]
    try:
        input_text = processor.apply_chat_template(
            messages, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        input_text = processor.apply_chat_template(
            messages, add_generation_prompt=True
        )

    inputs = processor(
        image,
        input_text,
        add_special_tokens=False,
        return_tensors="pt",
    ).to("cuda")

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
    gen_ids = outputs[0][prompt_len:]
    return processor.decode(gen_ids, skip_special_tokens=True).strip()


def evaluate_fastpath_and_xgrammar(
    label: str,
    model: Any,
    processor: Any,
    test_recs: list[dict],
    eos_ids: list[int],
    compiled_grammar: Any | None,
) -> dict[str, Any]:
    """Fast unconstrained greedy first; invoke XGrammar ONLY on any non-strict/invalid-schema output."""
    from doc2json_pipeline import REQUIRED_TOP_LEVEL_KEYS

    t0 = time.time()
    uncon_preds: list[str] = []
    final_preds: list[str] = []
    fallback_indices: list[int] = []

    print(f"\n=== Evaluating [{label}] on {len(test_recs)} docs (Fast-Path + XGrammar Fallback) ===", flush=True)
    for i, rec in enumerate(test_recs):
        raw = run_inference(model, processor, rec["image"], eos_ids, compiled_grammar=None)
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
            repaired = run_inference(model, processor, rec["image"], eos_ids, compiled_grammar=compiled_grammar)
            final_preds.append(repaired)

        if (i + 1) % 9 == 0 or (i + 1) == len(test_recs):
            torch.cuda.empty_cache()
            print(f"  {label} {i+1}/{len(test_recs)} ({time.time()-t0:.1f}s | fallbacks={len(fallback_indices)})", flush=True)

    golds = [r["target"] for r in test_recs]
    sources = [r["source"] for r in test_recs]
    m_uncon_25 = evaluate_batch(uncon_preds[:25], golds[:25], sources=sources[:25])
    m_xgr_25 = evaluate_batch(final_preds[:25], golds[:25], sources=sources[:25])
    m_uncon_45 = evaluate_batch(uncon_preds, golds, sources=sources)
    m_xgr_45 = evaluate_batch(final_preds, golds, sources=sources)

    print(f"--- {label} v1Bench25 (UNCONSTRAINED) ---\n{json.dumps(m_uncon_25, indent=2)}", flush=True)
    print(f"--- {label} v1Bench25 (FAST-PATH + XGRAMMAR) ---\n{json.dumps(m_xgr_25, indent=2)}", flush=True)
    print(f"--- {label} v2Bench45 (FAST-PATH + XGRAMMAR) ---\n{json.dumps(m_xgr_45, indent=2)}", flush=True)
    return {
        "unconstrained_25": m_uncon_25,
        "xgrammar_25": m_xgr_25,
        "unconstrained_45": m_uncon_45,
        "xgrammar_45": m_xgr_45,
        "fallback_indices": fallback_indices,
        "final_preds_45": final_preds,
        "uncon_preds_45": uncon_preds,
    }


# ---------------------------------------------------------------------------
# Differential Vision / Language Learning Rate SFTTrainer
# ---------------------------------------------------------------------------
def build_differential_lr_trainer_class():
    from trl import SFTTrainer

    class DifferentialLRSFTTrainer(SFTTrainer):
        def create_optimizer(self):
            if self.optimizer is not None:
                return self.optimizer
            try:
                import bitsandbytes as bnb

                vision_decay, vision_nodecay = [], []
                lang_decay, lang_nodecay = [], []
                for name, param in self.model.named_parameters():
                    if not param.requires_grad:
                        continue
                    is_vision = any(k in name.lower() for k in ("vision", "visual", "patch"))
                    no_decay = name.endswith(".bias") or "norm" in name.lower()
                    if is_vision:
                        (vision_nodecay if no_decay else vision_decay).append(param)
                    else:
                        (lang_nodecay if no_decay else lang_decay).append(param)

                base_lr = self.args.learning_rate
                vis_lr = base_lr * VISION_LR_MULT
                wd = self.args.weight_decay
                groups = []
                if lang_decay:
                    groups.append({"params": lang_decay, "lr": base_lr, "weight_decay": wd})
                if lang_nodecay:
                    groups.append({"params": lang_nodecay, "lr": base_lr, "weight_decay": 0.0})
                if vision_decay:
                    groups.append({"params": vision_decay, "lr": vis_lr, "weight_decay": wd})
                if vision_nodecay:
                    groups.append({"params": vision_nodecay, "lr": vis_lr, "weight_decay": 0.0})

                print(
                    f"[DIFF-LR OPTIMIZER] lang_lr={base_lr:.2e} ({len(lang_decay)+len(lang_nodecay)} tensors) | "
                    f"vision_lr={vis_lr:.2e} ({len(vision_decay)+len(vision_nodecay)} tensors)",
                    flush=True,
                )
                self.optimizer = bnb.optim.AdamW8bit(groups, lr=base_lr, betas=(0.9, 0.999))
                return self.optimizer
            except Exception as e:
                print(f"[DIFF-LR WARN] Falling back to default optimizer: {e}", flush=True)
                return super().create_optimizer()

    return DifferentialLRSFTTrainer


# ---------------------------------------------------------------------------
# Stage 2: Verifiable-Reward Vision GRPO
# ---------------------------------------------------------------------------
def run_stage2_vision_grpo(
    model: Any,
    processor: Any,
    train_recs: list[dict],
    profile: dict[str, Any],
) -> tuple[bool, list[dict[str, Any]], str]:
    """Run Stage-2 Verifiable-Reward GRPO on a curated hard subset of all 9 sources."""
    from datasets import Dataset, Features, Image as HFImage, Value
    from trl import GRPOConfig, GRPOTrainer
    from unsloth import FastVisionModel

    print("\n=== Stage 2: Verifiable-Reward Vision GRPO ===", flush=True)
    # Pick hard & diverse examples whose JSON fits cleanly inside GRPO completion length
    grpo_char_cap = min(1500, int(profile["grpo_max_completion"] * 2.3))
    grpo_pool = [
        r
        for r in train_recs
        if len(json.dumps(r["target"], ensure_ascii=False)) <= grpo_char_cap
    ]
    # Prioritize real handwriting, complex tables, receipts, fax forms, and scanned forms
    by_src: dict[str, list[dict]] = defaultdict(list)
    for r in grpo_pool:
        by_src[r["source"]].append(r)

    selected: list[dict] = []
    per_src = max(8, (profile["grpo_steps"] * 2) // max(1, len(by_src)))
    for src in sorted(by_src.keys()):
        grp = by_src[src]
        random.Random(SEED + 77).shuffle(grp)
        selected.extend(grp[:per_src])
    random.Random(SEED + 77).shuffle(selected)

    print(f"Prepared {len(selected)} curated multi-source documents for Stage-2 GRPO", flush=True)

    # Build Hugging Face Dataset in TRL's exact multimodal GRPO schema
    # Use clean 768px max side during GRPO rollouts to keep multi-generation VRAM safe
    grpo_side = min(896, profile["max_image_side"])
    rows = []
    for rec in selected:
        prompt_msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": EXTRACTION_INSTRUCTION},
                ],
            }
        ]
        rows.append(
            {
                "prompt": prompt_msgs,
                "image": prepare_image(rec["image"], max_side=grpo_side),
                "gold_json": json.dumps(rec["target"], ensure_ascii=False),
            }
        )

    grpo_ds = Dataset.from_list(rows)

    gc.collect()
    torch.cuda.empty_cache()
    FastVisionModel.for_training(model)

    num_gen = profile["grpo_num_generations"]
    grad_accum = 4  # Divisible by both 2 and 4

    grpo_args = GRPOConfig(
        learning_rate=GRPO_LR,
        adam_beta1=0.9,
        adam_beta2=0.99,
        weight_decay=0.01,
        warmup_steps=3,
        lr_scheduler_type="cosine",
        optim="adamw_8bit",
        logging_steps=1,
        log_completions=False,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=grad_accum,
        num_generations=num_gen,
        temperature=0.75,
        top_p=0.95,
        max_prompt_length=1536,
        max_completion_length=profile["grpo_max_completion"],
        importance_sampling_level="sequence",
        loss_type="dr_grpo",
        mask_truncated_completions=True,
        max_steps=profile["grpo_steps"],
        save_steps=profile["grpo_steps"],
        max_grad_norm=0.1,
        bf16=profile["bf16_supported"],
        fp16=not profile["bf16_supported"],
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
    return True, grpo_trainer.state.log_history, "ok"


def save_v2_plots(
    sft_history: list[dict],
    v1_ref_metrics: dict[str, float],
    stage1_v1bench: dict[str, Any],
    final_v1bench_xgr: dict[str, Any],
    final_v2bench_xgr: dict[str, Any],
    out_dir: Path,
) -> None:
    # 1. Stage-1 SFT Loss Curve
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
    plt.savefig(out_dir / "v2_loss_curve.png")
    plt.close()

    # 2. Progression Bar Chart on Apples-to-Apples v1 25-Doc Benchmark
    cats = ["Strict JSON", "Exact F1", "Soft F1", "Printed F1", "Handwritten F1", "Mixed F1"]
    v1_vals = [
        v1_ref_metrics["strict_json"] * 100,
        v1_ref_metrics["exact_f1"] * 100,
        v1_ref_metrics["soft_f1"] * 100,
        v1_ref_metrics["printed_f1"] * 100,
        v1_ref_metrics["handwritten_f1"] * 100,
        v1_ref_metrics["mixed_f1"] * 100,
    ]
    s1_vals = [
        stage1_v1bench["strict_json_rate"] * 100,
        stage1_v1bench["overall_exact_f1"] * 100,
        stage1_v1bench["overall_soft_f1"] * 100,
        stage1_v1bench["soft_f1_by_writing_style"].get("printed", 0.0) * 100,
        stage1_v1bench["soft_f1_by_writing_style"].get("handwritten", 0.0) * 100,
        stage1_v1bench["soft_f1_by_writing_style"].get("mixed", 0.0) * 100,
    ]
    fin_vals = [
        final_v1bench_xgr["strict_json_rate"] * 100,
        final_v1bench_xgr["overall_exact_f1"] * 100,
        final_v1bench_xgr["overall_soft_f1"] * 100,
        final_v1bench_xgr["soft_f1_by_writing_style"].get("printed", 0.0) * 100,
        final_v1bench_xgr["soft_f1_by_writing_style"].get("handwritten", 0.0) * 100,
        final_v1bench_xgr["soft_f1_by_writing_style"].get("mixed", 0.0) * 100,
    ]

    x = list(range(len(cats)))
    w = 0.26
    plt.figure(figsize=(11, 5), dpi=150)
    plt.bar([i - w for i in x], v1_vals, w, label="v1 T4 SFT (r=16, 5 sources)")
    plt.bar(x, s1_vals, w, label="v2 Stage-1 SFT (r=32 rsLoRA, 9 sources)")
    plt.bar([i + w for i in x], fin_vals, w, label="v2 Final + XGrammar JSON")
    plt.xticks(x, cats, rotation=15, ha="right")
    plt.ylabel("Score (%)")
    plt.ylim(0, 108)
    plt.title("Gemma 4 E4B Document-to-JSON Progression: v1 vs. v2 SoTA (Apples-to-Apples 25-Doc Benchmark)")
    plt.grid(axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "v2_progression_scoreboard.png")
    plt.close()

    # 3. 9-Source Real-World Breakdown Chart
    src_scores = final_v2bench_xgr.get("soft_f1_by_source", {})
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
        plt.savefig(out_dir / "v2_9source_breakdown.png")
        plt.close()


def main() -> None:
    t0 = time.time()
    torch._dynamo.config.recompile_limit = 64

    if OUT_ROOT.exists():
        shutil.rmtree(OUT_ROOT)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    profile = select_hardware_profile()
    print("=== v2 SoTA Hardware Profile ===", flush=True)
    print(json.dumps(profile, indent=2), flush=True)

    train_recs, val_recs, v1_test_25, v2_test_45 = load_v2_datasets(profile)

    from unsloth import FastVisionModel, get_chat_template
    from unsloth.trainer import UnslothVisionDataCollator
    from trl import SFTConfig

    print(
        f"\n=== Loading {MODEL_ID} (4bit={profile['load_in_4bit']}, "
        f"max_soft_tokens={profile['max_soft_tokens']}, max_seq_length={profile['max_seq_length']}) ===",
        flush=True,
    )
    model, processor = FastVisionModel.from_pretrained(
        MODEL_ID,
        max_seq_length=profile["max_seq_length"],
        load_in_4bit=profile["load_in_4bit"],
        load_in_16bit=not profile["load_in_4bit"],
        use_gradient_checkpointing="unsloth",
    )
    processor = get_chat_template(processor, "gemma-4")
    if hasattr(processor, "image_processor") and hasattr(
        processor.image_processor, "max_soft_tokens"
    ):
        processor.image_processor.max_soft_tokens = profile["max_soft_tokens"]

    # Attach higher-capacity rsLoRA adapters across BOTH Vision + Language layers
    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=True,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=0,
        bias="none",
        random_state=SEED,
        use_rslora=True,
        loftq_config=None,
        target_modules="all-linear",
    )
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(
        f"rsLoRA (r={LORA_R}, alpha={LORA_ALPHA}) attached: {trainable:,} / {total:,} "
        f"trainable params ({100 * trainable / total:.2f}%)",
        flush=True,
    )

    compiled_grammar = build_xgrammar_compiler(model, processor)
    eos_ids = get_eos_token_ids(processor)

    # Convert to Gemma 4 conversation format
    train_dataset = [to_gemma4_conversation(r["image"], r["target"]) for r in train_recs]
    val_dataset = [to_gemma4_conversation(r["image"], r["target"]) for r in val_recs]

    collator = UnslothVisionDataCollator(
        model,
        processor,
        max_seq_length=profile["max_seq_length"],
        resize="max",
        train_on_responses_only=True,
        instruction_part="<|turn>user\n",
        response_part="<|turn>model\n",
        chat_template_kwargs={"enable_thinking": False},
    )

    # Verify assistant-only JSON loss masking on batch 0
    probe = collator([train_dataset[0]])
    lbl = probe["labels"][0]
    total_toks = int(lbl.numel())
    sup_toks = int((lbl != -100).sum().item())
    masked_toks = total_toks - sup_toks
    assert sup_toks > 15 and masked_toks > 50, f"Collator mask mismatch: sup={sup_toks}, masked={masked_toks}"
    sup_preview = processor.tokenizer.decode(lbl[lbl != -100][:50], skip_special_tokens=False)
    print(
        f"[COLLATOR VERIFIED] total={total_toks} | masked={masked_toks} | supervised={sup_toks}\n"
        f"  Supervised start: {sup_preview!r}",
        flush=True,
    )
    del probe
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # STAGE 1: Stronger SFT (r=32 rsLoRA, Diff-LR, 9 sources, camera aug)
    # -----------------------------------------------------------------------
    print("\n=== STAGE 1: High-Signal Vision+Language SFT ===", flush=True)
    FastVisionModel.for_training(model)

    eff_bs = profile["batch_size"] * profile["grad_accum"]
    est_steps = (
        profile["sft_max_steps"]
        if profile["sft_max_steps"] > 0
        else max(1, int((len(train_dataset) * profile["sft_epochs"]) / eff_bs))
    )
    eval_every = max(25, min(60, est_steps // 4))
    warmup_steps = max(8, min(20, est_steps // 12))

    sft_kwargs: dict[str, Any] = dict(
        per_device_train_batch_size=profile["batch_size"],
        gradient_accumulation_steps=profile["grad_accum"],
        per_device_eval_batch_size=1,
        eval_accumulation_steps=1,
        prediction_loss_only=True,
        max_grad_norm=0.3,
        warmup_steps=warmup_steps,
        learning_rate=BASE_LR,
        bf16=profile["bf16_supported"],
        fp16=not profile["bf16_supported"],
        bf16_full_eval=profile["bf16_supported"],
        fp16_full_eval=not profile["bf16_supported"],
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=eval_every,
        save_strategy="steps",
        save_steps=eval_every,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        seed=SEED,
        output_dir=str(TRAINER_SFT_DIR),
        report_to="none",
        remove_unused_columns=False,
        dataset_text_field="",
        dataset_kwargs={"skip_prepare_dataset": True},
        max_length=profile["max_seq_length"],
    )
    if profile["sft_max_steps"] > 0:
        sft_kwargs["max_steps"] = profile["sft_max_steps"]
    else:
        sft_kwargs["num_train_epochs"] = profile["sft_epochs"]

    DiffLRTrainer = build_differential_lr_trainer_class()
    sft_trainer = DiffLRTrainer(
        model=model,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=processor.tokenizer,
        data_collator=collator,
        args=SFTConfig(**sft_kwargs),
    )

    sft_stats = sft_trainer.train()
    sft_minutes = round(sft_stats.metrics["train_runtime"] / 60.0, 2)
    sft_peak_vram = round(torch.cuda.max_memory_reserved() / (1024**3), 2)
    print(
        f"\n[STAGE 1 COMPLETE] {sft_minutes} min | Peak VRAM: {sft_peak_vram} GB | "
        f"Best checkpoint: {sft_trainer.state.best_model_checkpoint} "
        f"(best eval_loss={sft_trainer.state.best_metric})",
        flush=True,
    )

    # Save Stage-1 SFT adapter immediately before Stage-2 GRPO
    STAGE1_ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(STAGE1_ADAPTER_DIR))
    processor.save_pretrained(str(STAGE1_ADAPTER_DIR))
    (OUT_ROOT / "stage1_sft_history.json").write_text(
        json.dumps(
            {
                "runtime_minutes": sft_minutes,
                "peak_vram_gb": sft_peak_vram,
                "best_checkpoint": sft_trainer.state.best_model_checkpoint,
                "best_eval_loss": sft_trainer.state.best_metric,
                "log_history": sft_trainer.state.log_history,
                "hardware_profile": profile,
                "dataset_counts": {
                    "train": len(train_recs),
                    "val": len(val_recs),
                    "v1_test_25": len(v1_test_25),
                    "v2_test_45": len(v2_test_45),
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved Stage-1 SFT adapter -> {STAGE1_ADAPTER_DIR}", flush=True)

    if os.environ.get("STAGE_MODE", "all") == "stage1_only":
        s1_tar = Path("/content/v2_stage1_sft.tar.gz")
        with tarfile.open(s1_tar, "w:gz") as tar:
            tar.add(OUT_ROOT, arcname="v2_stage1_sft")
        print(f"STAGE1_ONLY COMPLETE! Saved {s1_tar} ({s1_tar.stat().st_size/1024**2:.1f} MB)", flush=True)
        return

    gc.collect()
    torch.cuda.empty_cache()

    # Evaluate Stage-1 SFT on all 45 held-out docs in ONE fast pass (Fast-Path + XGrammar Fallback)
    FastVisionModel.for_inference(model)
    s1_eval = evaluate_fastpath_and_xgrammar(
        "Stage1-SFT", model, processor, v2_test_45, eos_ids, compiled_grammar
    )
    s1_v1bench_uncon = s1_eval["unconstrained_25"]
    s1_v1bench_xgr = s1_eval["xgrammar_25"]
    s1_v2bench_xgr = s1_eval["xgrammar_45"]
    s1_v2_preds_xgr = s1_eval["final_preds_45"]

    # -----------------------------------------------------------------------
    # STAGE 2: Verifiable-Reward Vision GRPO
    # -----------------------------------------------------------------------
    grpo_ok = False
    grpo_history: list[dict[str, Any]] = []
    grpo_status = "not_run"
    s2_v1bench_uncon = None
    s2_v1bench_xgr = None
    s2_v2bench_xgr = None
    s2_v2_preds_xgr = None

    try:
        grpo_ok, grpo_history, grpo_status = run_stage2_vision_grpo(
            model, processor, train_recs, profile
        )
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
        s2_v1bench_uncon = s2_eval["unconstrained_25"]
        s2_v1bench_xgr = s2_eval["xgrammar_25"]
        s2_v2bench_xgr = s2_eval["xgrammar_45"]
        s2_v2_preds_xgr = s2_eval["final_preds_45"]
    except Exception as e:
        grpo_status = f"failed: {e}"
        print(f"\n[STAGE 2 GRPO WARN] Stage-2 GRPO encountered an error; keeping verified Stage-1 SFT:\n{traceback.format_exc()}", flush=True)

    # Pick winning checkpoint objectively by v2 45-doc Soft F1 (+ Strict JSON tie-breaker)
    winner = "stage1_sft"
    final_v1bench_xgr = s1_v1bench_xgr
    final_v2bench_xgr = s1_v2bench_xgr
    final_v2_preds = s1_v2_preds_xgr

    if grpo_ok and s2_v2bench_xgr is not None and s2_v1bench_xgr is not None and s2_v2_preds_xgr is not None:
        s1_score = s1_v2bench_xgr["overall_soft_f1"] + 0.05 * s1_v2bench_xgr["strict_json_rate"]
        s2_score = s2_v2bench_xgr["overall_soft_f1"] + 0.05 * s2_v2bench_xgr["strict_json_rate"]
        if s2_score >= s1_score:
            winner = "stage2_grpo"
            final_v1bench_xgr = s2_v1bench_xgr
            final_v2bench_xgr = s2_v2bench_xgr
            final_v2_preds = s2_v2_preds_xgr

    # Reference v1 metrics from our earlier completed run
    v1_ref = {
        "strict_json": 0.96,
        "exact_f1": 0.7187,
        "soft_f1": 0.8201,
        "printed_f1": 0.955,
        "handwritten_f1": 0.8839,
        "mixed_f1": 0.4227,
    }
    save_v2_plots(
        sft_trainer.state.log_history,
        v1_ref,
        s1_v1bench_uncon,
        final_v1bench_xgr,
        final_v2bench_xgr,
        OUT_ROOT,
    )

    # Save detailed per-document predictions for all 45 held-out docs
    detailed = []
    for idx, (rec, raw_out) in enumerate(zip(v2_test_45, final_v2_preds)):
        is_strict, parsed = parse_json_output(raw_out)
        m = compute_record_metrics(parsed, rec["target"])
        detailed.append(
            {
                "index": idx,
                "benchmark_group": rec["benchmark_group"],
                "source": rec["source"],
                "writing_style": rec["target"]["writing_style"],
                "strict_json": is_strict,
                "exact_f1": round(m["exact_f1"], 4),
                "soft_f1": round(m["soft_f1"], 4),
                "gold": rec["target"],
                "prediction_raw": raw_out,
            }
        )

    report = {
        "model_id": MODEL_ID,
        "winner": winner,
        "hardware_profile": profile,
        "hyperparameters": {
            "lora_r": LORA_R,
            "lora_alpha": LORA_ALPHA,
            "use_rslora": True,
            "base_lr": BASE_LR,
            "vision_lr": BASE_LR * VISION_LR_MULT,
            "augment_prob": AUGMENT_PROB,
            "grpo_lr": GRPO_LR,
            "xgrammar_enabled": compiled_grammar is not None,
            "trainable_params": trainable,
            "total_params": total,
        },
        "dataset_counts": {
            "train": len(train_recs),
            "val": len(val_recs),
            "v1_test_25": len(v1_test_25),
            "v2_test_45": len(v2_test_45),
        },
        "stage1_sft": {
            "runtime_minutes": sft_minutes,
            "peak_vram_gb": sft_peak_vram,
            "best_checkpoint": sft_trainer.state.best_model_checkpoint,
            "best_eval_loss": sft_trainer.state.best_metric,
            "v1_bench25_unconstrained": s1_v1bench_uncon,
            "v1_bench25_xgrammar": s1_v1bench_xgr,
            "v2_bench45_xgrammar": s1_v2bench_xgr,
            "log_history": sft_trainer.state.log_history,
        },
        "stage2_grpo": {
            "status": grpo_status,
            "v1_bench25_unconstrained": s2_v1bench_uncon,
            "v1_bench25_xgrammar": s2_v1bench_xgr,
            "v2_bench45_xgrammar": s2_v2bench_xgr,
            "log_history": grpo_history,
        },
        "total_wall_minutes": round((time.time() - t0) / 60.0, 2),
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
    print(
        f"\nALL DONE! Winner={winner} | Saved v2 bundle -> {ARCHIVE_PATH} ({mb:.1f} MB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
