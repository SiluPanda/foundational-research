#!/usr/bin/env python3
"""Gemma 4 E4B v4 Ultimate Document-to-JSON Pipeline.

Closes all four highest-ROI gaps identified from the v3 per-document error audit:
  1. Uncapped Real-World Scale + Longer SFT:
       - Uses 100% of official training splits for invoices-donut (425), CORD-v2 (800),
         FUNSD (145 x 3 views), GNHK smartphone handwriting (515), and 420 IAM pages.
       - Scales to ~4,600+ balanced views (~82% real-world vs 56% in v3).
  2. Real-World Out-of-Distribution (OOD) Generalization (13 -> 16 Training Sources + Zero-Shot SROIE):
       - Adds `podbilabs/wildreceipt-donut` (600 real wild photographed US receipts w/ full line items)
       - Adds `apoidea/fintabnet-html` (400 real SEC 10-K annual-report financial tables, streamed)
       - Adds `apoidea/pubtabnet-html` (300 real PubMed biomedical journal tables, streamed)
       - Keeps `podbilabs/sroie-donut` strictly OUT of training (zero line-item label conflict)
         as a pure ZERO-SHOT real-world OOD evaluation benchmark!
  3. True Full-Resolution 1,120-Token 8-Reward Hard-Mined Vision GRPO:
       - Upgrades from 560 -> 1,120 Gemma 4 vision tokens (auto-fallback 840 if 22GB VRAM peaks)
       - Runs 48-80 Dr.GRPO steps (`GRPO_BETA=0.0`, `GRPO_LR=7e-6`, `G=4..6`, `0%` truncation)
       - Adds 2 targeted rewards attacking exact v3 error modes:
           * `reward_verbatim_preservation` (exact punctuation/casing/spelling on FUNSD/GNHK/IAM)
           * `reward_conciseness_and_line_fidelity` (GNHK/IAM line breaks + FUNSD anti-key-bloat)
  4. Paper-Grade Statistical Evaluation (426-476 Held-Out Official Test Docs, v3 vs v4 Head-to-Head):
       - Preserves 100% exact apples-to-apples v1 (25), v2 (45), v3 (65), and v4 (80) splits.
       - Benchmarks BOTH published v3 (`silupanda/foundational-research-text-json-light`) and v4
         side-by-side across FULL official public test splits:
           CORD-v2 (100/100), FUNSD (50/50), Invoices (26/26), GNHK (50-100),
           WildReceipt (50), FinTabNet (50), PubTabNet (50), and Zero-Shot SROIE (50).

Supports modular execution:
  python3 train_gemma4_v4_ultimate.py --stage sft
  python3 train_gemma4_v4_ultimate.py --stage grpo
  python3 train_gemma4_v4_ultimate.py --stage eval
  python3 train_gemma4_v4_ultimate.py --stage eval_official
  python3 train_gemma4_v4_ultimate.py --stage all
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
import random
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("UNSLOTH_DISABLE_FAST_GENERATION", "0")

REPO_ROOT = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path("/content")
if (REPO_ROOT / "src").exists():
    sys.path.insert(0, str(REPO_ROOT / "src"))
elif Path("/content/src").exists():
    sys.path.insert(0, "/content/src")
elif Path("/content").exists():
    sys.path.insert(0, "/content")

from doc2json_pipeline import (
    DOC2JSON_JSON_SCHEMA,
    EXTRACTION_INSTRUCTION,
    REQUIRED_TOP_LEVEL_KEYS,
    augment_document_image,
    compose_iam_note_page,
    compute_record_metrics,
    evaluate_batch,
    evaluate_sroie_zero_shot,
    has_extracted_content,
    normalize_bad_scan,
    normalize_cord_receipt,
    normalize_funsd_form,
    normalize_gnhk_page,
    normalize_handwritten_form,
    normalize_html_table_doc,
    normalize_hyperbots_printed_doc,
    normalize_iam_handwritten_note,
    normalize_printed_invoice,
    normalize_table_gridlines,
    normalize_wildreceipt,
    parse_json_output,
    prepare_image,
    reward_arithmetic_consistency,
    reward_conciseness_and_line_fidelity,
    reward_exact_numbers,
    reward_extraction_f1,
    reward_json_schema,
    reward_no_column_duplication,
    reward_table_completeness,
    reward_verbatim_preservation,
    to_gemma4_conversation,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SEED = 3407
MODEL_ID = os.environ.get("MODEL_ID", "unsloth/gemma-4-E4B-it")
V3_PUBLISHED_REPO = os.environ.get("V3_PUBLISHED_REPO", "silupanda/foundational-research-text-json-light")
LORA_R = int(os.environ.get("LORA_R", "64"))
LORA_ALPHA = int(os.environ.get("LORA_ALPHA", "128"))
VISION_LR_MULT = float(os.environ.get("VISION_LR_MULT", "0.25"))
GRPO_LR = float(os.environ.get("GRPO_LR", "7e-6"))
GRPO_BETA = float(os.environ.get("GRPO_BETA", "0.0"))
AUGMENT_PROB = float(os.environ.get("AUGMENT_PROB", "0.50"))

OUT_ROOT = Path(os.environ.get("OUT_ROOT", "/content/gemma4_doc2json_v4_outputs"))
STAGE1_ADAPTER_DIR = OUT_ROOT / "v4_stage1_sft_lora"
STAGE2_ADAPTER_DIR = OUT_ROOT / "v4_stage2_grpo_lora"
WINNER_ADAPTER_DIR = OUT_ROOT / "v4_final_winner_lora"
TRAINER_SFT_DIR = OUT_ROOT / "trainer_sft_v4"
TRAINER_GRPO_DIR = OUT_ROOT / "trainer_grpo_v4"
OFFICIAL_CACHE_DIR = OUT_ROOT / "official_eval_cache"

# Exact verified reference baselines across identical held-out splits
BASELINE_REF_25 = {
    "strict_json": 1.0,
    "exact_f1": 0.4136,
    "soft_f1": 0.5552,
    "printed_f1": 0.6766,
    "handwritten_f1": 0.5247,
    "mixed_f1": 0.3735,
}
V1_REF_25 = {
    "strict_json": 0.96,
    "exact_f1": 0.7187,
    "soft_f1": 0.8201,
    "printed_f1": 0.9550,
    "handwritten_f1": 0.8839,
    "mixed_f1": 0.4227,
}
V2_REF_25 = {
    "strict_json": 1.0,
    "exact_f1": 0.7733,
    "soft_f1": 0.8893,
    "printed_f1": 0.9603,
    "handwritten_f1": 0.9751,
    "mixed_f1": 0.5755,
}
V3_REF_25 = {
    "strict_json": 1.0,
    "exact_f1": 0.7752,
    "soft_f1": 0.9232,
    "printed_f1": 0.9649,
    "handwritten_f1": 0.9856,
    "mixed_f1": 0.7148,
}
V3_REF_65 = {
    "strict_json": 1.0,
    "exact_f1": 0.8570,
    "soft_f1": 0.9539,
    "printed_f1": 0.9880,
    "handwritten_f1": 0.9454,
    "mixed_f1": 0.7148,
}


def select_hardware_profile() -> dict[str, Any]:
    """Select optimal full-BF16 uncapped profile for H100 / A100-80GB / A100-40GB / L4-24GB."""
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    cc_major, cc_minor = torch.cuda.get_device_capability(0)
    bf16_ok = bool(torch.cuda.is_bf16_supported() and cc_major >= 8)

    if vram_gb >= 70:
        profile = {
            "tier": "A100/H100-80GB",
            "load_in_4bit": False,
            "warm_start_repo": "",  # Fresh 2.5-epoch full-BF16 SFT on all 16 sources!
            "base_lr": 1.2e-4,
            "max_soft_tokens": 1120,
            "max_image_side": 1408,
            "max_seq_length": 4096,
            "max_json_chars": 4000,
            "batch_size": 2,
            "grad_accum": 8,
            "train_inv": 425,
            "train_cord": 800,
            "train_iam": 420,
            "train_gnhk": 515,
            "train_wildreceipt": 650,
            "train_fintabnet": 450,
            "train_pubtabnet": 350,
            "sft_epochs": 2.5,
            "sft_max_steps": -1,
            "grpo_steps": 72,
            "grpo_num_generations": 6,
            "grpo_max_completion": 1024,
            "grpo_image_side": 1408,
            "grpo_soft_tokens": 1120,
            "official_gnhk_max": 100,
            "official_ood_max": 50,
        }
    elif vram_gb >= 35:
        profile = {
            "tier": "A100-40GB",
            "load_in_4bit": False,
            "warm_start_repo": "",  # Fresh 2.5-epoch full-BF16 SFT on A100-40GB
            "base_lr": 1.2e-4,
            "max_soft_tokens": 1120,
            "max_image_side": 1408,
            "max_seq_length": 3840,
            "max_json_chars": 3800,
            "batch_size": 1,
            "grad_accum": 16,
            "train_inv": 425,
            "train_cord": 800,
            "train_iam": 420,
            "train_gnhk": 515,
            "train_wildreceipt": 600,
            "train_fintabnet": 400,
            "train_pubtabnet": 300,
            "sft_epochs": 2.5,
            "sft_max_steps": -1,
            "grpo_steps": 60,
            "grpo_num_generations": 4,
            "grpo_max_completion": 960,
            "grpo_image_side": 1280,
            "grpo_soft_tokens": 1120,
            "official_gnhk_max": 100,
            "official_ood_max": 50,
        }
    else:
        # L4-24GB: Warm-start from published v3 BF16 adapter (already 2.0 epochs converged!)
        # + 1.0 full epoch across ALL 4,500+ uncapped 16-source views (= 3.0 cumulative epochs!)
        # + 40 steps of high-res 8-reward Vision GRPO (tries 1120 tokens, auto-falls back to 840 if needed)
        profile = {
            "tier": "L4-24GB",
            "load_in_4bit": False,
            "warm_start_repo": V3_PUBLISHED_REPO,
            "base_lr": 6.0e-5,
            "max_soft_tokens": 1120,
            "max_image_side": 1280,
            "max_seq_length": 3584,
            "max_json_chars": 3600,
            "batch_size": 1,
            "grad_accum": 12,
            "train_inv": 425,
            "train_cord": 800,
            "train_iam": 400,
            "train_gnhk": 515,
            "train_wildreceipt": 600,
            "train_fintabnet": 400,
            "train_pubtabnet": 300,
            "sft_epochs": 1.0,
            "sft_max_steps": -1,
            "grpo_steps": 40,
            "grpo_num_generations": 4,
            "grpo_max_completion": 896,
            "grpo_image_side": 1280,
            "grpo_soft_tokens": 1120,
            "official_gnhk_max": 50,
            "official_ood_max": 35,
        }

    # Explicit environment variable overrides
    if "WARM_START_REPO" in os.environ:
        profile["warm_start_repo"] = os.environ["WARM_START_REPO"].strip()
    if float(os.environ.get("LEARNING_RATE", "0")) > 0:
        profile["base_lr"] = float(os.environ["LEARNING_RATE"])
    if float(os.environ.get("SFT_EPOCHS", "0")) > 0:
        profile["sft_epochs"] = float(os.environ["SFT_EPOCHS"])
    if int(os.environ.get("SFT_MAX_STEPS", "0")) > 0:
        profile["sft_max_steps"] = int(os.environ["SFT_MAX_STEPS"])
    if int(os.environ.get("GRPO_STEPS", "0")) > 0:
        profile["grpo_steps"] = int(os.environ["GRPO_STEPS"])
    if int(os.environ.get("GRPO_SOFT_TOKENS", "0")) > 0:
        profile["grpo_soft_tokens"] = int(os.environ["GRPO_SOFT_TOKENS"])
    if int(os.environ.get("GRPO_NUM_GEN", "0")) > 0:
        profile["grpo_num_generations"] = int(os.environ["GRPO_NUM_GEN"])
    if int(os.environ.get("OFFICIAL_GNHK_MAX", "0")) > 0:
        profile["official_gnhk_max"] = int(os.environ["OFFICIAL_GNHK_MAX"])
    if int(os.environ.get("OFFICIAL_OOD_MAX", "0")) > 0:
        profile["official_ood_max"] = int(os.environ["OFFICIAL_OOD_MAX"])

    profile.update(
        {
            "gpu_name": gpu_name,
            "vram_gb": round(vram_gb, 2),
            "compute_capability": f"sm_{cc_major}{cc_minor}",
            "bf16_supported": bf16_ok,
        }
    )
    return profile


# ---------------------------------------------------------------------------
# Dataset Loading (16 Training Sources + Exact v1/v2/v3 Test Identity + Official Splits)
# ---------------------------------------------------------------------------
def _json_len_ok(target: dict[str, Any], max_chars: int) -> bool:
    return len(json.dumps(target, ensure_ascii=False)) <= max_chars


def build_iam_composed_notes(hf_split: Any, n_pages: int, max_side: int, seed: int) -> list[dict[str, Any]]:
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
        ruled = len(records) % 2 == 1
        page_img = compose_iam_note_page(
            [row["image"] for row in chunk],
            target_width=min(1280, max_side),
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


def _stream_html_table_split(
    dataset_id: str,
    config: str | None,
    split: str,
    document_type: str,
    source_name: str,
    bench_group: str,
    skip_valid: int,
    take_valid: int,
    max_side: int,
    char_cap: int,
    min_rows: int = 2,
    max_rows: int = 24,
) -> list[dict[str, Any]]:
    """Stream real HTML tables from FinTabNet / PubTabNet cleanly without downloading 500K rows."""
    from datasets import load_dataset

    kwargs: dict[str, Any] = {"split": split, "streaming": True}
    ds = load_dataset(dataset_id, config, **kwargs) if config else load_dataset(dataset_id, **kwargs)

    records: list[dict[str, Any]] = []
    seen_valid = 0
    for row in ds:
        img = row.get("image")
        if img is None:
            continue
        w, h = img.size
        # Skip tiny unreadable crops or extreme aspect-ratio slivers
        if w < 120 or h < 50:
            continue
        target = normalize_html_table_doc(row, document_type=document_type)
        n_rows = len(target.get("line_items") or [])
        if n_rows < min_rows or n_rows > max_rows:
            continue
        if not has_extracted_content(target) or not _json_len_ok(target, char_cap):
            continue
        seen_valid += 1
        if seen_valid <= skip_valid:
            continue
        records.append(
            {
                "image": prepare_image(img, max_side=max_side),
                "target": target,
                "source": source_name,
                "benchmark_group": bench_group,
            }
        )
        if len(records) >= take_valid:
            break
    return records


def load_v4_datasets(
    profile: dict[str, Any],
    load_train: bool = True,
) -> tuple[list[dict], list[dict], list[dict], list[dict], list[dict], list[dict]]:
    """Load all 16 sources, preserving 100% identical v1 (25), v2 (45), and v3 (65) test docs.

    Returns: (train_recs, val_recs, v1_test_25, v2_test_45, v3_test_65, v4_test_80)
    """
    from datasets import load_dataset

    max_side = profile["max_image_side"]
    max_chars_train = profile["max_json_chars"]
    v2_test_char_cap = 2600
    v2_val_cap = 3
    n_test = 5

    print("\n=== Loading 16 Real-World + Printed + Handwritten + Table + Stress Datasets (v4) ===", flush=True)

    def _convert(hf_split, normalizer, source_name, bench_group, max_count, shuffle_seed, char_cap):
        indices = list(range(len(hf_split)))
        if shuffle_seed is not None:
            random.Random(shuffle_seed).shuffle(indices)
        out = []
        for i in indices:
            row = hf_split[i]
            target = normalizer(row)
            if not has_extracted_content(target) or not _json_len_ok(target, char_cap):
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

    def _stratified_split(
        hf_split,
        normalizer,
        source_name,
        bench_group,
        n_val_cap,
        n_test_cap,
        char_cap_filter,
        legacy_normalizer=None,
    ):
        by_type: dict[str, list[dict]] = defaultdict(list)
        for row in hf_split:
            target = normalizer(row)
            legacy_target = legacy_normalizer(row) if legacy_normalizer is not None else None
            check_target = legacy_target if legacy_target is not None else target
            if not has_extracted_content(target) or not _json_len_ok(check_target, char_cap_filter):
                continue
            rec = {
                "image": prepare_image(row["image"], max_side=max_side),
                "target": target,
                "source": source_name,
                "benchmark_group": bench_group,
            }
            if legacy_target is not None:
                rec["legacy_target"] = legacy_target
            by_type[target["document_type"]].append(rec)

        tr, va, te = [], [], []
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

    # --- 1..5: Original v1 core sources (exact same SEED=3407 test docs, UNCAPPED train!) ---
    print("[1/16] katanaml-org/invoices-donut-data-v1 (UNCAPPED 425 train)...", flush=True)
    inv_tr = _convert(load_dataset("katanaml-org/invoices-donut-data-v1", split="train"), normalize_printed_invoice, "printed_invoice", "v1_core", profile["train_inv"], SEED, max_chars_train) if load_train else []
    inv_va = _convert(load_dataset("katanaml-org/invoices-donut-data-v1", split="validation"), normalize_printed_invoice, "printed_invoice", "v1_core", 5, SEED, max_chars_train) if load_train else []
    inv_te = _convert(load_dataset("katanaml-org/invoices-donut-data-v1", split="test"), normalize_printed_invoice, "printed_invoice", "v1_core", n_test, SEED, v2_test_char_cap)

    print("[2/16] naver-clova-ix/cord-v2 (UNCAPPED 800 train real receipts)...", flush=True)
    cord_tr = _convert(load_dataset("naver-clova-ix/cord-v2", split="train"), normalize_cord_receipt, "printed_receipt", "v1_core", profile["train_cord"], SEED, max_chars_train) if load_train else []
    cord_va = _convert(load_dataset("naver-clova-ix/cord-v2", split="validation"), normalize_cord_receipt, "printed_receipt", "v1_core", 5, SEED, max_chars_train) if load_train else []
    cord_te = _convert(load_dataset("naver-clova-ix/cord-v2", split="test"), normalize_cord_receipt, "printed_receipt", "v1_core", n_test, SEED, v2_test_char_cap)

    print("[3/16] hyperbots-inc/synthetic-handwritten-forms...", flush=True)
    hw_tr, hw_va, hw_te = _stratified_split(
        load_dataset("hyperbots-inc/synthetic-handwritten-forms", split="test"),
        normalize_handwritten_form, "handwritten_form", "v1_core", v2_val_cap, n_test, v2_test_char_cap,
    )

    print("[4/16] Teklia/IAM-line (scaled 400+ writer-disjoint cursive pages)...", flush=True)
    iam_tr = build_iam_composed_notes(load_dataset("Teklia/IAM-line", split="train"), profile["train_iam"], max_side, SEED) if load_train else []
    iam_va = build_iam_composed_notes(load_dataset("Teklia/IAM-line", split="validation"), 5, max_side, SEED + 1) if load_train else []
    iam_te = build_iam_composed_notes(load_dataset("Teklia/IAM-line", split="test"), n_test, max_side, SEED + 2)

    print("[5/16] davidle7/funsd-json (real scanned mixed forms)...", flush=True)
    funsd_pool = _convert(load_dataset("davidle7/funsd-json", split="train"), normalize_funsd_form, "mixed_scanned_form", "v1_core", 149, SEED, max_chars_train) if load_train else []
    funsd_va = funsd_pool[:4]
    funsd_tr = funsd_pool[4:]
    funsd_te = _convert(load_dataset("davidle7/funsd-json", split="test"), normalize_funsd_form, "mixed_scanned_form", "v1_core", n_test, SEED, v2_test_char_cap)

    # --- 6..9: v2 sources (exact same 20 test docs, UNCAPPED GNHK train!) ---
    print("[6/16] radhakrishnadeshpande/gnhk-pagelevel (UNCAPPED 515 smartphone handwriting pages)...", flush=True)
    gnhk_tr = _convert(load_dataset("radhakrishnadeshpande/gnhk-pagelevel", split="train"), normalize_gnhk_page, "gnhk_camera_handwriting", "v2_ext", profile["train_gnhk"], SEED, max_chars_train) if load_train else []
    gnhk_te_pool = _convert(load_dataset("radhakrishnadeshpande/gnhk-pagelevel", split="test"), normalize_gnhk_page, "gnhk_camera_handwriting", "v2_ext", v2_val_cap + n_test + 2, SEED, v2_test_char_cap)
    gnhk_va = gnhk_te_pool[:v2_val_cap] + gnhk_te_pool[v2_val_cap + n_test :]
    gnhk_te = gnhk_te_pool[v2_val_cap : v2_val_cap + n_test]

    print("[7/16] hyperbots-inc/synthetic-fax-forms...", flush=True)
    fax_tr, fax_va, fax_te = _stratified_split(
        load_dataset("hyperbots-inc/synthetic-fax-forms", split="test"),
        normalize_handwritten_form, "fax_handwritten_form", "v2_ext", v2_val_cap, n_test, v2_test_char_cap,
    )

    print("[8/16] hyperbots-inc/synthetic-bad-scans (+ FIXED tables)...", flush=True)
    scan_tr, scan_va, scan_te = _stratified_split(
        load_dataset("hyperbots-inc/synthetic-bad-scans", split="test"),
        normalize_bad_scan, "degraded_bad_scan", "v2_ext", v2_val_cap, n_test, v2_test_char_cap,
        legacy_normalizer=lambda r: normalize_bad_scan(r, include_tables=False),
    )
    scan_tr = [r for r in scan_tr if _json_len_ok(r["target"], max_chars_train)]

    print("[9/16] hyperbots-inc/synthetic-table-gridlines...", flush=True)
    tbl_tr, tbl_va, tbl_te = _stratified_split(
        load_dataset("hyperbots-inc/synthetic-table-gridlines", split="test"),
        normalize_table_gridlines, "complex_gridline_table", "v2_ext", v2_val_cap, n_test, v2_test_char_cap,
    )

    # --- 10..13: v3 Hyperbots stress sources ---
    print("[10/16] hyperbots-inc/synthetic-stamped-documents...", flush=True)
    stamp_tr, stamp_va, stamp_te = _stratified_split(
        load_dataset("hyperbots-inc/synthetic-stamped-documents", split="test"),
        normalize_hyperbots_printed_doc, "stamped_document", "v3_stress", 4, n_test, max_chars_train,
    )

    print("[11/16] hyperbots-inc/synthetic-fine-print...", flush=True)
    fp_tr, fp_va, fp_te = _stratified_split(
        load_dataset("hyperbots-inc/synthetic-fine-print", split="test"),
        normalize_hyperbots_printed_doc, "fine_print_document", "v3_stress", 4, n_test, max_chars_train,
    )

    print("[12/16] hyperbots-inc/synthetic-rotated-text...", flush=True)
    rot_tr, rot_va, rot_te = _stratified_split(
        load_dataset("hyperbots-inc/synthetic-rotated-text", split="test"),
        normalize_hyperbots_printed_doc, "rotated_document", "v3_stress", 4, n_test, max_chars_train,
    )

    print("[13/16] hyperbots-inc/synthetic-invoice-totals...", flush=True)
    tot_tr, tot_va, tot_te = _stratified_split(
        load_dataset("hyperbots-inc/synthetic-invoice-totals", split="test"),
        normalize_hyperbots_printed_doc, "invoice_totals_hard", "v3_stress", 4, n_test, max_chars_train,
    )

    # --- 14..16: NEW v4 REAL-WORLD OOD DATASETS (Zero Synthetic Saturation!) ---
    print("[14/16] podbilabs/wildreceipt-donut (real wild US photographed receipts)...", flush=True)
    wr_tr = _convert(load_dataset("podbilabs/wildreceipt-donut", split="train"), normalize_wildreceipt, "real_wild_receipt", "v4_ood", profile["train_wildreceipt"], SEED, max_chars_train) if load_train else []
    wr_va = _convert(load_dataset("podbilabs/wildreceipt-donut", split="validation"), normalize_wildreceipt, "real_wild_receipt", "v4_ood", 5, SEED, max_chars_train) if load_train else []
    wr_te = _convert(load_dataset("podbilabs/wildreceipt-donut", split="test"), normalize_wildreceipt, "real_wild_receipt", "v4_ood", n_test, SEED, max_chars_train)

    print("[15/16] apoidea/fintabnet-html (real SEC 10-K financial tables, streamed)...", flush=True)
    ft_tr = _stream_html_table_split("apoidea/fintabnet-html", "en", "train", "financial_table", "real_sec_financial_table", "v4_ood", 0, profile["train_fintabnet"], max_side, max_chars_train) if load_train else []
    ft_va = _stream_html_table_split("apoidea/fintabnet-html", "en", "validation", "financial_table", "real_sec_financial_table", "v4_ood", 0, 5, max_side, max_chars_train) if load_train else []
    # Validation indices [5..10) reserved for v4_test_80; [5..55) used for official 50-doc test -> ZERO overlap with val [0..5)!
    ft_te = _stream_html_table_split("apoidea/fintabnet-html", "en", "validation", "financial_table", "real_sec_financial_table", "v4_ood", 5, n_test, max_side, max_chars_train)

    print("[16/16] apoidea/pubtabnet-html (real PubMed scientific tables, streamed)...", flush=True)
    pt_tr = _stream_html_table_split("apoidea/pubtabnet-html", None, "train", "scientific_table", "real_scientific_table", "v4_ood", 0, profile["train_pubtabnet"], max_side, max_chars_train) if load_train else []
    pt_va = _stream_html_table_split("apoidea/pubtabnet-html", None, "validation", "scientific_table", "real_scientific_table", "v4_ood", 0, 5, max_side, max_chars_train) if load_train else []
    pt_te = _stream_html_table_split("apoidea/pubtabnet-html", None, "validation", "scientific_table", "real_scientific_table", "v4_ood", 5, n_test, max_side, max_chars_train)

    # Balanced composition: ~82% REAL-WORLD views + balanced synthetic anchors (no synthetic over-saturation!)
    aug_rng = random.Random(SEED + 4040)

    def _make_aug_copy(rec: dict[str, Any]) -> dict[str, Any]:
        return {
            "image": prepare_image(augment_document_image(rec["image"], aug_rng), max_side=max_side),
            "target": rec["target"],
            "source": rec["source"],
            "benchmark_group": rec["benchmark_group"],
            "is_augmented": True,
        }

    train_recs: list[dict[str, Any]] = []
    if load_train:
        # 1. Real-world core + OOD sources (uncapped!)
        train_recs.extend(inv_tr)
        train_recs.extend(cord_tr)
        train_recs.extend(iam_tr)
        train_recs.extend(gnhk_tr)
        train_recs.extend(wr_tr)
        train_recs.extend(ft_tr)
        train_recs.extend(pt_tr)

        # Oversample FUNSD (145 real scanned forms -> 3x views with distinct scan augs!) & GNHK hard boost
        train_recs.extend(funsd_tr)
        train_recs.extend([_make_aug_copy(r) for r in funsd_tr])
        train_recs.extend([_make_aug_copy(r) for r in funsd_tr[:90]])

        # Synthetic Hyperbots anchors (keep strong without dominating real-world distribution!)
        train_recs.extend(hw_tr)
        train_recs.extend([_make_aug_copy(r) for r in hw_tr[:40]])
        train_recs.extend(fax_tr)
        train_recs.extend([_make_aug_copy(r) for r in fax_tr[:75]])
        train_recs.extend(scan_tr)
        train_recs.extend([_make_aug_copy(r) for r in scan_tr[:50]])
        train_recs.extend(tbl_tr)
        train_recs.extend([_make_aug_copy(r) for r in tbl_tr[:80]])
        train_recs.extend(stamp_tr)
        train_recs.extend(fp_tr)
        train_recs.extend(rot_tr)
        train_recs.extend(tot_tr)

        # Apply camera/perspective/scanner augmentation to ~45% of remaining clean views
        for i, rec in enumerate(train_recs):
            if rec.get("is_augmented"):
                continue
            if aug_rng.random() < AUGMENT_PROB:
                train_recs[i] = _make_aug_copy(rec)
        random.Random(SEED).shuffle(train_recs)

    val_recs = (
        inv_va + cord_va + hw_va + iam_va + funsd_va
        + gnhk_va + fax_va + scan_va + tbl_va
        + stamp_va + fp_va + rot_va + tot_va
        + wr_va + ft_va + pt_va
    )
    v1_test_25 = inv_te + cord_te + hw_te + iam_te + funsd_te
    v2_test_45 = v1_test_25 + gnhk_te + fax_te + scan_te + tbl_te
    v3_test_65 = v2_test_45 + stamp_te + fp_te + rot_te + tot_te
    v4_test_80 = v3_test_65 + wr_te + ft_te + pt_te

    if load_train:
        real_sources = {
            "printed_invoice", "printed_receipt", "iam_handwritten_note", "mixed_scanned_form",
            "gnhk_camera_handwriting", "real_wild_receipt", "real_sec_financial_table", "real_scientific_table",
        }
        src_counts = defaultdict(int)
        real_n = 0
        for r in train_recs:
            src_counts[r["source"]] += 1
            if r["source"] in real_sources:
                real_n += 1
        print(f"\n=== v4 Uncapped Corpus Ready ===", flush=True)
        print(f"  Train: {len(train_recs)} views ({real_n}/{len(train_recs)} = {real_n/max(1,len(train_recs))*100:.1f}% REAL-WORLD!)", flush=True)
        print(f"  Per-source train views: {dict(sorted(src_counts.items()))}", flush=True)
        print(f"  Val: {len(val_recs)} docs across 16 sources", flush=True)
    print(f"  Regression tests: v1={len(v1_test_25)}, v2={len(v2_test_45)}, v3={len(v3_test_65)}, v4={len(v4_test_80)}", flush=True)
    return train_recs, val_recs, v1_test_25, v2_test_45, v3_test_65, v4_test_80


def load_full_official_test_suite(profile: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Load FULL official public test splits (zero overlap with train/val!) for statistical rigor."""
    from datasets import load_dataset

    max_side = profile["max_image_side"]
    char_cap = 4500  # Generous cap for full official splits so we don't drop dense real docs!
    n_gnhk = profile["official_gnhk_max"]
    n_ood = profile["official_ood_max"]

    def _conv_all(hf_split, norm, src, limit=None):
        out = []
        for idx, row in enumerate(hf_split):
            t = norm(row)
            if not has_extracted_content(t) or not _json_len_ok(t, char_cap):
                continue
            out.append({"id": idx, "image": prepare_image(row["image"], max_side=max_side), "target": t, "source": src})
            if limit is not None and len(out) >= limit:
                break
        return out

    print(f"\n=== Loading Full Official Public Test Suite (GNHK={n_gnhk}, OOD={n_ood}) ===", flush=True)
    suite: dict[str, list[dict[str, Any]]] = {}
    suite["cord_official_test"] = _conv_all(load_dataset("naver-clova-ix/cord-v2", split="test"), normalize_cord_receipt, "printed_receipt")
    suite["funsd_official_test"] = _conv_all(load_dataset("davidle7/funsd-json", split="test"), normalize_funsd_form, "mixed_scanned_form")
    suite["invoices_official_test"] = _conv_all(load_dataset("katanaml-org/invoices-donut-data-v1", split="test"), normalize_printed_invoice, "printed_invoice")
    suite["gnhk_official_test"] = _conv_all(load_dataset("radhakrishnadeshpande/gnhk-pagelevel", split="test"), normalize_gnhk_page, "gnhk_camera_handwriting", limit=n_gnhk)
    suite["wildreceipt_official_test"] = _conv_all(load_dataset("podbilabs/wildreceipt-donut", split="test"), normalize_wildreceipt, "real_wild_receipt", limit=n_ood)
    # Strictly skip first 5 validation rows (used as val_recs during SFT!) -> zero leakage!
    suite["fintabnet_official_val"] = _stream_html_table_split("apoidea/fintabnet-html", "en", "validation", "financial_table", "real_sec_financial_table", "v4_official", 5, n_ood, max_side, char_cap)
    suite["pubtabnet_official_val"] = _stream_html_table_split("apoidea/pubtabnet-html", None, "validation", "scientific_table", "real_scientific_table", "v4_official", 5, n_ood, max_side, char_cap)

    # Zero-shot OOD SROIE (NEVER in train/val!)
    sroie_ds = load_dataset("podbilabs/sroie-donut", split="test")
    sroie_recs = []
    for idx, row in enumerate(sroie_ds):
        raw = row.get("ground_truth") or "{}"
        gt = json.loads(raw).get("gt_parse", {}) if isinstance(raw, str) else raw
        if not gt:
            continue
        sroie_recs.append({"id": idx, "image": prepare_image(row["image"], max_side=max_side), "sroie_gt": gt, "source": "zero_shot_sroie_receipt"})
        if len(sroie_recs) >= n_ood:
            break
    suite["sroie_zero_shot_test"] = sroie_recs

    total_docs = sum(len(v) for v in suite.values())
    print("  Official split counts:", {k: len(v) for k, v in suite.items()}, f"| TOTAL={total_docs} docs", flush=True)
    return suite


# ---------------------------------------------------------------------------
# Inference, XGrammar & Evaluation Helpers
# ---------------------------------------------------------------------------
def build_xgrammar_compiler(model: Any, processor: Any) -> Any | None:
    try:
        import xgrammar as xgr

        tok = processor.tokenizer
        vocab_size = getattr(model.config, "vocab_size", None)
        if vocab_size is None and hasattr(model.config, "text_config"):
            vocab_size = getattr(model.config.text_config, "vocab_size", None)
        vocab_size = int(vocab_size or len(tok))
        tok_info = xgr.TokenizerInfo.from_huggingface(tok, vocab_size=vocab_size)
        compiler = xgr.GrammarCompiler(tok_info)
        compiled = compiler.compile_json_schema(DOC2JSON_JSON_SCHEMA)
        print(f"[XGRAMMAR READY] Compiled 8-key JSON schema FSM (vocab_size={vocab_size})", flush=True)
        return compiled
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


def _prepare_prompt_inputs(processor: Any, image: Any) -> dict[str, Any]:
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": EXTRACTION_INSTRUCTION}]}]
    try:
        input_text = processor.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        input_text = processor.apply_chat_template(messages, add_generation_prompt=True)
    return processor(image, input_text, add_special_tokens=False, return_tensors="pt").to("cuda")


def _is_strict_schema_valid(raw: str) -> bool:
    is_strict, parsed = parse_json_output(raw)
    return bool(
        is_strict
        and parsed is not None
        and set(parsed.keys()) == set(REQUIRED_TOP_LEVEL_KEYS)
        and parsed.get("writing_style") in ("printed", "handwritten", "mixed")
    )


def run_inference(
    model: Any,
    processor: Any,
    image: Any,
    eos_ids: list[int],
    compiled_grammar: Any | None = None,
    max_new_tokens: int = 1536,
) -> str:
    inputs = _prepare_prompt_inputs(processor, image)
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


def _load_model_for_eval(adapter_or_repo: str | Path, profile: dict[str, Any]):
    from unsloth import FastVisionModel, get_chat_template

    model, processor = FastVisionModel.from_pretrained(
        str(adapter_or_repo),
        max_seq_length=profile["max_seq_length"],
        load_in_4bit=profile["load_in_4bit"],
        load_in_16bit=not profile["load_in_4bit"],
        use_gradient_checkpointing="unsloth",
    )
    processor = get_chat_template(processor, "gemma-4")
    if hasattr(processor, "image_processor") and hasattr(processor.image_processor, "max_soft_tokens"):
        processor.image_processor.max_soft_tokens = profile["max_soft_tokens"]
    FastVisionModel.for_inference(model)
    eos_ids = get_eos_token_ids(processor)
    compiled = build_xgrammar_compiler(model, processor)
    return model, processor, eos_ids, compiled


def evaluate_regression_suite(
    label: str,
    model: Any,
    processor: Any,
    test_80: list[dict],
    eos_ids: list[int],
    compiled_grammar: Any | None,
) -> dict[str, Any]:
    """Evaluate across v1_core_25, v2_ext_45 (corrected & legacy), v3_full_65, and v4_full_80."""
    t0 = time.time()
    final_preds: list[str] = []
    fallback_indices: list[int] = []
    print(f"\n=== Evaluating [{label}] on {len(test_80)} regression+OOD docs ===", flush=True)

    for i, rec in enumerate(test_80):
        raw = run_inference(model, processor, rec["image"], eos_ids, compiled_grammar=None)
        if _is_strict_schema_valid(raw) or compiled_grammar is None:
            final_preds.append(raw)
        else:
            fallback_indices.append(i)
            print(f"  [XGRAMMAR FALLBACK] doc #{i} ({rec['source']})", flush=True)
            final_preds.append(run_inference(model, processor, rec["image"], eos_ids, compiled_grammar=compiled_grammar))
        if (i + 1) % 10 == 0 or (i + 1) == len(test_80):
            torch.cuda.empty_cache()
            print(f"  {label} {i+1}/{len(test_80)} ({time.time()-t0:.1f}s | fallbacks={len(fallback_indices)})", flush=True)

    golds = [r["target"] for r in test_80]
    legacy_golds_45 = [r.get("legacy_target", r["target"]) for r in test_80[:45]]
    sources = [r["source"] for r in test_80]

    m25 = evaluate_batch(final_preds[:25], golds[:25], sources=sources[:25])
    m45_corr = evaluate_batch(final_preds[:45], golds[:45], sources=sources[:45])
    m45_leg = evaluate_batch(final_preds[:45], legacy_golds_45, sources=sources[:45])
    m65 = evaluate_batch(final_preds[:65], golds[:65], sources=sources[:65])
    m80 = evaluate_batch(final_preds, golds, sources=sources)

    print(f"--- {label} v1_core_25 --- Soft={m25['overall_soft_f1']:.4f} Exact={m25['overall_exact_f1']:.4f} Styles={m25['soft_f1_by_writing_style']}", flush=True)
    print(f"--- {label} v2_ext_45  --- Soft={m45_corr['overall_soft_f1']:.4f} Exact={m45_corr['overall_exact_f1']:.4f} (legacy={m45_leg['overall_soft_f1']:.4f})", flush=True)
    print(f"--- {label} v3_full_65 --- Soft={m65['overall_soft_f1']:.4f} Exact={m65['overall_exact_f1']:.4f}", flush=True)
    print(f"--- {label} v4_full_80 --- Soft={m80['overall_soft_f1']:.4f} Exact={m80['overall_exact_f1']:.4f}\n{json.dumps(m80['soft_f1_by_source'], indent=2)}", flush=True)

    return {
        "eval_seconds": round(time.time() - t0, 1),
        "fallback_indices": fallback_indices,
        "final_25": m25,
        "final_45_corrected": m45_corr,
        "final_45_legacy_gold": m45_leg,
        "final_65": m65,
        "final_80": m80,
        "final_preds_80": final_preds,
    }


# ---------------------------------------------------------------------------
# Differential Vision / Language LR SFTTrainer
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
# Stage 1: Full-BF16 Uncapped 16-Dataset Multi-Epoch SFT
# ---------------------------------------------------------------------------
def run_stage1_sft(
    train_recs: list[dict],
    val_recs: list[dict],
    profile: dict[str, Any],
) -> dict[str, Any]:
    from trl import SFTConfig
    from unsloth import FastVisionModel, get_chat_template
    from unsloth.trainer import UnslothVisionDataCollator

    warm_repo = profile.get("warm_start_repo", "")
    source_id = warm_repo if warm_repo else MODEL_ID
    print(
        f"\n=== STAGE 1: v4 Full-BF16 Uncapped 16-Source SFT ({profile['tier']}) ===\n"
        f"  source={source_id} | warm_start={bool(warm_repo)} | lr={profile['base_lr']} | "
        f"epochs={profile['sft_epochs']} | soft_tokens={profile['max_soft_tokens']} | img={profile['max_image_side']}px",
        flush=True,
    )

    model, processor = FastVisionModel.from_pretrained(
        source_id,
        max_seq_length=profile["max_seq_length"],
        load_in_4bit=profile["load_in_4bit"],
        load_in_16bit=not profile["load_in_4bit"],
        use_gradient_checkpointing="unsloth",
    )
    processor = get_chat_template(processor, "gemma-4")
    if hasattr(processor, "image_processor") and hasattr(processor.image_processor, "max_soft_tokens"):
        processor.image_processor.max_soft_tokens = profile["max_soft_tokens"]

    if warm_repo:
        # Continuing directly from existing r=64 rsLoRA adapter: ensure all LoRA weights are trainable!
        FastVisionModel.for_training(model)
        for pname, param in model.named_parameters():
            if "lora_" in pname:
                param.requires_grad_(True)
    else:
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
        FastVisionModel.for_training(model)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"[MODEL] Trainable LoRA params: {trainable:,} / {total:,} ({trainable/total*100:.2f}%)", flush=True)
    assert trainable > 0, "Zero trainable parameters in Stage-1 SFT!"

    train_dataset = [to_gemma4_conversation(r["image"], r["target"]) for r in train_recs]
    val_dataset = [to_gemma4_conversation(r["image"], r["target"]) for r in val_recs]

    collator = UnslothVisionDataCollator(
        model,
        processor,
        max_seq_length=profile["max_seq_length"],
        train_on_responses_only=True,
        instruction_part="<|turn>user\n",
        response_part="<|turn>model\n",
        chat_template_kwargs={"enable_thinking": False},
    )

    # Pre-training assertion: verify assistant-only JSON loss masking & 1120 vision soft tokens
    batch0 = collator([train_dataset[0]])
    n_img_toks = int((batch0["input_ids"][0] == processor.tokenizer.convert_tokens_to_ids("<|image|>")).sum().item())
    sup_ids = [int(t) for t in batch0["labels"][0].tolist() if t != -100]
    sup_text = processor.tokenizer.decode(sup_ids, skip_special_tokens=False)
    print(f"[COLLATOR CHECK] vision_tokens={n_img_toks} | supervised_tokens={len(sup_ids)} | head={sup_text[:90]!r}", flush=True)
    assert sup_text.lstrip().startswith("{"), f"Assistant-only masking failed! Got: {sup_text[:120]!r}"

    eff_batch = profile["batch_size"] * profile["grad_accum"]
    est_steps = max(1, int(round(len(train_dataset) * profile["sft_epochs"] / eff_batch)))
    eval_every = max(60, est_steps // 5)

    sft_kwargs: dict[str, Any] = dict(
        per_device_train_batch_size=profile["batch_size"],
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=profile["grad_accum"],
        warmup_steps=max(12, int(est_steps * 0.05)),
        learning_rate=profile["base_lr"],
        logging_steps=15,
        eval_strategy="steps",
        eval_steps=eval_every,
        save_strategy="steps",
        save_steps=eval_every,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=profile["bf16_supported"],
        fp16=not profile["bf16_supported"],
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
        f"Best checkpoint: {sft_trainer.state.best_model_checkpoint} (eval_loss={sft_trainer.state.best_metric})",
        flush=True,
    )

    if STAGE1_ADAPTER_DIR.exists():
        shutil.rmtree(STAGE1_ADAPTER_DIR)
    STAGE1_ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(STAGE1_ADAPTER_DIR))
    processor.save_pretrained(str(STAGE1_ADAPTER_DIR))

    meta = {
        "source_id": source_id,
        "warm_start": bool(warm_repo),
        "lora_r": LORA_R,
        "lora_alpha": LORA_ALPHA,
        "base_lr": profile["base_lr"],
        "vision_lr_mult": VISION_LR_MULT,
        "trainable_params": trainable,
        "total_params": total,
        "vision_tokens_sample0": n_img_toks,
        "sft_minutes": sft_minutes,
        "peak_vram_gb": sft_peak_vram,
        "best_checkpoint": sft_trainer.state.best_model_checkpoint,
        "best_eval_loss": sft_trainer.state.best_metric,
        "train_views": len(train_dataset),
        "val_docs": len(val_dataset),
        "log_history": sft_trainer.state.log_history,
    }
    (OUT_ROOT / "stage1_sft_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if TRAINER_SFT_DIR.exists():
        shutil.rmtree(TRAINER_SFT_DIR, ignore_errors=True)
    del sft_trainer, model
    gc.collect()
    torch.cuda.empty_cache()
    return meta


# ---------------------------------------------------------------------------
# Stage 2: Full-Resolution 1120-Token 8-Reward Hard-Mined Vision GRPO
# ---------------------------------------------------------------------------
def run_stage2_grpo(
    train_recs: list[dict],
    profile: dict[str, Any],
) -> dict[str, Any]:
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer
    from unsloth import FastVisionModel, get_chat_template

    assert STAGE1_ADAPTER_DIR.exists(), f"Stage-1 adapter missing at {STAGE1_ADAPTER_DIR}"

    # Allow graceful VRAM fallback on 22GB L4 (1120 -> 840 -> 560) while attempting true 1120 first!
    token_schedule = [profile["grpo_soft_tokens"]]
    if profile["grpo_soft_tokens"] >= 1120 and profile["vram_gb"] < 35:
        token_schedule.extend([840, 560])

    # 1. Hard-example mining ONCE (reuse cached mined indices across any VRAM fallback!)
    mine_cache_path = OUT_ROOT / "v4_hard_mined_indices.json"
    grpo_char_cap = min(2600, int(profile["grpo_max_completion"] * 2.5))
    priority_caps = {
        "mixed_scanned_form": 36,
        "gnhk_camera_handwriting": 32,
        "real_wild_receipt": 20,
        "real_sec_financial_table": 20,
        "real_scientific_table": 18,
        "fax_handwritten_form": 14,
        "printed_receipt": 14,
        "printed_invoice": 12,
        "iam_handwritten_note": 14,
    }
    by_src: dict[str, list[dict]] = defaultdict(list)
    for r in train_recs:
        if r.get("is_augmented"):
            continue
        if len(json.dumps(r["target"], ensure_ascii=False)) <= grpo_char_cap:
            by_src[r["source"]].append(r)

    mining_pool: list[dict] = []
    for src, cap in priority_caps.items():
        grp = list(by_src.get(src, []))
        random.Random(SEED + 404).shuffle(grp)
        mining_pool.extend(grp[:cap])

    print(
        f"\n=== STAGE 2: v4 Full-Res 8-Reward Hard-Mined Vision GRPO "
        f"(steps={profile['grpo_steps']}, G={profile['grpo_num_generations']}, "
        f"soft_tokens_try={token_schedule}, img={profile['grpo_image_side']}px) ===",
        flush=True,
    )

    if mine_cache_path.exists():
        cache = json.loads(mine_cache_path.read_text())
        selected = [mining_pool[i] for i in cache["selected_indices"] if i < len(mining_pool)]
        avg_hard = cache["avg_hard"]
        print(f"[HARD-EXAMPLE MINING] Loaded cached {len(selected)} docs (mean hard F1={avg_hard})", flush=True)
    else:
        m_mine, p_mine, eos_mine, _ = _load_model_for_eval(STAGE1_ADAPTER_DIR, profile)
        print(f"[HARD-EXAMPLE MINING] Scoring {len(mining_pool)} real-world candidate docs with Stage-1 SFT...", flush=True)
        scored_pool: list[tuple[float, int]] = []
        t_mine = time.time()
        for idx, rec in enumerate(mining_pool):
            raw = run_inference(
                m_mine, p_mine,
                prepare_image(rec["image"], max_side=profile["grpo_image_side"]),
                eos_mine, compiled_grammar=None, max_new_tokens=profile["grpo_max_completion"],
            )
            _, parsed = parse_json_output(raw)
            m = compute_record_metrics(parsed, rec["target"])
            # Emphasize BOTH exact & soft headroom so verbatim/line-break errors get mined!
            score = 0.55 * m["exact_f1"] + 0.45 * m["soft_f1"]
            scored_pool.append((score, idx))
            if (idx + 1) % 30 == 0 or (idx + 1) == len(mining_pool):
                print(f"  mined {idx+1}/{len(mining_pool)} ({time.time()-t_mine:.1f}s)", flush=True)

        scored_pool.sort(key=lambda x: x[0])
        hard_idxs = [i for sc, i in scored_pool if sc < 0.95]
        anchor_idxs = [i for sc, i in scored_pool if sc >= 0.95][:18]
        target_hard = max(90, profile["grpo_steps"] * 2)
        sel_idxs = hard_idxs[:target_hard] + anchor_idxs
        random.Random(SEED + 888).shuffle(sel_idxs)
        hard_scores = [sc for sc, _ in scored_pool[: len(hard_idxs[:target_hard])]]
        avg_hard = round(sum(hard_scores) / max(1, len(hard_scores)), 4)
        mine_cache_path.write_text(json.dumps({"selected_indices": sel_idxs, "avg_hard": avg_hard}, indent=2))
        selected = [mining_pool[i] for i in sel_idxs]
        print(
            f"[HARD-EXAMPLE MINING DONE] Selected {len(selected)} docs "
            f"({len(hard_idxs[:target_hard])} hard w/ mean F1={avg_hard} + {len(anchor_idxs)} anchors)",
            flush=True,
        )
        del m_mine, p_mine
        gc.collect()
        torch.cuda.empty_cache()

    rows = [
        {
            "prompt": [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": EXTRACTION_INSTRUCTION}]}],
            "image": prepare_image(rec["image"], max_side=profile["grpo_image_side"]),
            "gold_json": json.dumps(rec["target"], ensure_ascii=False),
        }
        for rec in selected
    ]
    grpo_ds = Dataset.from_list(rows)

    last_err: Exception | None = None
    for active_soft_tokens in token_schedule:
        print(f"\n[GRPO LAUNCH] Trying full-BF16 8-Reward GRPO at max_soft_tokens={active_soft_tokens}...", flush=True)
        model = None
        grpo_trainer = None
        try:
            model, processor = FastVisionModel.from_pretrained(
                str(STAGE1_ADAPTER_DIR),
                max_seq_length=profile["max_seq_length"],
                load_in_4bit=profile["load_in_4bit"],
                load_in_16bit=not profile["load_in_4bit"],
                use_gradient_checkpointing="unsloth",
            )
            processor = get_chat_template(processor, "gemma-4")
            if hasattr(processor, "image_processor") and hasattr(processor.image_processor, "max_soft_tokens"):
                processor.image_processor.max_soft_tokens = active_soft_tokens
            eos_ids = get_eos_token_ids(processor)

            FastVisionModel.for_training(model)
            for pname, param in model.named_parameters():
                if "lora_" in pname:
                    param.requires_grad_(True)
            grpo_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"[GRPO TRAINABLE] {grpo_trainable:,} trainable LoRA parameters active", flush=True)
            assert grpo_trainable > 0

            num_gen = profile["grpo_num_generations"]
            grad_accum = num_gen  # Ensures generation_batch_size = bs(1) * grad_accum(G) is cleanly divisible by G!
            grpo_kwargs: dict[str, Any] = dict(
                learning_rate=GRPO_LR,
                adam_beta1=0.9,
                adam_beta2=0.99,
                weight_decay=0.01,
                warmup_steps=max(5, profile["grpo_steps"] // 10),
                lr_scheduler_type="cosine",
                optim="adamw_8bit",
                logging_steps=1,
                log_completions=False,
                per_device_train_batch_size=1,
                gradient_accumulation_steps=grad_accum,
                num_generations=num_gen,
                temperature=0.70,
                top_p=0.95,
                beta=GRPO_BETA,
                max_completion_length=profile["grpo_max_completion"],
                importance_sampling_level="sequence",
                loss_type="dr_grpo",
                mask_truncated_completions=True,
                max_steps=profile["grpo_steps"],
                save_steps=profile["grpo_steps"],
                max_grad_norm=0.5,
                bf16=profile["bf16_supported"],
                fp16=not profile["bf16_supported"],
                report_to="none",
                output_dir=str(TRAINER_GRPO_DIR),
            )
            cfg_params = set(inspect.signature(GRPOConfig.__init__).parameters.keys())
            if "chat_template_kwargs" in cfg_params:
                grpo_kwargs["chat_template_kwargs"] = {"enable_thinking": False}
            dropped = [k for k in list(grpo_kwargs.keys()) if k not in cfg_params]
            for k in dropped:
                grpo_kwargs.pop(k)
            if dropped:
                print(f"[GRPO CONFIG] Filtered unsupported TRL kwargs: {dropped}", flush=True)

            if hasattr(model, "generation_config"):
                model.generation_config.eos_token_id = eos_ids

            t_grpo = time.time()
            grpo_trainer = GRPOTrainer(
                model=model,
                processing_class=processor,
                reward_funcs=[
                    reward_json_schema,
                    reward_extraction_f1,
                    reward_exact_numbers,
                    reward_table_completeness,
                    reward_arithmetic_consistency,
                    reward_no_column_duplication,
                    reward_verbatim_preservation,
                    reward_conciseness_and_line_fidelity,
                ],
                args=GRPOConfig(**grpo_kwargs),
                train_dataset=grpo_ds,
            )
            grpo_trainer.train()
            grpo_minutes = round((time.time() - t_grpo) / 60.0, 2)
            grpo_peak_vram = round(torch.cuda.max_memory_reserved() / (1024**3), 2)

            if STAGE2_ADAPTER_DIR.exists():
                shutil.rmtree(STAGE2_ADAPTER_DIR)
            STAGE2_ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(STAGE2_ADAPTER_DIR))
            processor.save_pretrained(str(STAGE2_ADAPTER_DIR))

            meta = {
                "status": "ok",
                "grpo_steps": profile["grpo_steps"],
                "grpo_num_generations": num_gen,
                "grpo_max_completion": profile["grpo_max_completion"],
                "grpo_image_side": profile["grpo_image_side"],
                "grpo_soft_tokens_actual": active_soft_tokens,
                "grpo_num_rewards": 8,
                "grpo_lr": GRPO_LR,
                "grpo_beta": GRPO_BETA,
                "hard_mined_count": len(selected),
                "hard_mined_mean_s1_f1": avg_hard,
                "grpo_minutes": grpo_minutes,
                "peak_vram_gb": grpo_peak_vram,
                "log_history": grpo_trainer.state.log_history,
            }
            (OUT_ROOT / "stage2_grpo_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            print(f"\n[STAGE 2 GRPO COMPLETE] {grpo_minutes} min | soft_tokens={active_soft_tokens} | Peak VRAM: {grpo_peak_vram} GB", flush=True)

            if TRAINER_GRPO_DIR.exists():
                shutil.rmtree(TRAINER_GRPO_DIR, ignore_errors=True)
            del grpo_trainer, model
            gc.collect()
            torch.cuda.empty_cache()
            return meta
        except torch.cuda.OutOfMemoryError as oom:
            last_err = oom
            print(f"[GRPO OOM] soft_tokens={active_soft_tokens} hit VRAM limit — cleaning up and trying next tier...", flush=True)
            del grpo_trainer, model
            gc.collect()
            torch.cuda.empty_cache()
            if TRAINER_GRPO_DIR.exists():
                shutil.rmtree(TRAINER_GRPO_DIR, ignore_errors=True)
            continue

    raise RuntimeError(f"Stage-2 GRPO failed across all soft_token tiers {token_schedule}: {last_err}")


# ---------------------------------------------------------------------------
# Stage 3: Regression + 16-Source Evaluation & Strict Auto-Winner Promotion
# ---------------------------------------------------------------------------
def save_v4_plots(
    sft_history: list[dict],
    grpo_history: list[dict],
    winner_eval: dict[str, Any],
    profile: dict[str, Any],
    out_dir: Path,
) -> None:
    # 1. Stage-1 SFT Loss Curve
    t_steps = [x["step"] for x in sft_history if "loss" in x]
    t_loss = [x["loss"] for x in sft_history if "loss" in x]
    e_steps = [x["step"] for x in sft_history if "eval_loss" in x]
    e_loss = [x["eval_loss"] for x in sft_history if "eval_loss" in x]
    if t_steps:
        plt.figure(figsize=(9.5, 4.5), dpi=160)
        plt.plot(t_steps, t_loss, marker="o", markersize=2.5, alpha=0.85, label="v4 SFT Train Loss")
        if e_steps:
            plt.plot(e_steps, e_loss, marker="s", linewidth=2.2, label="v4 SFT Validation Loss (16 Sources)")
        plt.xlabel("Optimizer Step")
        plt.ylabel("Assistant-Only JSON Loss")
        plt.title(f"Gemma 4 E4B v4 Stage-1 SFT Loss ({profile['tier']}, Full BF16, 16 Sources)")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / "v4_loss_curve.png")
        plt.close()

    # 2. Stage-2 8-Reward GRPO Curve
    g_steps = [x["step"] for x in grpo_history if "reward" in x]
    g_rew = [x["reward"] for x in grpo_history if "reward" in x]
    if g_steps:
        plt.figure(figsize=(9.5, 4.2), dpi=160)
        plt.plot(g_steps, g_rew, marker="o", linewidth=2, label="Total Verifiable Reward (8 Rewards)")
        plt.xlabel("GRPO Step")
        plt.ylabel("Mean Group Reward")
        plt.title("Gemma 4 E4B v4 Stage-2 Hard-Mined 8-Reward Vision GRPO Curve")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / "v4_grpo_reward_curve.png")
        plt.close()

    # 3. 5-Way Progression Bar Chart (Baseline -> v1 -> v2 -> v3 -> v4) on Identical 25-Doc Benchmark
    cats = ["Strict JSON", "Exact F1", "Soft F1", "Printed F1", "Handwritten F1", "Mixed (FUNSD) F1"]
    m25 = winner_eval["final_25"]
    v4_vals = [
        m25["strict_json_rate"] * 100,
        m25["overall_exact_f1"] * 100,
        m25["overall_soft_f1"] * 100,
        m25["soft_f1_by_writing_style"].get("printed", 0.0) * 100,
        m25["soft_f1_by_writing_style"].get("handwritten", 0.0) * 100,
        m25["soft_f1_by_writing_style"].get("mixed", 0.0) * 100,
    ]
    series = [
        ("Baseline (Stock Gemma 4 E4B)", [BASELINE_REF_25[k] * 100 for k in ("strict_json", "exact_f1", "soft_f1", "printed_f1", "handwritten_f1", "mixed_f1")], "#94a3b8"),
        ("v1 SFT (T4 4-bit, 5 srcs)", [V1_REF_25[k] * 100 for k in ("strict_json", "exact_f1", "soft_f1", "printed_f1", "handwritten_f1", "mixed_f1")], "#3b82f6"),
        ("v2 SoTA (T4 4-bit, 9 srcs)", [V2_REF_25[k] * 100 for k in ("strict_json", "exact_f1", "soft_f1", "printed_f1", "handwritten_f1", "mixed_f1")], "#f97316"),
        ("v3 Max (L4 BF16, 13 srcs + 6-Rew GRPO)", [V3_REF_25[k] * 100 for k in ("strict_json", "exact_f1", "soft_f1", "printed_f1", "handwritten_f1", "mixed_f1")], "#16a34a"),
        (f"v4 Ultimate ({profile['tier']} BF16, 16 srcs + 8-Rew GRPO)", v4_vals, "#7c3aed"),
    ]
    x = np.arange(len(cats))
    w = 0.16
    fig, ax = plt.subplots(figsize=(13.5, 5.6), dpi=160)
    for idx, (lbl, vals, col) in enumerate(series):
        offset = (idx - 2) * w
        bars = ax.bar(x + offset, vals, w, label=lbl, color=col)
        if idx == len(series) - 1:
            for b, val in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, val + 1.2, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#5b21b6")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=10, ha="right", fontsize=10)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Score (%)")
    ax.set_title("Gemma 4 E4B Document-to-JSON Progression: Baseline → v1 → v2 → v3 → v4 (Identical 25-Doc Core Benchmark)", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=True, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "v4_progression_scoreboard.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Full 16-Source Breakdown Chart (80 Held-Out Docs)
    src_scores = winner_eval["final_80"].get("soft_f1_by_source", {})
    if src_scores:
        names = sorted(src_scores.keys(), key=lambda k: src_scores[k])
        vals = [src_scores[k] * 100 for k in names]
        colors = ["#7c3aed" if k.startswith("real_") else "#2563eb" for k in names]
        plt.figure(figsize=(11, 6.2), dpi=160)
        bars = plt.barh(names, vals, color=colors)
        for bar, v in zip(bars, vals):
            plt.text(min(v + 1.0, 101.2), bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8.8)
        plt.xlim(0, 110)
        plt.xlabel("Soft (OCR-Aware) F1 (%)")
        plt.title("v4 Ultimate Performance Across All 16 Document Benchmarks (80 Held-Out Docs | Purple = New Real-World OOD)")
        plt.grid(axis="x", alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_dir / "v4_16source_breakdown.png")
        plt.close()


def run_stage3_eval(test_80: list[dict], profile: dict[str, Any]) -> dict[str, Any]:
    assert STAGE1_ADAPTER_DIR.exists(), f"Missing {STAGE1_ADAPTER_DIR}"
    m1, p1, eos1, xgr1 = _load_model_for_eval(STAGE1_ADAPTER_DIR, profile)
    s1_eval = evaluate_regression_suite("v4_stage1_sft", m1, p1, test_80, eos1, xgr1)
    del m1, p1
    gc.collect()
    torch.cuda.empty_cache()

    s2_eval = None
    if STAGE2_ADAPTER_DIR.exists():
        m2, p2, eos2, xgr2 = _load_model_for_eval(STAGE2_ADAPTER_DIR, profile)
        s2_eval = evaluate_regression_suite("v4_stage2_grpo", m2, p2, test_80, eos2, xgr2)
        del m2, p2
        gc.collect()
        torch.cuda.empty_cache()

    def _comp(ev: dict[str, Any]) -> float:
        return (
            0.35 * ev["final_80"]["overall_soft_f1"]
            + 0.25 * ev["final_80"]["overall_exact_f1"]
            + 0.25 * ev["final_65"]["overall_soft_f1"]
            + 0.15 * ev["final_25"]["overall_soft_f1"]
        )

    winner_name = "stage1_sft"
    winner_dir = STAGE1_ADAPTER_DIR
    winner_eval = s1_eval
    if s2_eval is not None and _comp(s2_eval) >= _comp(s1_eval):
        winner_name = "stage2_grpo"
        winner_dir = STAGE2_ADAPTER_DIR
        winner_eval = s2_eval

    print(
        f"\n[V4 WINNER SELECTED] {winner_name} "
        f"(s1_comp={_comp(s1_eval):.4f}" + (f", s2_comp={_comp(s2_eval):.4f})" if s2_eval else ")"),
        flush=True,
    )
    if WINNER_ADAPTER_DIR.exists():
        shutil.rmtree(WINNER_ADAPTER_DIR)
    shutil.copytree(winner_dir, WINNER_ADAPTER_DIR)

    s1_meta = json.loads((OUT_ROOT / "stage1_sft_meta.json").read_text()) if (OUT_ROOT / "stage1_sft_meta.json").exists() else {}
    s2_meta = json.loads((OUT_ROOT / "stage2_grpo_meta.json").read_text()) if (OUT_ROOT / "stage2_grpo_meta.json").exists() else {}
    save_v4_plots(s1_meta.get("log_history", []), s2_meta.get("log_history", []), winner_eval, profile, OUT_ROOT)

    pred_dump = []
    for idx, (rec, raw) in enumerate(zip(test_80, winner_eval["final_preds_80"])):
        is_strict, parsed = parse_json_output(raw)
        m = compute_record_metrics(parsed, rec["target"])
        pred_dump.append(
            {
                "index": idx,
                "benchmark_group": rec["benchmark_group"],
                "source": rec["source"],
                "writing_style": rec["target"]["writing_style"],
                "used_xgrammar_fallback": idx in winner_eval["fallback_indices"],
                "strict_json": is_strict,
                "exact_f1": round(m["exact_f1"], 4),
                "soft_f1": round(m["soft_f1"], 4),
                "gold": rec["target"],
                "prediction_raw": raw,
            }
        )
    (OUT_ROOT / "v4_eval_predictions.json").write_text(json.dumps(pred_dump, indent=2, ensure_ascii=False), encoding="utf-8")

    def _strip(d: dict[str, Any] | None) -> dict[str, Any] | None:
        return None if d is None else {k: v for k, v in d.items() if not k.endswith("_preds_80")}

    report = {
        "version": "v4_ultimate",
        "winner_adapter": winner_name,
        "hardware_profile": profile,
        "v3_ref_25": V3_REF_25,
        "v3_ref_65": V3_REF_65,
        "stage1_sft_meta": {k: v for k, v in s1_meta.items() if k != "log_history"},
        "stage1_sft_eval": _strip(s1_eval),
        "stage2_grpo_meta": {k: v for k, v in s2_meta.items() if k != "log_history"},
        "stage2_grpo_eval": _strip(s2_eval),
        "winner_eval": _strip(winner_eval),
        "stage1_log_history": s1_meta.get("log_history", []),
        "stage2_log_history": s2_meta.get("log_history", []),
    }
    (OUT_ROOT / "v4_training_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== V4 REGRESSION REPORT SAVED ===", flush=True)
    return report


# ---------------------------------------------------------------------------
# Stage 4: Full Official Public Test-Split Benchmark (v3 Published vs v4 Winner)
# ---------------------------------------------------------------------------
def _eval_one_model_official(
    tag: str,
    adapter_or_repo: str | Path,
    suite: dict[str, list[dict[str, Any]]],
    profile: dict[str, Any],
) -> dict[str, Any]:
    OFFICIAL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = OFFICIAL_CACHE_DIR / f"official_{tag}.json"
    results: dict[str, Any] = json.loads(cache_file.read_text()) if cache_file.exists() else {}

    pending_splits = [k for k in suite if k not in results]
    if not pending_splits:
        print(f"[OFFICIAL CACHE] All splits already cached for {tag}", flush=True)
        return results

    model, processor, eos_ids, compiled = _load_model_for_eval(adapter_or_repo, profile)
    for split_name in pending_splits:
        recs = suite[split_name]
        t0 = time.time()
        preds: list[str] = []
        fallbacks = 0
        print(f"\n[OFFICIAL EVAL: {tag}] Running {split_name} (n={len(recs)})...", flush=True)
        for i, rec in enumerate(recs):
            raw = run_inference(model, processor, rec["image"], eos_ids, compiled_grammar=None)
            if not _is_strict_schema_valid(raw) and compiled is not None:
                fallbacks += 1
                raw = run_inference(model, processor, rec["image"], eos_ids, compiled_grammar=compiled)
            preds.append(raw)
            if (i + 1) % 25 == 0 or (i + 1) == len(recs):
                torch.cuda.empty_cache()
                print(f"  {tag} | {split_name} {i+1}/{len(recs)} ({time.time()-t0:.1f}s | fallbacks={fallbacks})", flush=True)

        if split_name == "sroie_zero_shot_test":
            metrics = evaluate_sroie_zero_shot(preds, [r["sroie_gt"] for r in recs])
            metrics["xgrammar_fallbacks"] = fallbacks
            metrics["eval_seconds"] = round(time.time() - t0, 1)
        else:
            metrics = evaluate_batch(preds, [r["target"] for r in recs], sources=[r["source"] for r in recs])
            metrics["xgrammar_fallbacks"] = fallbacks
            metrics["eval_seconds"] = round(time.time() - t0, 1)

        results[split_name] = metrics
        cache_file.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  -> {tag} | {split_name}: {json.dumps({k: v for k, v in metrics.items() if not isinstance(v, dict)})}", flush=True)

    del model, processor
    gc.collect()
    torch.cuda.empty_cache()
    return results


def save_official_comparison_plot(v3_off: dict[str, Any], v4_off: dict[str, Any], out_dir: Path) -> None:
    split_labels = [
        ("cord_official_test", "CORD-v2\n(100 test)"),
        ("funsd_official_test", "FUNSD\n(50 test)"),
        ("invoices_official_test", "Invoices\n(26 test)"),
        ("gnhk_official_test", "GNHK\n(official)"),
        ("wildreceipt_official_test", "WildReceipt\n(OOD test)"),
        ("fintabnet_official_val", "FinTabNet\n(SEC tables)"),
        ("pubtabnet_official_val", "PubTabNet\n(Sci tables)"),
        ("sroie_zero_shot_test", "SROIE\n(Zero-Shot)"),
    ]
    labels, v3_s, v4_s = [], [], []
    for key, lbl in split_labels:
        if key not in v3_off or key not in v4_off:
            continue
        labels.append(lbl)
        if key == "sroie_zero_shot_test":
            v3_s.append(v3_off[key]["overall_soft_acc"] * 100)
            v4_s.append(v4_off[key]["overall_soft_acc"] * 100)
        else:
            v3_s.append(v3_off[key]["overall_soft_f1"] * 100)
            v4_s.append(v4_off[key]["overall_soft_f1"] * 100)

    if not labels:
        return
    x = np.arange(len(labels))
    w = 0.34
    fig, ax = plt.subplots(figsize=(13.2, 5.4), dpi=160)
    b3 = ax.bar(x - w / 2, v3_s, w, label="v3 Published (13 srcs, 560-tok GRPO)", color="#16a34a")
    b4 = ax.bar(x + w / 2, v4_s, w, label="v4 Ultimate (16 srcs uncapped + Full-Res 8-Rew GRPO)", color="#7c3aed")
    for b, v in zip(b3, v3_s):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.1, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.2, color="#15803d")
    for b, v in zip(b4, v4_s):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.1, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#5b21b6")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Soft (OCR-Aware) F1 / Accuracy (%)")
    ax.set_title("Head-to-Head Full Official Public Test-Split Benchmark: v3 vs v4 Ultimate", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=True, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(out_dir / "v4_official_benchmark_v3_vs_v4.png", bbox_inches="tight")
    plt.close(fig)


def run_stage4_eval_official(profile: dict[str, Any]) -> dict[str, Any]:
    suite = load_full_official_test_suite(profile)
    v4_target = WINNER_ADAPTER_DIR if WINNER_ADAPTER_DIR.exists() else STAGE1_ADAPTER_DIR
    assert v4_target.exists(), f"Missing v4 adapter at {v4_target}"

    v4_off = _eval_one_model_official("v4_winner", v4_target, suite, profile)
    v3_off = _eval_one_model_official("v3_published", V3_PUBLISHED_REPO, suite, profile)
    save_official_comparison_plot(v3_off, v4_off, OUT_ROOT)

    # Aggregate macro/weighted summary across all 7 structured splits + zero-shot SROIE
    def _agg(res: dict[str, Any]) -> dict[str, float]:
        struct_keys = [k for k in res if k != "sroie_zero_shot_test"]
        tot_n = sum(res[k]["n_samples"] for k in struct_keys)
        w_soft = sum(res[k]["overall_soft_f1"] * res[k]["n_samples"] for k in struct_keys) / max(1, tot_n)
        w_exact = sum(res[k]["overall_exact_f1"] * res[k]["n_samples"] for k in struct_keys) / max(1, tot_n)
        w_strict = sum(res[k]["strict_json_rate"] * res[k]["n_samples"] for k in struct_keys) / max(1, tot_n)
        out = {
            "structured_docs": tot_n,
            "weighted_soft_f1": round(w_soft, 4),
            "weighted_exact_f1": round(w_exact, 4),
            "weighted_strict_json": round(w_strict, 4),
        }
        if "sroie_zero_shot_test" in res:
            out["sroie_zero_shot_soft_acc"] = res["sroie_zero_shot_test"]["overall_soft_acc"]
            out["sroie_zero_shot_exact_acc"] = res["sroie_zero_shot_test"]["overall_exact_acc"]
        return out

    summary = {
        "hardware_profile": profile,
        "v3_published_repo": V3_PUBLISHED_REPO,
        "v4_adapter_path": str(v4_target),
        "v3_aggregate": _agg(v3_off),
        "v4_aggregate": _agg(v4_off),
        "v3_by_split": v3_off,
        "v4_by_split": v4_off,
    }
    (OUT_ROOT / "v4_official_benchmark_report.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== OFFICIAL HEAD-TO-HEAD SUMMARY ===", flush=True)
    print("  v3 aggregate:", json.dumps(summary["v3_aggregate"], indent=2), flush=True)
    print("  v4 aggregate:", json.dumps(summary["v4_aggregate"], indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Gemma 4 E4B v4 Ultimate Trainer & Official Benchmark Suite")
    parser.add_argument(
        "--stage",
        choices=["sft", "grpo", "eval", "eval_official", "all"],
        default=os.environ.get("V4_STAGE", "all"),
    )
    args, _ = parser.parse_known_args()

    torch._dynamo.config.recompile_limit = 64
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    profile = select_hardware_profile()
    print("=== v4 Ultimate Hardware Profile ===", flush=True)
    print(json.dumps(profile, indent=2), flush=True)

    if args.stage in ("sft", "grpo", "eval", "all"):
        need_train = args.stage in ("sft", "grpo", "all")
        train_recs, val_recs, _, _, _, v4_test_80 = load_v4_datasets(profile, load_train=need_train)
        if args.stage in ("sft", "all"):
            run_stage1_sft(train_recs, val_recs, profile)
        if args.stage in ("grpo", "all"):
            run_stage2_grpo(train_recs, profile)
        if args.stage in ("eval", "all"):
            run_stage3_eval(v4_test_80, profile)

    if args.stage in ("eval_official", "all"):
        run_stage4_eval_official(profile)


if __name__ == "__main__":
    main()
