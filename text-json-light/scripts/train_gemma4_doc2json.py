#!/usr/bin/env python3
"""Colab Pro+ end-to-end training & evaluation script for Gemma 4 E4B Document-to-JSON.

Implements all fixes from the 3-round deep review:
- 5 balanced real printed + handwritten + mixed document datasets
- Unified 8-key JSON schema with visible form labels & shared line_items keys
- VRAM-adaptive bf16 16-bit LoRA (A100/H100) or 4-bit QLoRA (L4/T4)
- High-res vision token budget (`max_soft_tokens=1120` on A100/H100)
- Assistant-only JSON loss masking verified on batch 0 before training
- Best-checkpoint restoration by validation loss (`load_best_model_at_end=True`)
- 40-document held-out Before vs. After evaluation (exact F1 + soft OCR F1)
- Exports LoRA adapter, reports, predictions, and plots into `/content/gemma4_doc2json_output.tar.gz`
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
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

# Allow importing `doc2json_pipeline` whether run locally or inside a Colab IPython kernel
_candidates = ["/content"]
if "__file__" in globals():
    _candidates.append(str(Path(__file__).resolve().parent.parent / "src"))
for candidate in _candidates:
    if candidate not in sys.path and Path(candidate).exists():
        sys.path.insert(0, candidate)

from doc2json_pipeline import (
    EXTRACTION_INSTRUCTION,
    REQUIRED_TOP_LEVEL_KEYS,
    compose_iam_note_page,
    compute_record_metrics,
    evaluate_batch,
    has_extracted_content,
    normalize_cord_receipt,
    normalize_funsd_form,
    normalize_handwritten_form,
    normalize_iam_handwritten_note,
    normalize_printed_invoice,
    parse_json_output,
    prepare_image,
    to_gemma4_conversation,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODEL_ID = os.environ.get("GEMMA4_MODEL_ID", "unsloth/gemma-4-E4B-it")
SEED = int(os.environ.get("TRAIN_SEED", "3407"))
NUM_EPOCHS = float(os.environ.get("NUM_TRAIN_EPOCHS", "2.0"))
MAX_STEPS = int(os.environ.get("MAX_STEPS", "-1"))  # -1 = full NUM_EPOCHS
LEARNING_RATE = float(os.environ.get("LEARNING_RATE", "1.5e-4"))
LORA_R = int(os.environ.get("LORA_R", "16"))
LORA_ALPHA = int(os.environ.get("LORA_ALPHA", "32"))
MAX_SEQ_LENGTH = int(os.environ.get("MAX_SEQ_LENGTH", "3072"))

OUT_ROOT = Path(os.environ.get("OUTPUT_ROOT", "/content/run_artifacts"))
ADAPTER_DIR = OUT_ROOT / "gemma4_e4b_doc2json_lora"
TRAINER_DIR = Path("/content/trainer_checkpoints")
ARCHIVE_PATH = Path("/content/gemma4_doc2json_output.tar.gz")


def select_hardware_profile() -> dict[str, Any]:
    assert torch.cuda.is_available(), "CUDA GPU is required for training!"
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
            "max_json_chars": 3400,
            "batch_size": 2,
            "grad_accum": 4,
            "train_per_source": 150,
            "val_per_source": 12,
            "test_per_source": 8,
            "default_max_steps": -1,
        }
    elif vram_gb >= 36.0:
        profile = {
            "tier": "A100-40GB",
            "load_in_4bit": False,
            "max_soft_tokens": 1120,
            "max_image_side": 1280,
            "max_seq_length": 3072,
            "max_json_chars": 3400,
            "batch_size": 1,
            "grad_accum": 8,
            "train_per_source": 150,
            "val_per_source": 12,
            "test_per_source": 8,
            "default_max_steps": -1,
        }
    elif vram_gb >= 20.0:
        profile = {
            "tier": "L4-24GB",
            "load_in_4bit": True,
            "max_soft_tokens": 560,
            "max_image_side": 1024,
            "max_seq_length": 2560,
            "max_json_chars": 2800,
            "batch_size": 1,
            "grad_accum": 8,
            "train_per_source": 120,
            "val_per_source": 8,
            "test_per_source": 6,
            "default_max_steps": 140,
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
            "train_per_source": 85,
            "val_per_source": 4,
            "test_per_source": 5,
            "default_max_steps": 120,
        }

    profile.update(
        {
            "gpu_name": gpu_name,
            "vram_gb": round(vram_gb, 2),
            "bf16_supported": bf16_ok,
        }
    )
    return profile


def _estimate_json_ok(target: dict[str, Any], max_chars: int = 3400) -> bool:
    """Guard against extreme outlier documents that could exceed MAX_SEQ_LENGTH."""
    return len(json.dumps(target, ensure_ascii=False)) <= max_chars


def build_iam_composed_notes(
    hf_split: Any,
    n_pages: int,
    max_side: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Compose 3-5 consecutive IAM-line rows into realistic multi-line handwritten pages."""
    rng = random.Random(seed)
    records: list[dict[str, Any]] = []
    idx = 0
    total = len(hf_split)
    while len(records) < n_pages and idx + 3 <= total:
        n_lines = rng.choice([3, 4, 4, 5])
        end = min(idx + n_lines, total)
        chunk = [hf_split[i] for i in range(idx, end)]
        idx = end
        lines_txt = [row["text"] for row in chunk]
        target = normalize_iam_handwritten_note(lines_txt)
        if not has_extracted_content(target):
            continue
        ruled = (len(records) % 2 == 1)
        page_img = compose_iam_note_page(
            [row["image"] for row in chunk],
            target_width=min(1024, max_side),
            ruled=ruled,
        )
        page_img = prepare_image(page_img, max_side=max_side)
        records.append(
            {
                "image": page_img,
                "target": target,
                "source": "iam_handwritten_note",
            }
        )
    return records


def load_all_datasets(profile: dict[str, Any]) -> tuple[list[dict], list[dict], list[dict]]:
    from datasets import load_dataset

    max_image_side = profile["max_image_side"]
    max_json_chars = profile["max_json_chars"]
    n_tr = profile["train_per_source"]
    n_val = profile["val_per_source"]
    n_test = profile["test_per_source"]

    print("\n=== Loading 5 Complementary Printed + Handwritten Datasets ===", flush=True)

    # 1. Printed Invoices
    print("[1/5] katanaml-org/invoices-donut-data-v1 (printed invoices)...", flush=True)
    ds_inv_train = load_dataset("katanaml-org/invoices-donut-data-v1", split="train")
    ds_inv_val = load_dataset("katanaml-org/invoices-donut-data-v1", split="validation")
    ds_inv_test = load_dataset("katanaml-org/invoices-donut-data-v1", split="test")

    # 2. Real Photographed Printed Receipts
    print("[2/5] naver-clova-ix/cord-v2 (real photographed receipts)...", flush=True)
    ds_cord_train = load_dataset("naver-clova-ix/cord-v2", split="train")
    ds_cord_val = load_dataset("naver-clova-ix/cord-v2", split="validation")
    ds_cord_test = load_dataset("naver-clova-ix/cord-v2", split="test")

    # 3. Handwritten Filled Forms (9 form types)
    print("[3/5] hyperbots-inc/synthetic-handwritten-forms (handwritten forms)...", flush=True)
    ds_hw_all = load_dataset("hyperbots-inc/synthetic-handwritten-forms", split="test")

    # 4. Real Human Cursive Handwritten Notes (writer-disjoint splits!)
    print("[4/5] Teklia/IAM-line (real human cursive handwriting)...", flush=True)
    ds_iam_train = load_dataset("Teklia/IAM-line", split="train")
    ds_iam_val = load_dataset("Teklia/IAM-line", split="validation")
    ds_iam_test = load_dataset("Teklia/IAM-line", split="test")

    # 5. Real Scanned Mixed Business/Lab Forms
    print("[5/5] davidle7/funsd-json (real scanned mixed forms)...", flush=True)
    ds_funsd_train = load_dataset("davidle7/funsd-json", split="train")
    ds_funsd_test = load_dataset("davidle7/funsd-json", split="test")

    def _convert(hf_split, normalizer, source_name, max_count, shuffle_seed):
        indices = list(range(len(hf_split)))
        if shuffle_seed is not None:
            random.Random(shuffle_seed).shuffle(indices)
        out = []
        skipped_long = 0
        for i in indices:
            row = hf_split[i]
            target = normalizer(row)
            if not has_extracted_content(target):
                continue
            if not _estimate_json_ok(target, max_chars=max_json_chars):
                skipped_long += 1
                continue
            img = prepare_image(row["image"], max_side=max_image_side)
            out.append({"image": img, "target": target, "source": source_name})
            if max_count is not None and len(out) >= max_count:
                break
        if skipped_long:
            print(f"  [{source_name}] filtered {skipped_long} extreme-length rows", flush=True)
        return out

    inv_train = _convert(ds_inv_train, normalize_printed_invoice, "printed_invoice", n_tr, SEED)
    inv_val = _convert(ds_inv_val, normalize_printed_invoice, "printed_invoice", n_val, SEED)
    inv_test = _convert(ds_inv_test, normalize_printed_invoice, "printed_invoice", n_test, SEED)

    cord_train = _convert(ds_cord_train, normalize_cord_receipt, "printed_receipt", n_tr, SEED)
    cord_val = _convert(ds_cord_val, normalize_cord_receipt, "printed_receipt", n_val, SEED)
    cord_test = _convert(ds_cord_test, normalize_cord_receipt, "printed_receipt", n_test, SEED)

    # Stratified split across all 9 doc_types in `synthetic-handwritten-forms`
    hw_by_type: dict[str, list[dict]] = defaultdict(list)
    for row in ds_hw_all:
        target = normalize_handwritten_form(row)
        if not has_extracted_content(target) or not _estimate_json_ok(target, max_chars=max_json_chars):
            continue
        img = prepare_image(row["image"], max_side=max_image_side)
        hw_by_type[target["document_type"]].append(
            {"image": img, "target": target, "source": "handwritten_form"}
        )

    hw_train, hw_val, hw_test = [], [], []
    for doc_type in sorted(hw_by_type.keys()):
        group = hw_by_type[doc_type]
        random.Random(SEED).shuffle(group)
        if len(group) >= 4:
            hw_test.append(group[0])
            hw_val.append(group[1])
            hw_train.extend(group[2:])
        else:
            hw_train.extend(group)
    hw_val = hw_val[: max(n_val, 5)]
    hw_test = hw_test[:n_test]

    iam_train = build_iam_composed_notes(ds_iam_train, n_tr, max_image_side, SEED)
    iam_val = build_iam_composed_notes(ds_iam_val, n_val, max_image_side, SEED + 1)
    iam_test = build_iam_composed_notes(ds_iam_test, n_test, max_image_side, SEED + 2)

    funsd_tr_pool = _convert(
        ds_funsd_train, normalize_funsd_form, "mixed_scanned_form", min(145, n_tr + n_val), SEED
    )
    funsd_val = funsd_tr_pool[:n_val]
    funsd_train = funsd_tr_pool[n_val:]
    funsd_test = _convert(ds_funsd_test, normalize_funsd_form, "mixed_scanned_form", n_test, SEED)

    train_recs = inv_train + cord_train + hw_train + iam_train + funsd_train
    val_recs = inv_val + cord_val + hw_val + iam_val + funsd_val
    test_recs = inv_test + cord_test + hw_test + iam_test + funsd_test

    random.Random(SEED).shuffle(train_recs)
    random.Random(SEED).shuffle(val_recs)

    print(
        f"\nDataset summary:"
        f"\n  Train ({len(train_recs)}): inv={len(inv_train)}, cord={len(cord_train)}, "
        f"hw_form={len(hw_train)}, iam_note={len(iam_train)}, funsd={len(funsd_train)}"
        f"\n  Val   ({len(val_recs)}): inv={len(inv_val)}, cord={len(cord_val)}, "
        f"hw_form={len(hw_val)}, iam_note={len(iam_val)}, funsd={len(funsd_val)}"
        f"\n  Test  ({len(test_recs)}): inv={len(inv_test)}, cord={len(cord_test)}, "
        f"hw_form={len(hw_test)}, iam_note={len(iam_test)}, funsd={len(funsd_test)}",
        flush=True,
    )
    return train_recs, val_recs, test_recs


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

    prompt_len = inputs["input_ids"].shape[1]
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=eos_ids if eos_ids else None,
            use_cache=True,
        )
    gen_ids = outputs[0][prompt_len:]
    return processor.decode(gen_ids, skip_special_tokens=True).strip()


def save_plots(
    history: list[dict[str, Any]],
    baseline_metrics: dict[str, Any],
    finetuned_metrics: dict[str, Any],
    out_dir: Path,
) -> None:
    # 1. Loss curve
    train_steps = [x["step"] for x in history if "loss" in x]
    train_losses = [x["loss"] for x in history if "loss" in x]
    eval_steps = [x["step"] for x in history if "eval_loss" in x]
    eval_losses = [x["eval_loss"] for x in history if "eval_loss" in x]

    plt.figure(figsize=(9, 4.5), dpi=150)
    plt.plot(train_steps, train_losses, marker="o", markersize=4, label="Train Loss")
    if eval_steps:
        plt.plot(eval_steps, eval_losses, marker="s", linewidth=2.2, label="Validation Loss")
    plt.xlabel("Optimizer Step")
    plt.ylabel("Cross-Entropy Loss (Assistant JSON Only)")
    plt.title("Gemma 4 E4B Printed + Handwritten Document-to-JSON Loss Curve")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "loss_curve.png")
    plt.close()

    # 2. Before vs After scoreboard chart
    labels = [
        "Strict JSON",
        "Schema OK",
        "Style Acc",
        "Overall Soft F1",
        "Printed F1",
        "Handwritten F1",
        "Mixed Scan F1",
    ]
    b_vals = [
        baseline_metrics["strict_json_rate"] * 100,
        baseline_metrics["schema_adherence_rate"] * 100,
        baseline_metrics["writing_style_accuracy"] * 100,
        baseline_metrics["overall_soft_f1"] * 100,
        baseline_metrics["soft_f1_by_writing_style"].get("printed", 0.0) * 100,
        baseline_metrics["soft_f1_by_writing_style"].get("handwritten", 0.0) * 100,
        baseline_metrics["soft_f1_by_writing_style"].get("mixed", 0.0) * 100,
    ]
    a_vals = [
        finetuned_metrics["strict_json_rate"] * 100,
        finetuned_metrics["schema_adherence_rate"] * 100,
        finetuned_metrics["writing_style_accuracy"] * 100,
        finetuned_metrics["overall_soft_f1"] * 100,
        finetuned_metrics["soft_f1_by_writing_style"].get("printed", 0.0) * 100,
        finetuned_metrics["soft_f1_by_writing_style"].get("handwritten", 0.0) * 100,
        finetuned_metrics["soft_f1_by_writing_style"].get("mixed", 0.0) * 100,
    ]

    x = list(range(len(labels)))
    width = 0.36
    plt.figure(figsize=(11, 5), dpi=150)
    plt.bar([i - width / 2 for i in x], b_vals, width, label="Baseline (Stock Gemma 4 E4B)")
    plt.bar([i + width / 2 for i in x], a_vals, width, label="Fine-Tuned Specialist")
    plt.xticks(x, labels, rotation=18, ha="right")
    plt.ylabel("Score (%)")
    plt.ylim(0, 108)
    plt.title("Gemma 4 E4B Document-to-JSON: Before vs. After Fine-Tuning (40 Held-Out Docs)")
    plt.grid(axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "scoreboard.png")
    plt.close()


def main() -> None:
    t0 = time.time()
    torch._dynamo.config.recompile_limit = 64

    if OUT_ROOT.exists():
        shutil.rmtree(OUT_ROOT)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    profile = select_hardware_profile()
    print("=== Hardware Profile ===", flush=True)
    print(json.dumps(profile, indent=2), flush=True)

    # 1. Load datasets
    max_seq_len = int(os.environ.get("MAX_SEQ_LENGTH", str(profile["max_seq_length"])))
    effective_max_steps = MAX_STEPS if MAX_STEPS > 0 else profile["default_max_steps"]
    train_recs, val_recs, test_recs = load_all_datasets(profile)

    # 2. Load Gemma 4 E4B Vision model
    from unsloth import FastVisionModel, get_chat_template
    from unsloth.trainer import UnslothVisionDataCollator
    from trl import SFTConfig, SFTTrainer

    print(
        f"\n=== Loading {MODEL_ID} (load_in_4bit={profile['load_in_4bit']}, "
        f"max_soft_tokens={profile['max_soft_tokens']}, max_seq_length={max_seq_len}) ===",
        flush=True,
    )
    model, processor = FastVisionModel.from_pretrained(
        MODEL_ID,
        max_seq_length=max_seq_len,
        load_in_4bit=profile["load_in_4bit"],
        load_in_16bit=not profile["load_in_4bit"],
        use_gradient_checkpointing="unsloth",
    )
    processor = get_chat_template(processor, "gemma-4")
    if hasattr(processor, "image_processor") and hasattr(
        processor.image_processor, "max_soft_tokens"
    ):
        processor.image_processor.max_soft_tokens = profile["max_soft_tokens"]

    # 3. Attach LoRA adapters (both Vision + Language layers)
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
        use_rslora=False,
        loftq_config=None,
        target_modules="all-linear",
    )
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(
        f"LoRA attached: {trainable:,} / {total:,} trainable params ({100 * trainable / total:.2f}%)",
        flush=True,
    )

    # Convert to Gemma 4 conversation dicts
    train_dataset = [to_gemma4_conversation(r["image"], r["target"]) for r in train_recs]
    val_dataset = [to_gemma4_conversation(r["image"], r["target"]) for r in val_recs]

    # 4. Build & VERIFY assistant-only loss masking collator BEFORE spending GPU compute!
    collator = UnslothVisionDataCollator(
        model,
        processor,
        max_seq_length=max_seq_len,
        resize="max",
        train_on_responses_only=True,
        instruction_part="<|turn>user\n",
        response_part="<|turn>model\n",
        chat_template_kwargs={"enable_thinking": False},
    )

    probe = collator([train_dataset[0]])
    lbl = probe["labels"][0]
    total_toks = int(lbl.numel())
    sup_toks = int((lbl != -100).sum().item())
    masked_toks = total_toks - sup_toks
    assert sup_toks > 20, f"Loss masking error: only {sup_toks} supervised tokens!"
    assert masked_toks > 50, f"Loss masking error: prompt not masked ({masked_toks} masked)!"
    assert total_toks < max_seq_len, f"Sample 0 hit max_seq_length ({total_toks})!"
    sup_preview = processor.tokenizer.decode(lbl[lbl != -100][:60], skip_special_tokens=False)
    print(
        f"\n[COLLATOR VERIFIED] total={total_toks} toks | masked_prompt+image={masked_toks} | "
        f"supervised_json={sup_toks}\n  Supervised start preview: {sup_preview!r}",
        flush=True,
    )
    del probe
    torch.cuda.empty_cache()

    # 5. Baseline evaluation (adapter disabled -> exact unmodified base Gemma 4 E4B)
    eos_ids = get_eos_token_ids(processor)
    print(f"\n=== Baseline Evaluation on {len(test_recs)} Held-Out Docs (eos_ids={eos_ids}) ===", flush=True)
    FastVisionModel.for_inference(model)

    gold_targets = [r["target"] for r in test_recs]
    test_sources = [r["source"] for r in test_recs]
    baseline_preds: list[str] = []
    t_eval0 = time.time()
    with model.disable_adapter():
        for i, rec in enumerate(test_recs):
            pred = run_inference(model, processor, rec["image"], eos_ids)
            baseline_preds.append(pred)
            if (i + 1) % 8 == 0 or (i + 1) == len(test_recs):
                print(f"  Baseline eval {i+1}/{len(test_recs)} ({time.time()-t_eval0:.1f}s)", flush=True)

    baseline_metrics = evaluate_batch(baseline_preds, gold_targets, sources=test_sources)
    print("\n--- BASELINE METRICS ---", flush=True)
    print(json.dumps(baseline_metrics, indent=2), flush=True)

    gc.collect()
    torch.cuda.empty_cache()

    # 6. Fine-tuning with TRL SFTTrainer
    print("\n=== Starting Fine-Tuning (TRL SFTTrainer) ===", flush=True)
    FastVisionModel.for_training(model)

    eff_bs = profile["batch_size"] * profile["grad_accum"]
    est_steps = effective_max_steps if effective_max_steps > 0 else max(1, int((len(train_dataset) * NUM_EPOCHS) / eff_bs))
    eval_every = max(20, min(40, est_steps // 3))
    warmup_steps = max(5, min(15, est_steps // 12))

    sft_kwargs: dict[str, Any] = dict(
        per_device_train_batch_size=profile["batch_size"],
        gradient_accumulation_steps=profile["grad_accum"],
        per_device_eval_batch_size=1,
        eval_accumulation_steps=1,
        prediction_loss_only=True,
        max_grad_norm=0.3,
        warmup_steps=warmup_steps,
        learning_rate=LEARNING_RATE,
        bf16=profile["bf16_supported"],
        fp16=not profile["bf16_supported"],
        bf16_full_eval=profile["bf16_supported"],
        fp16_full_eval=not profile["bf16_supported"],
        logging_steps=5,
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
        output_dir=str(TRAINER_DIR),
        report_to="none",
        remove_unused_columns=False,
        dataset_text_field="",
        dataset_kwargs={"skip_prepare_dataset": True},
        max_length=max_seq_len,
    )
    if effective_max_steps > 0:
        sft_kwargs["max_steps"] = effective_max_steps
    else:
        sft_kwargs["num_train_epochs"] = NUM_EPOCHS

    trainer = SFTTrainer(
        model=model,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=processor.tokenizer,
        data_collator=collator,
        args=SFTConfig(**sft_kwargs),
    )

    trainer_stats = trainer.train()
    peak_vram_gb = round(torch.cuda.max_memory_reserved() / (1024**3), 2)
    train_minutes = round(trainer_stats.metrics["train_runtime"] / 60.0, 2)
    print(
        f"\nTraining finished in {train_minutes} min | Peak VRAM: {peak_vram_gb} GB / {profile['vram_gb']} GB",
        flush=True,
    )
    if trainer.state.best_model_checkpoint and trainer.state.best_metric is not None:
        print(
            f"Best checkpoint restored: {trainer.state.best_model_checkpoint} "
            f"(best eval_loss={trainer.state.best_metric:.4f})",
            flush=True,
        )

    gc.collect()
    torch.cuda.empty_cache()

    # 7. Post-Training Evaluation on exact same 40 held-out test documents
    print(f"\n=== Fine-Tuned Evaluation on {len(test_recs)} Held-Out Docs ===", flush=True)
    FastVisionModel.for_inference(model)
    finetuned_preds: list[str] = []
    t_eval1 = time.time()
    for i, rec in enumerate(test_recs):
        pred = run_inference(model, processor, rec["image"], eos_ids)
        finetuned_preds.append(pred)
        if (i + 1) % 8 == 0 or (i + 1) == len(test_recs):
            print(f"  Fine-tuned eval {i+1}/{len(test_recs)} ({time.time()-t_eval1:.1f}s)", flush=True)

    finetuned_metrics = evaluate_batch(finetuned_preds, gold_targets, sources=test_sources)
    print("\n--- FINE-TUNED METRICS ---", flush=True)
    print(json.dumps(finetuned_metrics, indent=2), flush=True)

    # 8. Save LoRA adapter, processor, reports, predictions, and plots
    print(f"\n=== Saving Model Output & Artifacts to {OUT_ROOT} ===", flush=True)
    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ADAPTER_DIR))
    processor.save_pretrained(str(ADAPTER_DIR))

    save_plots(trainer.state.log_history, baseline_metrics, finetuned_metrics, OUT_ROOT)

    detailed_eval = []
    for idx, (rec, b_raw, f_raw) in enumerate(zip(test_recs, baseline_preds, finetuned_preds)):
        b_strict, b_obj = parse_json_output(b_raw)
        f_strict, f_obj = parse_json_output(f_raw)
        b_m = compute_record_metrics(b_obj, rec["target"])
        f_m = compute_record_metrics(f_obj, rec["target"])
        detailed_eval.append(
            {
                "index": idx,
                "source": rec["source"],
                "writing_style": rec["target"]["writing_style"],
                "document_type": rec["target"]["document_type"],
                "baseline_strict_json": b_strict,
                "finetuned_strict_json": f_strict,
                "baseline_exact_f1": round(b_m["exact_f1"], 4),
                "finetuned_exact_f1": round(f_m["exact_f1"], 4),
                "baseline_soft_f1": round(b_m["soft_f1"], 4),
                "finetuned_soft_f1": round(f_m["soft_f1"], 4),
                "gold": rec["target"],
                "baseline_raw": b_raw,
                "finetuned_raw": f_raw,
            }
        )

    report = {
        "model_id": MODEL_ID,
        "hardware_profile": profile,
        "hyperparameters": {
            "num_epochs": NUM_EPOCHS,
            "max_steps": effective_max_steps,
            "learning_rate": LEARNING_RATE,
            "lora_r": LORA_R,
            "lora_alpha": LORA_ALPHA,
            "max_seq_length": max_seq_len,
            "effective_batch_size": eff_bs,
            "trainable_params": trainable,
            "total_params": total,
        },
        "dataset_counts": {
            "train": len(train_recs),
            "val": len(val_recs),
            "test": len(test_recs),
        },
        "collator_check": {
            "sample0_total_tokens": total_toks,
            "sample0_masked_tokens": masked_toks,
            "sample0_supervised_tokens": sup_toks,
            "supervised_preview": sup_preview,
        },
        "training_summary": {
            "train_runtime_minutes": train_minutes,
            "peak_vram_gb": peak_vram_gb,
            "best_checkpoint": trainer.state.best_model_checkpoint,
            "best_eval_loss": trainer.state.best_metric,
            "total_wall_minutes": round((time.time() - t0) / 60.0, 2),
        },
        "log_history": trainer.state.log_history,
        "baseline_metrics": baseline_metrics,
        "finetuned_metrics": finetuned_metrics,
    }

    (OUT_ROOT / "training_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (OUT_ROOT / "eval_predictions.json").write_text(
        json.dumps(detailed_eval, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    with tarfile.open(ARCHIVE_PATH, "w:gz") as tar:
        tar.add(OUT_ROOT, arcname="gemma4_doc2json_output")

    archive_mb = ARCHIVE_PATH.stat().st_size / (1024 * 1024)
    print(f"\nDONE! Saved complete bundle -> {ARCHIVE_PATH} ({archive_mb:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
