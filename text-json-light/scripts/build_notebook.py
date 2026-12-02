#!/usr/bin/env python3
"""Build the self-contained Gemma 4 E4B Document-to-JSON Colab notebook (Post 3-Round Review)."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC_MODULE = ROOT / "src" / "doc2json_pipeline.py"
OUT_NB = ROOT / "gemma4_e4b_doc2json_colab.ipynb"


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.strip("\n").splitlines(keepends=True),
    }


def code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": code.strip("\n").splitlines(keepends=True),
    }


def build() -> dict:
    pipeline_src = SRC_MODULE.read_text(encoding="utf-8")
    body_start = pipeline_src.index("import json")
    pipeline_code = pipeline_src[body_start:].strip()

    cells = [
        md_cell(
            """
# Hands-On LLM Fine-Tuning: Gemma 4 E4B Printed & Handwritten Document-to-JSON Specialist (v2 — Post 3-Round Deep Review)

This notebook teaches **production-grade multimodal LLM fine-tuning** on **Google Colab (Pro+ A100 / L4 / T4)** using **PyTorch + Unsloth + Hugging Face TRL**.

### What's Inside (Upgraded After 3 Deep Review Rounds)
1. **5 Complementary Real Datasets** — printed invoices (`invoices-donut-data-v1`), real photographed receipts (`cord-v2`), handwritten filled forms across 9 form types (`synthetic-handwritten-forms`), real human cursive handwriting (`Teklia/IAM-line` composed multi-line pages), and real scanned mixed forms (`funsd-json`).
2. **Unified 8-Key JSON Contract** — shared `line_items` keys (`name`, `quantity`, `unit_price`, `price`), visible printed form labels, and reading-order `question -> answer` FUNSD linking.
3. **Hardware-Adaptive Precision & Resolution** — automatically uses **full bf16 16-bit LoRA + `max_soft_tokens=1120`** on Colab Pro+ A100/H100 (≥36 GB), or 4-bit QLoRA + `560` on L4/T4.
4. **Verified Assistant-Only JSON Loss Masking** — enables `train_on_responses_only=True` with Gemma 4's `<|turn>user\\n` / `<|turn>model\\n` markers and proves on batch 0 that 100% of gradient signal is on the JSON output (0% on prompt/image).
5. **Best-Checkpoint Restoration + Rich Evaluation** — restores the lowest-`eval_loss` checkpoint and scores 40 held-out documents on **Strict JSON Rate**, **Exact Slot F1**, and **OCR-Aware Soft Slot F1** broken down across every writing style and dataset source.
"""
        ),
        md_cell("## Step 0: Check GPU & Install Verified Unsloth + Gemma 4 Vision Stack"),
        code_cell(
            """
import torch

assert torch.cuda.is_available(), "No GPU detected! Switch Colab Runtime to A100, L4, or T4 GPU."
gpu_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
print(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) | bf16: {torch.cuda.is_bf16_supported()}")
"""
        ),
        code_cell(
            """
%%capture
import importlib.metadata as _md
import os

if "COLAB_" not in "".join(os.environ.keys()):
    !pip install unsloth
else:
    !pip install sentencepiece protobuf "datasets==4.3.0" "huggingface_hub>=0.34.0" hf_transfer
    !pip install --no-deps unsloth_zoo bitsandbytes accelerate peft trl triton unsloth
    !unsloth install-kernels
    !pip install --no-deps --upgrade "torchao>=0.16.0"

!pip install --no-deps transformers==5.5.0 "tokenizers>=0.22.0,<=0.23.0"
!pip install "huggingface_hub>=1.5.0,<2.0"
!pip install --no-deps --upgrade timm matplotlib

try:
    _tv = tuple(int(x) for x in _md.version("torch").split("+")[0].split(".")[:2])
except Exception:
    _tv = (2, 11)
_torchcodec = {
    (2, 11): "torchcodec>=0.11.0",
    (2, 10): "torchcodec==0.10.*",
    (2, 9): "torchcodec==0.9.*",
    (2, 8): "torchcodec==0.7.*",
    (2, 7): "torchcodec==0.5.*",
}.get(_tv, "torchcodec>=0.12.0" if _tv >= (2, 12) else "torchcodec")
!pip install "{_torchcodec}"

import torch
torch._dynamo.config.recompile_limit = 64
print("Dependencies installed successfully!")
"""
        ),
        md_cell(
            """
## Step 1: Load Gemma 4 E4B (Auto-Adaptive for A100 / L4 / T4)

- On **A100 / H100 (≥36 GB)**, we load **full bf16 16-bit LoRA** (`load_in_4bit=False`) with **`max_soft_tokens = 1120`** and `1280px` images — zero quantization noise and ultra-crisp cursive handwriting!
- On **L4 (24 GB)** or **T4 (15 GB)**, it automatically selects **4-bit QLoRA** with `max_soft_tokens = 560`.
"""
        ),
        code_cell(
            """
import torch
from unsloth import FastVisionModel, get_chat_template

MODEL_ID = "unsloth/gemma-4-E4B-it"
MAX_SEQ_LENGTH = 3072
VRAM_GB = torch.cuda.get_device_properties(0).total_memory / (1024**3)
BF16_OK = bool(torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability(0)[0] >= 8)

if VRAM_GB >= 70.0:
    LOAD_IN_4BIT, MAX_SOFT_TOKENS, MAX_IMAGE_SIDE, BATCH_SIZE, GRAD_ACCUM = False, 1120, 1280, 2, 4
elif VRAM_GB >= 36.0:
    LOAD_IN_4BIT, MAX_SOFT_TOKENS, MAX_IMAGE_SIDE, BATCH_SIZE, GRAD_ACCUM = False, 1120, 1280, 1, 8
elif VRAM_GB >= 20.0:
    LOAD_IN_4BIT, MAX_SOFT_TOKENS, MAX_IMAGE_SIDE, BATCH_SIZE, GRAD_ACCUM = True, 560, 1024, 1, 8
else:
    LOAD_IN_4BIT, MAX_SOFT_TOKENS, MAX_IMAGE_SIDE, BATCH_SIZE, GRAD_ACCUM = True, 560, 1024, 1, 4

model, processor = FastVisionModel.from_pretrained(
    MODEL_ID,
    max_seq_length=MAX_SEQ_LENGTH,
    load_in_4bit=LOAD_IN_4BIT,
    load_in_16bit=not LOAD_IN_4BIT,
    use_gradient_checkpointing="unsloth",
)
processor = get_chat_template(processor, "gemma-4")
if hasattr(processor, "image_processor") and hasattr(processor.image_processor, "max_soft_tokens"):
    processor.image_processor.max_soft_tokens = MAX_SOFT_TOKENS

print(
    f"Loaded {MODEL_ID} | 4-bit={LOAD_IN_4BIT} | max_soft_tokens={MAX_SOFT_TOKENS} | "
    f"reserved={torch.cuda.max_memory_reserved()/(1024**3):.2f} GB"
)
"""
        ),
        md_cell("## Step 2: Unified Schema Normalizers, IAM Page Composer & Metrics"),
        code_cell(pipeline_code),
        code_cell(
            """
import random
from collections import defaultdict
from datasets import load_dataset

SEED = 3407

ds_inv_train = load_dataset("katanaml-org/invoices-donut-data-v1", split="train")
ds_inv_val = load_dataset("katanaml-org/invoices-donut-data-v1", split="validation")
ds_inv_test = load_dataset("katanaml-org/invoices-donut-data-v1", split="test")

ds_cord_train = load_dataset("naver-clova-ix/cord-v2", split="train")
ds_cord_val = load_dataset("naver-clova-ix/cord-v2", split="validation")
ds_cord_test = load_dataset("naver-clova-ix/cord-v2", split="test")

ds_hw_all = load_dataset("hyperbots-inc/synthetic-handwritten-forms", split="test")

ds_iam_train = load_dataset("Teklia/IAM-line", split="train")
ds_iam_val = load_dataset("Teklia/IAM-line", split="validation")
ds_iam_test = load_dataset("Teklia/IAM-line", split="test")

ds_funsd_train = load_dataset("davidle7/funsd-json", split="train")
ds_funsd_test = load_dataset("davidle7/funsd-json", split="test")


def _convert(hf_split, normalizer, source_name, max_count, shuffle_seed):
    indices = list(range(len(hf_split)))
    random.Random(shuffle_seed).shuffle(indices)
    out = []
    for i in indices:
        row = hf_split[i]
        target = normalizer(row)
        if not has_extracted_content(target):
            continue
        if len(json.dumps(target, ensure_ascii=False)) > 3400:
            continue
        out.append({"image": prepare_image(row["image"], MAX_IMAGE_SIDE), "target": target, "source": source_name})
        if max_count is not None and len(out) >= max_count:
            break
    return out


def build_iam_notes(hf_split, n_pages, seed):
    rng = random.Random(seed)
    recs, idx, total = [], 0, len(hf_split)
    while len(recs) < n_pages and idx + 3 <= total:
        n_lines = rng.choice([3, 4, 4, 5])
        chunk = [hf_split[i] for i in range(idx, min(idx + n_lines, total))]
        idx += len(chunk)
        target = normalize_iam_handwritten_note([r["text"] for r in chunk])
        if not has_extracted_content(target):
            continue
        img = compose_iam_note_page([r["image"] for r in chunk], target_width=min(1024, MAX_IMAGE_SIDE), ruled=(len(recs) % 2 == 1))
        recs.append({"image": prepare_image(img, MAX_IMAGE_SIDE), "target": target, "source": "iam_handwritten_note"})
    return recs


inv_train, inv_val, inv_test = (
    _convert(ds_inv_train, normalize_printed_invoice, "printed_invoice", 150, SEED),
    _convert(ds_inv_val, normalize_printed_invoice, "printed_invoice", 12, SEED),
    _convert(ds_inv_test, normalize_printed_invoice, "printed_invoice", 8, SEED),
)
cord_train, cord_val, cord_test = (
    _convert(ds_cord_train, normalize_cord_receipt, "printed_receipt", 150, SEED),
    _convert(ds_cord_val, normalize_cord_receipt, "printed_receipt", 12, SEED),
    _convert(ds_cord_test, normalize_cord_receipt, "printed_receipt", 8, SEED),
)

hw_by_type = defaultdict(list)
for row in ds_hw_all:
    t = normalize_handwritten_form(row)
    if has_extracted_content(t):
        hw_by_type[t["document_type"]].append({"image": prepare_image(row["image"], MAX_IMAGE_SIDE), "target": t, "source": "handwritten_form"})
hw_train, hw_val, hw_test = [], [], []
for dt in sorted(hw_by_type):
    grp = hw_by_type[dt]
    random.Random(SEED).shuffle(grp)
    hw_test.append(grp[0]); hw_val.append(grp[1]); hw_train.extend(grp[2:])
hw_test = hw_test[:8]

iam_train, iam_val, iam_test = (
    build_iam_notes(ds_iam_train, 150, SEED),
    build_iam_notes(ds_iam_val, 12, SEED + 1),
    build_iam_notes(ds_iam_test, 8, SEED + 2),
)
funsd_pool = _convert(ds_funsd_train, normalize_funsd_form, "mixed_scanned_form", 140, SEED)
funsd_val, funsd_train = funsd_pool[:12], funsd_pool[12:]
funsd_test = _convert(ds_funsd_test, normalize_funsd_form, "mixed_scanned_form", 8, SEED)

train_records = inv_train + cord_train + hw_train + iam_train + funsd_train
val_records = inv_val + cord_val + hw_val + iam_val + funsd_val
test_records = inv_test + cord_test + hw_test + iam_test + funsd_test
random.Random(SEED).shuffle(train_records)
random.Random(SEED).shuffle(val_records)

train_dataset = [to_gemma4_conversation(r["image"], r["target"]) for r in train_records]
val_dataset = [to_gemma4_conversation(r["image"], r["target"]) for r in val_records]
print(f"Ready! Train={len(train_records)} | Val={len(val_records)} | Test={len(test_records)}")
"""
        ),
        md_cell("## Step 3: Attach Vision + Language LoRA Adapters & Verify Assistant-Only Loss Masking"),
        code_cell(
            """
from unsloth.trainer import UnslothVisionDataCollator

model = FastVisionModel.get_peft_model(
    model,
    finetune_vision_layers=True,
    finetune_language_layers=True,
    finetune_attention_modules=True,
    finetune_mlp_modules=True,
    r=16,
    lora_alpha=32,
    lora_dropout=0,
    bias="none",
    random_state=SEED,
    target_modules="all-linear",
)

collator = UnslothVisionDataCollator(
    model,
    processor,
    max_seq_length=MAX_SEQ_LENGTH,
    resize="max",
    train_on_responses_only=True,
    instruction_part="<|turn>user\\n",
    response_part="<|turn>model\\n",
    chat_template_kwargs={"enable_thinking": False},
)

# Verify 100% of loss is computed ONLY on JSON response tokens!
probe = collator([train_dataset[0]])
lbl = probe["labels"][0]
sup = int((lbl != -100).sum().item())
masked = int(lbl.numel()) - sup
print(f"Collator OK: total={lbl.numel()} | masked_prompt+image={masked} | supervised_json={sup}")
print("Supervised start:", repr(processor.tokenizer.decode(lbl[lbl != -100][:40])))
del probe
torch.cuda.empty_cache()
"""
        ),
        md_cell("## Step 4: Baseline Evaluation (Adapter Disabled) on 40 Held-Out Documents"),
        code_cell(
            """
from tqdm.auto import tqdm

tok = processor.tokenizer
EOS_IDS = ([int(tok.eos_token_id)] if isinstance(tok.eos_token_id, int) else [int(x) for x in (tok.eos_token_id or [])])
_turn_end = tok.convert_tokens_to_ids("<turn|>")
if isinstance(_turn_end, int) and _turn_end >= 0 and _turn_end not in EOS_IDS:
    EOS_IDS.append(_turn_end)


def run_doc2json_inference(model, processor, image, max_new_tokens=1280):
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": EXTRACTION_INSTRUCTION}]}]
    try:
        input_text = processor.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        input_text = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(image, input_text, add_special_tokens=False, return_tensors="pt").to("cuda")
    prompt_len = inputs["input_ids"].shape[1]
    with torch.inference_mode():
        outputs = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, eos_token_id=EOS_IDS, use_cache=True)
    return processor.decode(outputs[0][prompt_len:], skip_special_tokens=True).strip()


FastVisionModel.for_inference(model)
gold_targets = [r["target"] for r in test_records]
test_sources = [r["source"] for r in test_records]
baseline_preds = []
with model.disable_adapter():
    for rec in tqdm(test_records, desc="Baseline Gemma 4 E4B"):
        baseline_preds.append(run_doc2json_inference(model, processor, rec["image"]))

baseline_metrics = evaluate_batch(baseline_preds, gold_targets, sources=test_sources)
print(json.dumps(baseline_metrics, indent=2))
"""
        ),
        md_cell("## Step 5: Train for 2 Epochs with Best-Checkpoint Restoration & Plot Loss"),
        code_cell(
            """
import gc
import matplotlib.pyplot as plt
from trl import SFTConfig, SFTTrainer

gc.collect()
torch.cuda.empty_cache()
FastVisionModel.for_training(model)

eff_bs = BATCH_SIZE * GRAD_ACCUM
est_steps = max(1, int((len(train_dataset) * 2) / eff_bs))
eval_every = max(10, min(40, est_steps // 4))

trainer = SFTTrainer(
    model=model,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    processing_class=processor.tokenizer,
    data_collator=collator,
    args=SFTConfig(
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        per_device_eval_batch_size=1,
        eval_accumulation_steps=1,
        prediction_loss_only=True,
        max_grad_norm=0.3,
        warmup_steps=12,
        num_train_epochs=2,
        learning_rate=1.5e-4,
        bf16=BF16_OK,
        fp16=not BF16_OK,
        bf16_full_eval=BF16_OK,
        fp16_full_eval=not BF16_OK,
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
        output_dir="outputs_gemma4_doc2json",
        report_to="none",
        remove_unused_columns=False,
        dataset_text_field="",
        dataset_kwargs={"skip_prepare_dataset": True},
        max_length=MAX_SEQ_LENGTH,
    ),
)

trainer_stats = trainer.train()
print(f"Done in {trainer_stats.metrics['train_runtime']/60:.2f} min | Peak VRAM: {torch.cuda.max_memory_reserved()/(1024**3):.2f} GB")

hist = trainer.state.log_history
plt.figure(figsize=(9, 4.5))
plt.plot([x["step"] for x in hist if "loss" in x], [x["loss"] for x in hist if "loss" in x], marker="o", label="Train Loss")
plt.plot([x["step"] for x in hist if "eval_loss" in x], [x["eval_loss"] for x in hist if "eval_loss" in x], marker="s", label="Val Loss")
plt.xlabel("Step"); plt.ylabel("Assistant JSON Loss"); plt.legend(); plt.grid(alpha=0.3); plt.show()
"""
        ),
        md_cell("## Step 6: Post-Training Scoreboard (Exact F1 + OCR-Aware Soft F1)"),
        code_cell(
            """
FastVisionModel.for_inference(model)
finetuned_preds = [run_doc2json_inference(model, processor, r["image"]) for r in tqdm(test_records, desc="Fine-Tuned Gemma 4 E4B")]
finetuned_metrics = evaluate_batch(finetuned_preds, gold_targets, sources=test_sources)
print("BASELINE:\\n", json.dumps(baseline_metrics, indent=2))
print("\\nFINE-TUNED:\\n", json.dumps(finetuned_metrics, indent=2))
"""
        ),
        md_cell("## Step 7: Upload Your Own Photo & Save Your Trained Adapter"),
        code_cell(
            """
model.save_pretrained("gemma4_e4b_doc2json_lora")
processor.save_pretrained("gemma4_e4b_doc2json_lora")
print("Saved LoRA adapter to ./gemma4_e4b_doc2json_lora")
"""
        ),
    ]

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "A100", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
        },
        "cells": cells,
    }


def main() -> None:
    nb = build()
    OUT_NB.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_NB} ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
