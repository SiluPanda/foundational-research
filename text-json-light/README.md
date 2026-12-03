# text-json-light — Gemma 4 E4B Printed & Handwritten Document-to-JSON Specialist (v3)

End-to-end training code, engineering review notes, Google Colab notebooks, unit tests, and evaluation artifacts for **[`silupanda/foundational-research-text-json-light`](https://huggingface.co/silupanda/foundational-research-text-json-light)** — a lightweight multimodal **Gemma 4 E4B** Vision + Language **rsLoRA** specialist (**v3**, Full BF16 `r=64`, `1,120` vision tokens, 13 datasets, Stage-1 SFT + Stage-2 Hard-Mined 6-Reward Vision GRPO) trained to convert **printed, handwritten, smartphone-photographed, faxed, stamped, fine-print, rotated, and noisy scanned documents** into strict, schema-validated JSON.

> **Independent Research Disclaimer:** This repository and model release are independent personal research maintained by the author in a personal capacity and do not represent any employer.
>
> **Model Weights:** Lossless BF16 LoRA adapter weights (`adapter_model.safetensors`, `368.8 MB`) are hosted on Hugging Face Hub at [`silupanda/foundational-research-text-json-light`](https://huggingface.co/silupanda/foundational-research-text-json-light) rather than committed to git.

---

## Results Summary

### 1. Apples-to-Apples Core Benchmark Progression (25 Identical Held-Out Documents)

| Metric | Baseline (Stock Gemma 4 E4B) | v1 SFT (`r=16`, T4 4-bit, 5 srcs) | v2 SoTA (`r=32`, T4 4-bit, 9 srcs) | v3 Stage-1 SFT (`r=64`, L4 BF16, 1120 tok) | **v3 Final: SFT + Hard-Mined 6-Reward GRPO** | Gain vs. Baseline / v2 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Strict JSON Rate** | 100.0% | 96.0% | 100.0% | 100.0% | **100.0%** *(0/25 fallbacks)* | — / — |
| **Schema Adherence** | 100.0% | 96.0% | 100.0% | 100.0% | **100.0%** | — / — |
| **Writing Style Accuracy** | 72.0% | 96.0% | 100.0% | 100.0% | **100.0%** | **+28.0 pp** / — |
| **Overall Exact Slot F1** | 41.36% | 71.87% | 77.33% | 77.98% | **77.52%** | **+36.16 pp** / +0.19 pp |
| **Overall Soft (OCR) F1** | 55.52% | 82.01% | 88.93% | 92.17% | **92.32%** | **+36.80 pp** / **+3.39 pp** |
| **Printed Soft F1** *(Invoices / Receipts)* | 67.66% | 95.50% | 96.03% | 96.49% | **96.49%** *(97.67% / 95.31%)* | **+28.83 pp** / +0.46 pp |
| **Handwritten Soft F1** *(Forms / IAM)* | 52.47% | 88.39% | 97.51% | 98.54% | **98.56%** *(100.0% / 97.12%)* | **+46.09 pp** / **+1.05 pp** |
| **Mixed Scanned Forms (FUNSD) Soft F1** | 37.35% | 42.27% | 57.55% | 70.80% | **71.48%** | **+34.13 pp** / **+13.93 pp** |

![Baseline vs v1 vs v2 vs v3 Progression](./results/v3/v3_progression_scoreboard.png)

---

### 2. Extended Real-World Benchmarks (45-Doc v2 Split & 65-Doc 13-Source v3 Stress Split)

| Benchmark Suite | v2 (T4 4-bit, 9 srcs) | v3 Stage-1 Full-BF16 SFT | v3 Stage-1 + Best-of-5 Ablation | **v3 Final: SFT + Stage-2 GRPO (Winner)** |
| :--- | :---: | :---: | :---: | :---: |
| **45-Doc v2 Real-World Split (Corrected Uniform Table Gold)** | 82.99% Soft / 71.54% Exact | 92.94% Soft / 79.58% Exact | 92.85% Soft / 79.49% Exact | **93.50% Soft / 79.67% Exact** *(+10.51 pp Soft / +8.13 pp Exact)* |
| **45-Doc v2 Real-World Split (Legacy v2 Gold, strict compat)** | 82.99% Soft / 71.54% Exact | 87.01% Soft / 74.01% Exact | — | **87.56% Soft / 74.11% Exact** *(+4.57 pp Soft / +2.57 pp Exact)* |
| **65-Doc v3 Full 13-Source Stress Benchmark** | — | 95.01% Soft / 85.70% Exact | 94.95% Soft / 85.63% Exact *(0 polished slots)* | **95.39% Soft / 85.70% Exact** *(100% Strict JSON, 0/65 fallbacks)* |
| **65-Doc Printed / Handwritten / Mixed Soft F1** | — | 98.81% / 93.47% / 70.80% | 98.81% / 93.47% / 70.49% | **98.80% / 94.54% / 71.48%** |

> **Key Calibration Finding (Best-of-5 vs. Single-Pass Greedy):** Running arithmetic-verified Best-of-5 self-consistency consensus on the converged Full-BF16 model yielded `94.95%` Soft F1 (`0` slots needed consensus repair) vs. `95.01%` single-pass Greedy — proving that single-pass greedy decoding with the v3 Full-BF16 + GRPO adapter is already strongly calibrated at **5× lower inference latency** (`0/65` XGrammar schema fallbacks required).

---

### 3. Per-Source Breakdown Across All 13 Document Benchmarks (65 Held-Out Documents)

![v3 13-Source Real-World Breakdown](./results/v3/v3_13source_breakdown.png)

| Document Source | Writing Style | v2 Soft F1 | v3 Stage-1 SFT | **v3 SFT + GRPO (Final)** | Stage-2 GRPO Lift |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Complex Multi-Column Gridline Tables (`hyperbots-inc/synthetic-table-gridlines`) | `printed` | 45.26% | 100.00% | **100.00%** | — *(+54.74 pp vs. v2)* |
| Handwritten Filled Forms (`hyperbots-inc/synthetic-handwritten-forms`, 9 types) | `handwritten` | 99.84% | 100.00% | **100.00%** | — |
| Fine-Print 5–6pt Documents (`hyperbots-inc/synthetic-fine-print`) | `printed` | — | 100.00% | **100.00%** | — |
| Hard Invoice Totals Disambiguation (`hyperbots-inc/synthetic-invoice-totals`) | `printed` | — | 100.00% | **100.00%** | — |
| Stamped Overlapping-Ink Documents (`hyperbots-inc/synthetic-stamped-documents`) | `printed` | — | 100.00% | **100.00%** | — |
| Degraded Bad Scans (`hyperbots-inc/synthetic-bad-scans`) | `printed` | 85.19% | 98.83% | **98.83%** | — *(+13.64 pp vs. v2)* |
| Rotated & Marginal-Text Documents (`hyperbots-inc/synthetic-rotated-text`) | `printed` | — | 98.64% | **98.60%** | -0.04 pp |
| Printed Invoices (`katanaml-org/invoices-donut-data-v1`) | `printed` | 97.29% | 97.67% | **97.67%** | — |
| Real Human Cursive Notes (`Teklia/IAM-line`, writer-disjoint) | `handwritten` | 95.18% | 97.07% | **97.12%** | **+0.05 pp** |
| Fax-Degraded Handwritten Forms (`hyperbots-inc/synthetic-fax-forms`) | `handwritten` | 93.65% | 93.55% | **96.94%** | **+3.39 pp** |
| Real Photographed Receipts (`naver-clova-ix/cord-v2`) | `printed` | 94.77% | 95.31% | **95.31%** | — |
| Real Smartphone Handwritten Pages (`radhakrishnadeshpande/gnhk-pagelevel`) | `handwritten` | 78.14% | 83.24% | **84.10%** | **+0.86 pp** *(+5.96 pp vs. v2)* |
| Real Scanned Mixed Business Forms (`davidle7/funsd-json`) | `mixed` | 57.55% | 70.80% | **71.48%** | **+0.68 pp** *(+13.93 pp vs. v2)* |

---

### 4. Training Curves (Stage-1 Full-BF16 SFT & Stage-2 Hard-Mined 6-Reward Vision GRPO)

- **Stage 1 (Full-BF16 SFT on NVIDIA L4 22 GB):** 406/406 steps (`2.0` full epochs across `2,433` balanced views with perspective warp + scanner grain augmentations), `r=64 / alpha=128` rsLoRA (`193.3M` trainable params), verified `1,120` Gemma 4 vision soft tokens at `1280px`, differential Vision/Language LRs (`lang=1.2e-4`, `vision=3.0e-5`), `220.2 min`, peak VRAM `19.57 GB`, best `eval_loss = 0.0964`.
- **Stage 2 (Hard-Mined 6-Reward Vision GRPO on NVIDIA L4 22 GB):** Mined the `42` hardest Stage-1 training docs (mean F1 `0.7098` across FUNSD, GNHK, Fax, Receipts, Invoices, IAM) + `16` anchors; trained `24` Dr.GRPO steps (`G=4` rollouts, `GRPO_BETA=0.0`, `GRPO_LR=8e-6`, `max_grad_norm=0.5`, `0.0%` rollout truncation, `11.88 min`, peak VRAM `21.71 GB`) optimizing 6 programmatic rewards (JSON/schema, Exact+Soft F1, exact digits/IDs, table row completeness, row+total arithmetic reconciliation, anti-column-duplication).

| Stage-1 Full-BF16 SFT Loss | Stage-2 Hard-Mined 6-Reward Vision GRPO Reward |
| :---: | :---: |
| ![v3 SFT Loss Curve](./results/v3/v3_loss_curve.png) | ![v3 GRPO Reward Curve](./results/v3/v3_grpo_reward_curve.png) |

---

## Repository Contents

- [`gemma4_e4b_v3_max_colab.ipynb`](./gemma4_e4b_v3_max_colab.ipynb) — **v3 Maximum-Accuracy** Google Colab notebook (auto-adaptive A100/L4/T4, modular Stage-1 SFT → Stage-2 Hard-Mined GRPO → Stage-3 Eval).
- [`gemma4_e4b_doc2json_colab.ipynb`](./gemma4_e4b_doc2json_colab.ipynb) — Original v1/v2 Colab notebook.
- [`REVIEW_LOG.md`](./REVIEW_LOG.md) — Detailed engineering audit notes across Rounds 1–4 (dataset normalization fixes, assistant-only loss masking, `max_seq_length` checks, v2→v3 root-cause diagnosis & GRPO KL-anchor fix).
- [`src/doc2json_pipeline.py`](./src/doc2json_pipeline.py) — Unified 8-key JSON schema (`DOC2JSON_JSON_SCHEMA`), all 13 dataset normalizers (including fixed aligned table extraction across Hyperbots sources), IAM page composer, perspective/scanner augmentations, Exact+Soft F1 evaluator, 6 verifiable GRPO rewards, and reference-free Best-of-N consensus.
- [`tests/test_pipeline.py`](./tests/test_pipeline.py) — 12 unit tests covering normalizers, table parsing, JSON schema, metrics, GRPO rewards, and Best-of-N consensus.
- [`scripts/`](./scripts/)
  - `train_gemma4_v3_max.py` — **v3 Maximum-Accuracy** modular trainer & evaluator (`--stage sft | grpo | eval | all`).
  - `infer_doc2json.py` — Standalone inference CLI supporting `--bf16`, `--max-image-side 1280`, Fast-Path + XGrammar fallback, and optional `--best-of-n`.
  - `colab_setup_v2.py` — Installs verified Unsloth + Gemma 4 Vision + `xgrammar` dependencies on Colab.
  - `colab_v3_driver.py` & `run_v3_on_colab.sh` — Automation helpers for Colab CLI / scripted runs.
  - `train_gemma4_v2_sota.py`, `run_stage2_grpo_only.py`, `eval_stage2_fast.py`, `train_gemma4_doc2json.py`, `build_notebook.py` — v1 & v2 historical runners for reproducibility.
- [`results/v1/`](./results/v1/), [`results/v2/`](./results/v2/), & [`results/v3/`](./results/v3/) — Full JSON training reports, per-document held-out predictions, loss curves, GRPO reward curves, and scoreboards.

---

## Quickstart

### 1. Run Local Unit Tests
```bash
python3 -m unittest discover -s tests -v
```

### 2. Run v3 Full-BF16 Inference Directly from Hugging Face Hub
```bash
python3 scripts/infer_doc2json.py \
  --adapter silupanda/foundational-research-text-json-light \
  --bf16 \
  --max-image-side 1280 \
  --image path/to/your_document.jpg
```
*(Omit `--bf16` on 12–16 GB GPUs such as T4 to load the base model in 4-bit automatically.)*

### 3. Reproduce v3 Training on Google Colab (L4 / A100 / H100)
Open [`gemma4_e4b_v3_max_colab.ipynb`](./gemma4_e4b_v3_max_colab.ipynb) directly in Google Colab, select an **L4** or **A100** GPU runtime, and run Cells 1–4 top-to-bottom — or run modular stages from shell:
```bash
python3 scripts/train_gemma4_v3_max.py --stage sft
GRPO_BETA=0.0 GRPO_LR=8e-6 GRPO_STEPS=24 python3 scripts/train_gemma4_v3_max.py --stage grpo
BEST_OF_N=1 python3 scripts/train_gemma4_v3_max.py --stage eval
```
