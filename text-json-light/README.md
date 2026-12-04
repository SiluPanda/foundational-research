# text-json-light — Gemma 4 E4B Real-World Document-to-JSON Specialist (v4 Ultimate)

End-to-end training code, engineering audit logs, Google Colab Pro+ notebooks, unit tests, and full official public benchmark results for **[`silupanda/foundational-research-text-json-light`](https://huggingface.co/silupanda/foundational-research-text-json-light)** — a lightweight multimodal **Gemma 4 E4B** Vision + Language **rsLoRA** specialist (**v4 Ultimate**: trained on **NVIDIA A100-SXM4-80GB** in Full BF16, `r=64 / alpha=128`, `1,120` Gemma 4 vision tokens at `1408px`, **16 uncapped datasets / `4,892` views — `81.5%` real-world documents**) that converts **printed, handwritten, smartphone-photographed, faxed, stamped, fine-print, rotated, retail receipt, SEC 10-K financial table, and scientific journal table images** into strict, schema-validated JSON.

> **Independent Research Disclaimer:** This repository and model release are independent personal research maintained by the author in a personal capacity and do not represent any employer.
>
> **Model Weights:** Lossless BF16 LoRA adapter weights (`adapter_model.safetensors`, `368.8 MB`) are hosted on Hugging Face Hub at [`silupanda/foundational-research-text-json-light`](https://huggingface.co/silupanda/foundational-research-text-json-light) rather than committed to git.

---

## Results Summary

### 1. Head-to-Head Full Official Public Test-Split Benchmark (473 Real-World Documents: v3 vs. v4)

To eliminate small-sample variance and test true real-world out-of-distribution generalization, we benchmarked **published v3** and **v4 Ultimate** head-to-head across the **full official public test splits** (including **50 completely unseen zero-shot SROIE retail receipts** never trained on by either model):

![Head-to-Head Full Official Public Test-Split Benchmark (473 Real-World Docs)](./results/v4/v4_official_benchmark_v3_vs_v4.png)

| Full Official Public Benchmark | `n` Docs | v3 Published (Soft / Exact) | **v4 Ultimate (Soft / Exact)** | Strict JSON (v4) | **Gain (v3 → v4)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **FULL `CORD-v2` Official Test** *(real receipts)* | 100 | 96.01% / 92.12% | **96.05% / 92.52%** | **100.0%** *(0 fallbacks)* | **+0.04 pp Soft / +0.40 pp Exact** |
| **FULL `FUNSD` Official Test** *(real scanned forms)* | 47 | 66.85% / 51.01% *(95.7% JSON)* | **71.05% / 55.22%** | **100.0%** | **+4.20 pp Soft / +4.21 pp Exact / +4.26 pp JSON** |
| **FULL `Invoices-Donut` Official Test** *(invoices)* | 26 | 99.22% / 94.00% | **98.44% / 93.73%** | **100.0%** *(0 fallbacks)* | Both >98.4% saturated |
| **`GNHK` Official Test** *(smartphone handwriting)* | 100 | 89.43% / 60.62% | **87.95% / 59.39%** | 96.0% | -1.48 pp Soft |
| **`WildReceipt` Official Test** *(wild US receipts)* | 50 | 51.97% / 39.84% | **85.66% / 69.64%** | **100.0%** *(0 fallbacks)* | **+33.69 pp Soft / +29.80 pp Exact** |
| **`FinTabNet` Official Val** *(real SEC 10-K tables)* | 50 | 2.07% / 1.71% *(80% style)* | **93.03% / 87.40%** | **100.0%** *(0 fallbacks)* | **+90.96 pp Soft / +85.69 pp Exact** |
| **`PubTabNet` Official Val** *(real PubMed tables)* | 50 | 4.77% / 2.49% *(60% style)* | **75.84% / 64.99%** | 94.0% | **+71.07 pp Soft / +62.50 pp Exact** |
| **Weighted Aggregate (7 Structured Real-World Splits)** | **423** | **64.32% / 52.76%** | **87.53% / 74.05%** | **98.35%** | **+23.21 pp Soft / +21.29 pp Exact** |
| **PURE ZERO-SHOT `SROIE` Official Test** *(unseen receipts!)* | **50** | 53.99% / 30.50% | **86.11% / 67.50%** | **100.0%** *(0 fallbacks)* | **+32.12 pp Soft / +37.00 pp Exact** |

**Zero-Shot `SROIE` Per-Field Breakdown (`n=50`, never seen in training):**
- `date`: v3 `20.0%` exact (`63.9%` soft) → **v4 `92.0%` exact (`96.4%` soft)** (**+72.0 pp exact**)
- `address`: v3 `8.0%` exact (`31.6%` soft) → **v4 `48.0%` exact (`89.2%` soft)** (**+57.6 pp soft**)
- `company`: v3 `2.0%` exact (`22.9%` soft) → **v4 `46.0%` exact (`63.3%` soft)** (**+40.4 pp soft**)
- `total`: v3 `92.0%` exact (`97.7%` soft) → **v4 `84.0%` exact (`95.5%` soft)**

---

### 2. Full 16-Source Regression Suite (80 Held-Out Docs) & Historical Progression

![v4 16-Source Breakdown](./results/v4/v4_16source_breakdown.png)

| Benchmark Suite | Baseline (Gemma 4 E4B) | v1 (`r=16`, 5 srcs) | v2 (`r=32`, 9 srcs) | v3 (`r=64`, L4, 13 srcs) | **v4 (`r=64`, A100-80GB, 16 srcs)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **v1 Core 25-Doc Split** *(5 docs/source)* | 55.52% Soft / 41.36% Exact | 82.01% / 71.87% | 88.93% / 77.33% | 92.32% / 77.52% | **90.57% / 75.40%** *(Printed **97.78%**)* |
| **v2 Extended 45-Doc Split** *(corrected gold)* | — | — | 82.99% / 71.54% | 93.50% / 79.67% | **92.71% / 78.92%** |
| **v3 13-Source 65-Doc Stress Suite** | — | — | — | 95.39% / 85.70% | **94.89% / 85.19%** *(GNHK **86.4%**, CORD **97.8%**, Fax **97.0%**)* |
| **v4 16-Source 80-Doc Suite** *(+3 real OOD)* | — | — | — | — | **93.38% / 83.23%** *(FinTabNet **96.8%**, WildReceipt **82.0%**, PubTabNet **81.7%**)* |
| **423-Doc Full Official Public Test Weighted** | — | — | — | 64.32% / 52.76% | **87.53% / 74.05%** (**+23.21 pp Soft**) |
| **50-Doc Zero-Shot SROIE Official Test** | — | — | — | 53.99% / 30.50% | **86.11% / 67.50%** (**+32.12 pp Soft**) |

![Baseline vs v1 vs v2 vs v3 vs v4 Progression](./results/v4/v4_progression_scoreboard.png)

---

### 3. Training Dynamics & Strict Auto-Winner Gate (A100-SXM4-80GB)

- **Stage 1 (Uncapped 16-Dataset Full-BF16 SFT on A100-SXM4-80GB):** `4,892` balanced views (**`81.5%` real-world** — 100% of official CORD-800, Invoices-425, GNHK-515, FUNSD 3×, IAM-420, plus 650 WildReceipt, 450 FinTabNet, 350 PubTabNet + balanced Hyperbots anchors), `r=64 / alpha=128` rsLoRA (`193.3M` trainable params), `1,120` Gemma 4 vision tokens at `1408px`, differential Vision/Language LRs (`lang=1.2e-4`, `vision=3.0e-5`), `765` steps (`2.5` epochs), `221.9 min`, peak VRAM `47.4 GB`. Validation loss dropped to **`0.08632`** at epoch 2.0 (`checkpoint-608`, beating v3's `0.0964` despite 3 much harder real-world OOD domains), and `load_best_model_at_end=True` cleanly selected `checkpoint-608` over epoch 2.5 (`0.1004`).
- **Stage 2 (72-Step Full-Resolution `1,120`-Token `G=6` 8-Reward GRPO Ablation):** Trained `72` steps at `1408px` (`G=6`, `GRPO_BETA=0.0`, `GRPO_LR=7e-6`, `28.72 min`, peak VRAM `52.14 GB`) with 8 programmatic rewards (adding `reward_verbatim_preservation` and `reward_conciseness_and_line_fidelity`). While 72 unanchored GRPO steps boosted `real_wild_receipt` (`82.04% → 84.84%`, +2.80 pp), `rotated_document` (`99.13% → 99.28%`), and `25-doc Exact F1` (`75.40% → 75.79%`), four unanchored reward-cliff spikes caused GNHK drift (`86.40% → 68.88%`). Our **strict auto-winner promotion gate** (`s1_comp=0.9080 > s2_comp=0.8981`) automatically rejected the over-drifted GRPO checkpoint and promoted **`v4_stage1_sft`** as the verified v4 release adapter.

| Stage-1 Full-BF16 SFT Loss (16 Sources) | Stage-2 8-Reward Vision GRPO Ablation Curve |
| :---: | :---: |
| ![v4 SFT Loss Curve](./results/v4/v4_loss_curve.png) | ![v4 GRPO Reward Curve](./results/v4/v4_grpo_reward_curve.png) |

---

## Repository Contents

- [`gemma4_e4b_v4_ultimate_colab.ipynb`](./gemma4_e4b_v4_ultimate_colab.ipynb) — **v4 Ultimate** Google Colab Pro+ notebook (A100/H100/L4 auto-adaptive, uncapped 16-dataset SFT → full-res 8-reward GRPO → 80-doc regression eval → 473-doc head-to-head official test-split benchmark + lossless BF16 packaging).
- [`gemma4_e4b_v3_max_colab.ipynb`](./gemma4_e4b_v3_max_colab.ipynb) & [`gemma4_e4b_doc2json_colab.ipynb`](./gemma4_e4b_doc2json_colab.ipynb) — Historical v1/v2/v3 Colab notebooks.
- [`REVIEW_LOG.md`](./REVIEW_LOG.md) — Engineering audit logs across **Rounds 1–5** (dataset normalization, assistant-only loss masking, v2 table label-conflict fix, v3 GRPO KL fix, and v4 real-world OOD + 473-doc statistical rigor + GRPO over-optimization audit).
- [`src/doc2json_pipeline.py`](./src/doc2json_pipeline.py) — Unified 8-key JSON schema (`DOC2JSON_JSON_SCHEMA`), all 16 dataset normalizers (including `normalize_wildreceipt`, stdlib colspan/rowspan HTML table parser `normalize_html_table_doc` for FinTabNet & PubTabNet, and `evaluate_sroie_zero_shot`), IAM page composer, perspective/scanner augmentations, Exact+Soft F1 evaluator, 8 verifiable GRPO rewards, and reference-free Best-of-N consensus.
- [`tests/test_pipeline.py`](./tests/test_pipeline.py) — **16 unit tests** covering all normalizers, HTML colspan/rowspan tables, SROIE zero-shot evaluation, JSON schema, metrics, 8 GRPO rewards, and Best-of-N consensus.
- [`scripts/`](./scripts/)
  - `train_gemma4_v4_ultimate.py` — **v4 Ultimate** modular trainer & 473-doc official benchmark suite (`--stage sft | grpo | eval | eval_official | all`).
  - `infer_doc2json.py` — Standalone inference CLI supporting `--bf16`, `--max-image-side 1408`, Fast-Path + XGrammar fallback, and optional `--best-of-n`.
  - `colab_setup_v2.py` — Verified Unsloth + Gemma 4 Vision + `xgrammar` Colab installer.
  - `train_gemma4_v3_max.py`, `train_gemma4_v2_sota.py`, `train_gemma4_doc2json.py`, etc. — Historical v1–v3 trainers for full reproducibility.
- [`results/v1/`](./results/v1/), [`results/v2/`](./results/v2/), [`results/v3/`](./results/v3/), & [`results/v4/`](./results/v4/) — Complete JSON training reports, per-document predictions, official benchmark reports, loss/GRPO curves, and scoreboards.

---

## Quickstart

### 1. Run Local Unit Tests (16/16)
```bash
python3 -m unittest discover -s tests -v
```

### 2. Run v4 Full-BF16 Inference Directly from Hugging Face Hub
```bash
python3 scripts/infer_doc2json.py \
  --adapter silupanda/foundational-research-text-json-light \
  --bf16 \
  --max-image-side 1408 \
  --image path/to/your_document.jpg
```
*(Omit `--bf16` on 12–16 GB GPUs such as T4 to load the base model in 4-bit automatically.)*

### 3. Reproduce v4 Training & 473-Doc Official Benchmark on Colab Pro+ (A100-80GB / L4)
Open [`gemma4_e4b_v4_ultimate_colab.ipynb`](./gemma4_e4b_v4_ultimate_colab.ipynb) directly in Google Colab, select an **A100 High-RAM** GPU runtime, and run Cells 1–5 top-to-bottom — or invoke modular stages via shell:
```bash
python3 scripts/train_gemma4_v4_ultimate.py --stage sft
GRPO_BETA=0.0 GRPO_LR=7e-6 python3 scripts/train_gemma4_v4_ultimate.py --stage grpo
python3 scripts/train_gemma4_v4_ultimate.py --stage eval
python3 scripts/train_gemma4_v4_ultimate.py --stage eval_official
```
