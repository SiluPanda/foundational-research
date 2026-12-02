# text-json-light — Gemma 4 E4B Printed & Handwritten Document-to-JSON Specialist

End-to-end training code, engineering review notes, Google Colab notebook, unit tests, and evaluation artifacts for **[`silupanda/foundational-research-text-json-light`](https://huggingface.co/silupanda/foundational-research-text-json-light)** — a lightweight multimodal **Gemma 4 E4B** Vision + Language **rsLoRA** specialist trained to convert **printed, handwritten, smartphone-photographed, faxed, and noisy scanned documents** into strict, schema-validated JSON.

> **Note:** Trained adapter weights (`adapter_model.safetensors`, 387 MB) are hosted on Hugging Face Hub at [`silupanda/foundational-research-text-json-light`](https://huggingface.co/silupanda/foundational-research-text-json-light) rather than committed to git.

---

## Results Summary

### Apples-to-Apples Core Benchmark (25 Held-Out Documents)

| Metric | Baseline (Stock Gemma 4 E4B) | v1 SFT (`r=16`, 5 sources) | **v2 SoTA (`r=32` rsLoRA + Diff-LR + 9 sources + GRPO + XGrammar)** | Gain vs. Baseline |
| :--- | :---: | :---: | :---: | :---: |
| **Strict JSON Rate** | 100.0% | 96.0% | **100.0%** | — *(+4.0 pp vs. v1)* |
| **Schema Adherence** | 100.0% | 96.0% | **100.0%** | — *(+4.0 pp vs. v1)* |
| **Writing Style Accuracy** | 72.0% | 96.0% | **100.0%** | **+28.0 pp** |
| **Overall Exact Slot F1** | 41.4% | 71.9% | **77.3%** | **+35.9 pp** |
| **Overall Soft (OCR) F1** | 55.5% | 82.0% | **88.9%** | **+33.4 pp** |
| **Printed Soft F1** *(Invoices / Receipts)* | 67.7% | 95.5% | **96.0%** *(97.3% / 94.8%)* | **+28.3 pp** |
| **Handwritten Soft F1** *(Forms / Real Cursive)* | 52.5% | 88.4% | **97.5%** *(99.84% / 95.18%)* | **+45.0 pp** |
| **Mixed Real Scanned Forms (FUNSD) Soft F1** | 37.4% | 42.3% | **57.6%** *(Exact 19.6% → 42.7%)* | **+20.2 pp** |

![Baseline vs v1 vs v2 Progression](./results/v2/v2_progression_scoreboard.png)

### Full 9-Source Real-World Benchmark (45 Held-Out Documents — 100% Strict JSON & Style Acc)

![9-Source Real-World Breakdown](./results/v2/v2_9source_breakdown.png)

| Document Source | Writing Style | Soft (OCR-Aware) F1 |
| :--- | :--- | :---: |
| Handwritten Filled Forms (`hyperbots-inc/synthetic-handwritten-forms`, 9 types) | `handwritten` | **99.84%** |
| Printed Invoices (`katanaml-org/invoices-donut-data-v1`) | `printed` | **97.29%** |
| Real Human Cursive Notes (`Teklia/IAM-line`, writer-disjoint) | `handwritten` | **95.18%** |
| Real Photographed Receipts (`naver-clova-ix/cord-v2`) | `printed` | **94.77%** |
| Fax-Degraded Handwritten Forms (`hyperbots-inc/synthetic-fax-forms`) | `handwritten` | **93.65%** |
| Degraded Bad Scans (`hyperbots-inc/synthetic-bad-scans`) | `printed` / `mixed` | **85.19%** |
| Real Smartphone Handwritten Pages (`radhakrishnadeshpande/gnhk-pagelevel`) | `handwritten` | **78.14%** |
| Real Scanned Mixed Business Forms (`davidle7/funsd-json`) | `mixed` | **57.55%** |
| Complex Multi-Column Gridline Tables (`hyperbots-inc/synthetic-table-gridlines`) | `printed` | **45.26%** |

---

## Repository Contents

- [`gemma4_e4b_doc2json_colab.ipynb`](./gemma4_e4b_doc2json_colab.ipynb) — Self-contained interactive Google Colab notebook (A100/L4/T4 auto-adaptive).
- [`REVIEW_LOG.md`](./REVIEW_LOG.md) — Detailed engineering notes from our 3-round deep review covering dataset normalization, assistant-only loss masking, `max_seq_length` truncation, and OCR-aware metrics.
- [`src/doc2json_pipeline.py`](./src/doc2json_pipeline.py) — Unified 8-key JSON schema (`DOC2JSON_JSON_SCHEMA`), all 9 dataset normalizers, IAM multi-line page composer, photorealistic camera/scan augmentations, Exact+Soft F1 evaluator, and 4 verifiable GRPO reward functions.
- [`tests/test_pipeline.py`](./tests/test_pipeline.py) — Unit tests covering normalizers, JSON schema, metrics, and GRPO rewards.
- [`scripts/`](./scripts/)
  - `colab_setup_v2.py` — Installs verified Unsloth + Gemma 4 Vision + `xgrammar` dependencies on Colab.
  - `train_gemma4_v2_sota.py` — Full v2 SoTA runner (9 datasets, camera augmentations, `r=32` rsLoRA, differential vision/language LRs, Stage-1 SFT → Stage-2 Verifiable-Reward Vision GRPO, Fast-Path + XGrammar Fallback evaluation).
  - `run_stage2_grpo_only.py` & `eval_stage2_fast.py` — T4-VRAM-safe Stage-2 Vision GRPO trainer and fast CUDA-graph evaluator.
  - `train_gemma4_doc2json.py` — Original v1 5-source baseline runner.
  - `infer_doc2json.py` — Standalone Fast-Path + XGrammar constrained-JSON inference CLI.
  - `build_notebook.py` — Reproducible builder script for `gemma4_e4b_doc2json_colab.ipynb`.
- [`results/v1/`](./results/v1/) & [`results/v2/`](./results/v2/) — Full JSON training reports, per-document held-out predictions, loss curves, GRPO reward curves, and scoreboards.

---

## Quickstart

### 1. Run Local Unit Tests
```bash
python3 -m unittest discover -s tests -v
```

### 2. Run Inference Directly from Hugging Face Hub
```bash
python3 scripts/infer_doc2json.py \
  --adapter silupanda/foundational-research-text-json-light \
  --image path/to/your_document.jpg
```

### 3. Reproduce Training on Google Colab (A100 / L4 / T4)
Upload `gemma4_e4b_doc2json_colab.ipynb` to Google Colab, switch runtime to GPU, and run cells top-to-bottom — or run via `google-colab-cli`:
```bash
colab new -s gemma4-v2 --gpu A100
colab upload -s gemma4-v2 src/doc2json_pipeline.py /content/doc2json_pipeline.py
colab exec -s gemma4-v2 --timeout 0 -f scripts/colab_setup_v2.py
colab restart-kernel -s gemma4-v2
colab exec -s gemma4-v2 --timeout 0 -f scripts/train_gemma4_v2_sota.py
```
