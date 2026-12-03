# Three-Round Deep Review Log (Datasets, Training Loop, & Evaluation)

Before starting GPU training on Colab Pro+, we ran three structured review rounds against live Hugging Face dataset rows, Unsloth Zoo's `vision_utils.py`, and Gemma 4's `chat_template.jinja`.

---

## Round 1 — Dataset Quality, Coverage & Schema Consistency Audit

| Finding | Impact Before Fix | Fix Implemented |
| :--- | :--- | :--- |
| **1A. Hidden internal keys vs. visible form labels** in `hyperbots-inc/synthetic-handwritten-forms` | Target JSON used `f["key"]` (e.g. `address`) instead of the visible printed label (`Residential Address`), conflicting with `checkboxes` and `FUNSD` and hurting generalization to unseen forms. | Switched `normalize_handwritten_form` to use visible printed labels (`f["label"]`) consistently across fields and checkboxes. |
| **1B. Missing real photographed receipts & real human cursive handwriting** | Printed data came only from synthetic PDF invoices, and handwriting came only from rendered fonts (`Bradley Hand`, `Snell Roundhand`, etc.). | Added **`naver-clova-ix/cord-v2`** (real photographed store receipts with complete line items + totals) and **`Teklia/IAM-line`** (writer-disjoint real human cursive pen strokes composed 3–5 consecutive same-writer lines onto realistic blank/ruled pages). |
| **1C. Unified line-item key schema** | `invoices-donut-data-v1` used `item_desc`/`item_qty`/`item_gross_worth` while `cord-v2` used `nm`/`cnt`/`price`. | Mapped both into one shared `line_items` vocabulary: `name`, `quantity`, `unit_price`, `net_worth`, `vat`, `price`, `discount`. |
| **1D. FUNSD linking bug & ordering** | `normalize_funsd_form` linked any target ID without verifying `label == "answer"`, accidentally pulling nested child questions into answers and losing visual reading order. | Filtered strictly to `label == "answer"`, deduplicated targets, and sorted questions/answers by `(y // 12, x)` bounding-box reading order. |
| **1E. Unstratified handwritten split & flat invoice wrappers** | Random split across 100 handwritten forms could omit a form type from test; ~4% of `invoices-donut-data-v1` rows had flat or `gt_parse["None"]` layouts. | Added stratified splitting across all 9 `doc_type` values and full support for nested, flat, and `None`-wrapped invoice structures (verified 100/100 non-empty on live rows). |

---

## Round 2 — Training Loop, Loss Masking & Hardware Optimization Audit

| Finding | Impact Before Fix | Fix Implemented |
| :--- | :--- | :--- |
| **2A. Prompt & image tokens were NOT masked in loss** | Reading `unsloth_zoo/vision_utils.py` revealed `UnslothVisionDataCollator` defaults to `train_on_responses_only=False` on `"messages"` datasets — computing cross-entropy loss on the entire ~180-token instruction every step! | Enabled `train_on_responses_only=True` with Gemma 4's exact verified delimiters (`instruction_part="<|turn>user\n"`, `response_part="<|turn>model\n"`) and `chat_template_kwargs={"enable_thinking": False}`. Added a pre-training batch assertion that decodes supervised tokens to prove 100% JSON-only loss. |
| **2B. Silent `max_seq_length` truncation risk** | `UnslothVisionDataCollator` uses its own `max_seq_length` (independent of `SFTConfig.max_length`). Dense FUNSD/invoice JSON (~900 tokens) + high-res vision tokens (`1120`) + prompt (~180) exceeded `2048` and could truncate closing `}` and `<turn|>`. | Raised `MAX_SEQ_LENGTH = 3072` consistently in `FastVisionModel.from_pretrained`, `UnslothVisionDataCollator`, and `SFTConfig`, plus pre-training length filtering. |
| **2C. Underutilizing Colab Pro+ A100** | v1 hardcoded 4-bit QLoRA and `max_soft_tokens=560` for a 15 GB T4. | Added VRAM-adaptive configuration: on A100/H100 (≥36 GB), runs **full bf16 16-bit LoRA (`load_in_4bit=False`)** with **`max_soft_tokens=1120`** and `1280px` images for razor-sharp cursive handwriting and zero quantization error; auto-scales down cleanly on L4/T4. |
| **2D. Final-step overfitting & deprecation hygiene** | v1 kept the last step unconditionally and used `warmup_ratio` (deprecated in `transformers 5.x`) without explicit `bf16`/`fp16` flags. | Enabled `load_best_model_at_end=True` on `eval_loss`, tuned `learning_rate=1.5e-4` with cosine schedule + `warmup_steps=12`, explicit `bf16`/`fp16`, and explicit `torch.cuda.empty_cache()` between phases. |

---

## Round 3 — Evaluation Metrics, Stopping Robustness & Artifact Packaging Audit

| Finding | Impact Before Fix | Fix Implemented |
| :--- | :--- | :--- |
| **3A. Exact-match metric blind spot on cursive handwriting** | Single-character OCR slips on 8-word handwritten lines collapsed exact F1 from `1.0` to `0.0`, hiding genuine visual OCR progress. | Added **Soft (OCR-aware) Slot F1** alongside **Exact Slot F1**, plus per-writing-style (`printed`, `handwritten`, `mixed`) and per-source (`invoice`, `receipt`, `handwritten_form`, `handwritten_note`, `scanned_form`) breakdowns. |
| **3B. Small 15-sample test set variance** | 15 test documents had high variance (~6.7% per sample). | Expanded held-out evaluation benchmark to **40 balanced documents** (8 per source across all 5 sources) with zero train/val/test leakage. |
| **3C. Nested `cord-v2` values & EOS token stopping** | `cord-v2` occasionally stores list/dict values inside `menu`/`sub_total`, and baseline generation should stop reliably on both `eos_token_id` and Gemma 4's `<turn|>`. | Added recursive `_clean_str` flattening for lists/dicts and explicit multi-EOS stopping (`[eos_token_id, <turn|>]`) with `max_new_tokens=1280`. |
| **3D. Automated Colab Pro+ execution & local artifact capture** | Running manually in browser risks forgotten idle GPUs and uncaptured outputs. | Built standalone `scripts/train_gemma4_doc2json.py` designed for `google-colab-cli`, exporting LoRA weights, JSON reports, predictions, and loss/scoreboard plots into one archive downloaded locally before immediately stopping the VM. |

---

## Round 4 — v3 Maximum-Accuracy Root-Cause Analysis & Post-Training Audit (v2 → v3)

Auditing v2's per-document predictions (`results/v2/v2_eval_predictions.json`) and Stage-2 GRPO logs revealed five concrete accuracy ceilings that v3 systematically resolved:

| Finding | Impact in v2 | Fix Implemented & Verified Impact in v3 |
| :--- | :--- | :--- |
| **4A. Critical label-conflict bug in `normalize_bad_scan`** | `hyperbots-inc/synthetic-bad-scans` contains identical aligned multi-column tables as `synthetic-table-gridlines`, but v2's `normalize_bad_scan` dropped all table rows into empty `line_items: []`, actively teaching the model to ignore tables (`complex_gridline_table` collapsed to `45.26%` Soft F1). | Implemented `_extract_aligned_table_from_text()` and `_extract_hyperbots_line_items()` uniformly across all Hyperbots normalizers (verified `0/125` row-count mismatches on live rows). **`complex_gridline_table` jumped from `45.26%` → `100.00%` (+54.74 pp)** and **`degraded_bad_scan` jumped from `85.19%` → `98.83%` (+13.64 pp)**, while also scoring **`87.56%` (+4.57 pp)** even under legacy v2 gold. |
| **4B. 4-bit QLoRA quantization noise, `560`-token visual bottleneck, and undertrained SFT (`0.735` epochs)** | Running on a 15 GB T4 forced 4-bit quantization, `max_soft_tokens=560`, `r=32`, and early stopping at 150 steps before dense FUNSD/GNHK layouts converged. | Trained on Colab Pro+ NVIDIA L4 (`22.03 GB`) in **Full BF16 (`load_in_4bit=False`)** with **`r=64 / alpha=128` rsLoRA (`193.3M` params)**, verified **`1,120` Gemma 4 vision soft tokens** at `1280px`, and **2.0 full epochs (`406` steps, `best eval_loss = 0.0964`)**. **FUNSD jumped `57.55% → 70.80%` (+13.25 pp)** and **GNHK jumped `78.14% → 83.24%` (+5.10 pp)** after Stage-1 alone. |
| **4C. Stress-document coverage gaps** | v2 lacked overlapping ink stamps, 5–6pt fine print, rotated/marginal layouts, and subtotal/deposit/payable disambiguation traps. | Expanded from **9 → 13 ungated datasets** (`2,433` balanced train views with perspective warp + paper grain augmentations), adding `synthetic-stamped-documents`, `synthetic-fine-print`, `synthetic-rotated-text`, and `synthetic-invoice-totals` — achieving **`100.0%`, `100.0%`, `98.6%`, and `100.0%`** respectively on held-out test docs. |
| **4D. v2 Stage-2 GRPO produced `0.000` net lift (`G=2`, `50%` truncation, blurry `640px`, `grad_norm=5900`, base-model KL pull)** | With PEFT LoRA in TRL `GRPOTrainer`, `beta > 0` disables the adapter to compute `ref_per_token_logps`, pulling Stage-1 SFT weights back toward the un-finetuned base Gemma 4 model; combined with `G=2` and `448`-token clipping, RL could not improve SFT. | Mined the **`42` hardest Stage-1 training docs** (mean F1 `0.7098`) + `16` anchors; ran **24 Dr.GRPO steps** (`G=4`, `max_comp=768`, `1024px`, **`GRPO_BETA=0.0`**, `GRPO_LR=8e-6`, `max_grad_norm=0.5`, **6 verifiable rewards**). Achieved **`0.0%` truncation** and stable `grad_norm` (`0.39–7.82`) in **`11.88 min`**, strictly lifting **`fax_handwritten_form` (`93.55% → 96.94%`, +3.39 pp)**, **`gnhk_camera_handwriting` (`83.24% → 84.10%`, +0.86 pp)**, **`mixed_scanned_form` (`70.80% → 71.48%`, +0.68 pp)**, **`iam_handwritten_note` (`97.07% → 97.12%`)**, **45-doc Soft F1 (`92.94% → 93.50%`)**, and **65-doc Soft F1 (`95.01% → 95.39%`)** with zero regression on all five `100.0%` sources. |
| **4E. Inference-time Best-of-5 Consensus vs. Greedy Calibration** | Needed to verify whether sampling `N=5` candidates + arithmetic-verified majority consensus improves over single-pass greedy decoding. | Benchmarked Best-of-5 on all 65 held-out docs (`94.95%` Soft F1, `0` slots polished vs. `95.01%` single-pass Greedy), proving the Full-BF16 adapter is strongly calibrated and single-pass greedy decoding is both faster (`5×`) and strictly higher accuracy (`0/65` XGrammar fallbacks needed). |
