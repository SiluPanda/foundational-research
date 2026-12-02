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
