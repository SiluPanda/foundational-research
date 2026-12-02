#!/usr/bin/env python3
"""Fast CUDA-graph 45-doc evaluation of the saved Stage-2 GRPO adapter + final packaging."""

from __future__ import annotations

import unsloth  # Import before transformers/peft
import gc
import json
import random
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
)

SEED = 3407
OUT_ROOT = Path("/content/run_artifacts_v2")
STAGE2_ADAPTER_DIR = OUT_ROOT / "v2_stage2_grpo_lora"
GRPO_STATE_FILE = Path("/content/trainer_v2_grpo/checkpoint-14/trainer_state.json")
ARCHIVE_PATH = Path("/content/gemma4_v2_final_with_grpo.tar.gz")
MAX_IMAGE_SIDE = 1024
MAX_JSON_CHARS = 2600


def _json_len_ok(target: dict[str, Any]) -> bool:
    return len(json.dumps(target, ensure_ascii=False)) <= MAX_JSON_CHARS


def build_iam_composed_notes(hf_split: Any, n_pages: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    records, idx, total = [], 0, len(hf_split)
    while len(records) < n_pages and idx + 3 <= total:
        n_lines = rng.choice([3, 4, 4, 5])
        chunk = [hf_split[i] for i in range(idx, min(idx + n_lines, total))]
        idx += len(chunk)
        target = normalize_iam_handwritten_note([row["text"] for row in chunk])
        if not has_extracted_content(target):
            continue
        img = compose_iam_note_page([row["image"] for row in chunk], target_width=1024, ruled=(len(records) % 2 == 1))
        records.append({"image": prepare_image(img, MAX_IMAGE_SIDE), "target": target, "source": "iam_handwritten_note", "benchmark_group": "v1_core"})
    return records


def load_test_45() -> list[dict]:
    from datasets import load_dataset
    n_val, n_test = 3, 5

    def _conv(hf_split, fn, src, grp, cnt):
        idxs = list(range(len(hf_split)))
        random.Random(SEED).shuffle(idxs)
        out = []
        for i in idxs:
            row = hf_split[i]
            t = fn(row)
            if not has_extracted_content(t) or not _json_len_ok(t):
                continue
            out.append({"image": prepare_image(row["image"], MAX_IMAGE_SIDE), "target": t, "source": src, "benchmark_group": grp})
            if len(out) >= cnt:
                break
        return out

    def _strat_te(hf_split, fn, src, grp):
        by_t: dict[str, list[dict]] = defaultdict(list)
        for row in hf_split:
            t = fn(row)
            if not has_extracted_content(t) or not _json_len_ok(t):
                continue
            by_t[t["document_type"]].append({"image": prepare_image(row["image"], MAX_IMAGE_SIDE), "target": t, "source": src, "benchmark_group": grp})
        if len(by_t) <= 2:
            pool = [x for g in by_t.values() for x in g]
            random.Random(SEED).shuffle(pool)
            return pool[:n_test]
        te = []
        for dt in sorted(by_t):
            g = by_t[dt]
            random.Random(SEED).shuffle(g)
            if len(g) >= 4:
                te.append(g[0])
        return te[:n_test]

    inv = _conv(load_dataset("katanaml-org/invoices-donut-data-v1", split="test"), normalize_printed_invoice, "printed_invoice", "v1_core", n_test)
    cord = _conv(load_dataset("naver-clova-ix/cord-v2", split="test"), normalize_cord_receipt, "printed_receipt", "v1_core", n_test)
    hw = _strat_te(load_dataset("hyperbots-inc/synthetic-handwritten-forms", split="test"), normalize_handwritten_form, "handwritten_form", "v1_core")
    iam = build_iam_composed_notes(load_dataset("Teklia/IAM-line", split="test"), n_test, SEED + 2)
    funsd = _conv(load_dataset("davidle7/funsd-json", split="test"), normalize_funsd_form, "mixed_scanned_form", "v1_core", n_test)
    gnhk = _conv(load_dataset("radhakrishnadeshpande/gnhk-pagelevel", split="test"), normalize_gnhk_page, "gnhk_camera_handwriting", "v2_ext", n_val + n_test)[n_val : n_val + n_test]
    fax = _strat_te(load_dataset("hyperbots-inc/synthetic-fax-forms", split="test"), normalize_handwritten_form, "fax_handwritten_form", "v2_ext")
    scan = _strat_te(load_dataset("hyperbots-inc/synthetic-bad-scans", split="test"), normalize_bad_scan, "degraded_bad_scan", "v2_ext")
    tbl = _strat_te(load_dataset("hyperbots-inc/synthetic-table-gridlines", split="test"), normalize_table_gridlines, "complex_gridline_table", "v2_ext")
    return inv + cord + hw + iam + funsd + gnhk + fax + scan + tbl


def main() -> None:
    t0 = time.time()
    torch._dynamo.config.recompile_limit = 64
    s1_eval = json.loads((OUT_ROOT / "stage1_eval_checkpoint.json").read_text())
    grpo_hist = json.loads(GRPO_STATE_FILE.read_text()).get("log_history", []) if GRPO_STATE_FILE.exists() else []
    print(f"Loaded Stage-1 eval & GRPO history ({len(grpo_hist)} entries)", flush=True)

    test_45 = load_test_45()

    from unsloth import FastVisionModel, get_chat_template
    import xgrammar as xgr

    model, processor = FastVisionModel.from_pretrained(
        model_name=str(STAGE2_ADAPTER_DIR),
        max_seq_length=2560,
        load_in_4bit=True,
    )
    processor = get_chat_template(processor, "gemma-4")
    if hasattr(processor, "image_processor") and hasattr(processor.image_processor, "max_soft_tokens"):
        processor.image_processor.max_soft_tokens = 560
    FastVisionModel.for_inference(model)

    text_cfg = getattr(model.config, "text_config", model.config)
    vocab_size = int(getattr(text_cfg, "vocab_size", len(processor.tokenizer)))
    tok_info = xgr.TokenizerInfo.from_huggingface(processor.tokenizer, vocab_size=vocab_size)
    compiled = xgr.GrammarCompiler(tok_info).compile_json_schema(json.dumps(DOC2JSON_JSON_SCHEMA))

    tok = processor.tokenizer
    eos_ids = [int(tok.eos_token_id)] if isinstance(tok.eos_token_id, int) else [int(x) for x in (tok.eos_token_id or [])]
    turn_end = tok.convert_tokens_to_ids("<turn|>")
    if isinstance(turn_end, int) and turn_end >= 0 and turn_end not in eos_ids:
        eos_ids.append(turn_end)

    def gen_one(img, use_xgr=False):
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": EXTRACTION_INSTRUCTION}]}]
        try:
            txt = processor.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            txt = processor.apply_chat_template(msgs, add_generation_prompt=True)
        inp = processor(img, txt, add_special_tokens=False, return_tensors="pt").to("cuda")
        kw: dict[str, Any] = dict(max_new_tokens=1280, do_sample=False, eos_token_id=eos_ids, use_cache=True)
        if use_xgr:
            kw["logits_processor"] = [xgr.contrib.hf.LogitsProcessor(compiled)]
        plen = inp["input_ids"].shape[1]
        with torch.inference_mode():
            out = model.generate(**inp, **kw)
        return processor.decode(out[0][plen:], skip_special_tokens=True).strip()

    uncon_preds, final_preds, fallbacks = [], [], []
    te0 = time.time()
    print("=== Fast CUDA-Graph Eval of Stage-2 GRPO on 45 Held-Out Docs ===", flush=True)
    for i, rec in enumerate(test_45):
        raw = gen_one(rec["image"], use_xgr=False)
        uncon_preds.append(raw)
        ok, parsed = parse_json_output(raw)
        valid = ok and parsed is not None and set(parsed.keys()) == set(REQUIRED_TOP_LEVEL_KEYS) and parsed.get("writing_style") in ("printed", "handwritten", "mixed")
        if valid:
            final_preds.append(raw)
        else:
            fallbacks.append(i)
            print(f"  [XGRAMMAR FALLBACK] doc #{i} ({rec['source']})...", flush=True)
            final_preds.append(gen_one(rec["image"], use_xgr=True))
        if (i + 1) % 9 == 0 or (i + 1) == len(test_45):
            torch.cuda.empty_cache()
            print(f"  Stage2-GRPO {i+1}/45 ({time.time()-te0:.1f}s | fallbacks={len(fallbacks)})", flush=True)

    golds = [r["target"] for r in test_45]
    srcs = [r["source"] for r in test_45]
    s2_eval = {
        "unconstrained_25": evaluate_batch(uncon_preds[:25], golds[:25], sources=srcs[:25]),
        "xgrammar_25": evaluate_batch(final_preds[:25], golds[:25], sources=srcs[:25]),
        "unconstrained_45": evaluate_batch(uncon_preds, golds, sources=srcs),
        "xgrammar_45": evaluate_batch(final_preds, golds, sources=srcs),
        "fallback_indices": fallbacks,
        "final_preds_45": final_preds,
        "uncon_preds_45": uncon_preds,
    }
    print("\n--- Stage2-GRPO v1Bench25 (UNCONSTRAINED) ---\n", json.dumps(s2_eval["unconstrained_25"], indent=2), flush=True)
    print("\n--- Stage2-GRPO v1Bench25 (FAST-PATH + XGRAMMAR) ---\n", json.dumps(s2_eval["xgrammar_25"], indent=2), flush=True)
    print("\n--- Stage2-GRPO v2Bench45 (FAST-PATH + XGRAMMAR) ---\n", json.dumps(s2_eval["xgrammar_45"], indent=2), flush=True)

    # Objective winner selection
    s1_sc = s1_eval["xgrammar_45"]["overall_soft_f1"] + 0.05 * s1_eval["xgrammar_45"]["strict_json_rate"]
    s2_sc = s2_eval["xgrammar_45"]["overall_soft_f1"] + 0.05 * s2_eval["xgrammar_45"]["strict_json_rate"]
    winner = "stage2_grpo" if s2_sc >= s1_sc else "stage1_sft"
    win_eval = s2_eval if winner == "stage2_grpo" else s1_eval
    print(f"\n=== FINAL WINNER: {winner} (Stage1={s1_sc:.4f} vs Stage2={s2_sc:.4f}) ===", flush=True)

    # Plot GRPO verifiable reward curve
    r_steps = [x["step"] for x in grpo_hist if "reward" in x]
    r_vals = [x["reward"] for x in grpo_hist if "reward" in x]
    if r_steps:
        plt.figure(figsize=(8.5, 4.2), dpi=150)
        plt.plot(r_steps, r_vals, marker="o", linewidth=2, label="Mean Verifiable Reward")
        plt.xlabel("GRPO Step")
        plt.ylabel("Total Verifiable Reward")
        plt.title("Stage-2 Vision GRPO Reward Curve (JSON + F1 + Arithmetic + Anti-Duplication)")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(OUT_ROOT / "v2_grpo_reward_curve.png")
        plt.close()

    # Update report & predictions
    rep_path = OUT_ROOT / "v2_training_report.json"
    rep = json.loads(rep_path.read_text()) if rep_path.exists() else {}
    rep["winner"] = winner
    rep["stage2_grpo"] = {
        "status": "ok",
        "grpo_steps": 14,
        "peak_vram_gb": 13.47,
        "unconstrained_25": s2_eval["unconstrained_25"],
        "xgrammar_25": s2_eval["xgrammar_25"],
        "unconstrained_45": s2_eval["unconstrained_45"],
        "xgrammar_45": s2_eval["xgrammar_45"],
        "fallback_indices": fallbacks,
        "log_history": grpo_hist,
    }
    rep_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")

    detailed = []
    for idx, (rec, raw_out, raw_u) in enumerate(zip(test_45, win_eval["final_preds_45"], win_eval["uncon_preds_45"])):
        ok, parsed = parse_json_output(raw_out)
        m = compute_record_metrics(parsed, rec["target"])
        detailed.append(
            {
                "index": idx,
                "benchmark_group": rec["benchmark_group"],
                "source": rec["source"],
                "writing_style": rec["target"]["writing_style"],
                "used_xgrammar_fallback": idx in win_eval["fallback_indices"],
                "strict_json": ok,
                "exact_f1": round(m["exact_f1"], 4),
                "soft_f1": round(m["soft_f1"], 4),
                "gold": rec["target"],
                "prediction_raw": raw_out,
                "unconstrained_raw": raw_u,
            }
        )
    (OUT_ROOT / "v2_eval_predictions.json").write_text(json.dumps(detailed, indent=2, ensure_ascii=False), encoding="utf-8")

    with tarfile.open(ARCHIVE_PATH, "w:gz") as tar:
        tar.add(OUT_ROOT, arcname="gemma4_v2_sota_output")
    print(f"DONE in {(time.time()-t0)/60:.1f} min! Saved -> {ARCHIVE_PATH} ({ARCHIVE_PATH.stat().st_size/1024**2:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
