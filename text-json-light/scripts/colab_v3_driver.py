#!/usr/bin/env python3
"""Colab v3 master driver: runs Setup -> SFT -> Hard-Mined GRPO -> Full Eval in clean subprocesses.

Streams every line to both stdout and `/content/v3_driver.log` so progress can be monitored
remotely via `colab download`. Writes `/content/v3_DONE.json` when finished.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

LOG_PATH = Path("/content/v3_driver.log")
STATUS_PATH = Path("/content/v3_status.json")
DONE_PATH = Path("/content/v3_DONE.json")
OUT_ROOT = Path("/content/gemma4_doc2json_v3_outputs")


def write_status(stage: str, state: str, extra: dict | None = None) -> None:
    payload = {"stage": stage, "state": state, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if extra:
        payload.update(extra)
    STATUS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def run_step(name: str, cmd: list[str], env_extra: dict[str, str] | None = None) -> int:
    t0 = time.time()
    banner = f"\n{'='*70}\n[DRIVER] START {name}: {' '.join(cmd)}\n{'='*70}\n"
    print(banner, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as lf:
        lf.write(banner)
        lf.flush()
        write_status(name, "running")
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["HF_HUB_DISABLE_XET"] = "1"
        if env_extra:
            env.update(env_extra)
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lf.write(line)
            lf.flush()
        rc = proc.wait()
        elapsed = round((time.time() - t0) / 60.0, 2)
        footer = f"\n[DRIVER] END {name}: rc={rc} ({elapsed} min)\n"
        print(footer, flush=True)
        lf.write(footer)
        lf.flush()
        write_status(name, "ok" if rc == 0 else "failed", {"rc": rc, "minutes": elapsed})
        return rc


def main() -> None:
    t_all = time.time()
    LOG_PATH.write_text(f"[DRIVER] Starting v3 Max pipeline at {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}\n", encoding="utf-8")
    if DONE_PATH.exists():
        DONE_PATH.unlink()

    results: dict[str, int] = {}

    # 1. Environment install
    results["setup"] = run_step("setup", [sys.executable, "/content/colab_setup_v2.py"])
    if results["setup"] != 0:
        DONE_PATH.write_text(json.dumps({"status": "failed_setup", "results": results}, indent=2))
        sys.exit(results["setup"])

    # 2. Stage 1: Full-BF16 High-Resolution Multi-Epoch SFT (fresh CUDA process)
    results["sft"] = run_step("sft", [sys.executable, "/content/train_gemma4_v3_max.py", "--stage", "sft"])
    if results["sft"] != 0:
        DONE_PATH.write_text(json.dumps({"status": "failed_sft", "results": results}, indent=2))
        sys.exit(results["sft"])

    # 3. Stage 2: Hard-Example-Mined Full-Res 6-Reward Vision GRPO (fresh CUDA process)
    # Non-fatal if GRPO errors: Stage 3 will still evaluate Stage 1 SFT + Best-of-5!
    results["grpo"] = run_step("grpo", [sys.executable, "/content/train_gemma4_v3_max.py", "--stage", "grpo"])

    # 4. Stage 3: Full 3-Tier Eval (Stage-1 Greedy vs Stage-2 GRPO Greedy vs Best-of-5 Consensus)
    results["eval"] = run_step("eval", [sys.executable, "/content/train_gemma4_v3_max.py", "--stage", "eval"])

    # 5. Archive winning LoRA adapter for fast download
    winner_dir = OUT_ROOT / "v3_final_winner_lora"
    if not winner_dir.exists() and (OUT_ROOT / "v3_stage1_sft_lora").exists():
        winner_dir = OUT_ROOT / "v3_stage1_sft_lora"
    if winner_dir.exists():
        zip_base = Path("/content/v3_final_winner_lora")
        if zip_base.with_suffix(".zip").exists():
            zip_base.with_suffix(".zip").unlink()
        shutil.make_archive(str(zip_base), "zip", str(winner_dir))
        print(f"[DRIVER] Archived {winner_dir} -> {zip_base}.zip", flush=True)

    total_min = round((time.time() - t_all) / 60.0, 2)
    summary = {
        "status": "ok" if results.get("eval") == 0 else "partial",
        "results": results,
        "total_minutes": total_min,
        "has_winner_zip": Path("/content/v3_final_winner_lora.zip").exists(),
        "has_report": (OUT_ROOT / "v3_training_report.json").exists(),
    }
    DONE_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_status("done", summary["status"], summary)
    print(f"\n[DRIVER] ALL V3 STAGES COMPLETE in {total_min} min! {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
