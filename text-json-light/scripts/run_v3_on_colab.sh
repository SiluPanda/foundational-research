#!/usr/bin/env bash
# End-to-end Colab Pro+ A100 launcher for Gemma 4 E4B v3 Maximum-Accuracy training.
# Run from your local macOS terminal (direct WebSocket access to Colab kernels).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
SESSION="${COLAB_SESSION:-doc2json-v3}"
GPU="${COLAB_GPU:-A100}"
OUT_LOCAL="${PROJECT_DIR}/results/v3"
ADAPTER_LOCAL="${PROJECT_DIR}/v3_final_winner_lora"

cleanup() {
  echo ">>> Stopping Colab session '${SESSION}' to avoid idle compute-unit burn..."
  colab stop -s "${SESSION}" || true
}
trap cleanup EXIT

echo ">>> [1/5] Provisioning Colab Pro+ ${GPU} runtime (${SESSION})..."
colab new -s "${SESSION}" --gpu "${GPU}"

echo ">>> [2/5] Uploading v3 setup, pipeline, and training scripts..."
colab upload -s "${SESSION}" "${PROJECT_DIR}/scripts/colab_setup_v2.py" /content/colab_setup_v2.py
colab upload -s "${SESSION}" "${PROJECT_DIR}/src/doc2json_pipeline.py" /content/doc2json_pipeline.py
colab upload -s "${SESSION}" "${PROJECT_DIR}/scripts/train_gemma4_v3_max.py" /content/train_gemma4_v3_max.py

echo ">>> [3/5] Installing Unsloth + Gemma 4 + XGrammar environment on ${GPU}..."
colab exec -s "${SESSION}" --timeout 0 -f "${PROJECT_DIR}/scripts/colab_setup_v2.py"

echo ">>> [4/5] Running v3 Stage 1 (Full-BF16 SFT) -> Stage 2 (Hard-Mined 6-Reward GRPO) -> Stage 3 (Greedy + Best-of-5 Eval)..."
colab restart-kernel -s "${SESSION}"
colab exec -s "${SESSION}" --timeout 0 --env HF_HUB_DISABLE_XET=1 -f "${PROJECT_DIR}/scripts/train_gemma4_v3_max.py"

echo ">>> [5/5] Downloading v3 reports, plots, predictions, and winning LoRA adapter..."
mkdir -p "${OUT_LOCAL}" "${ADAPTER_LOCAL}"
for fname in \
  v3_training_report.json \
  v3_eval_predictions.json \
  v3_loss_curve.png \
  v3_grpo_reward_curve.png \
  v3_progression_scoreboard.png \
  v3_13source_breakdown.png; do
  colab download -s "${SESSION}" "/content/gemma4_doc2json_v3_outputs/${fname}" "${OUT_LOCAL}/${fname}" || true
done

# Package winning LoRA adapter as a single archive on Colab and download cleanly
echo 'import shutil; shutil.make_archive("/content/v3_final_winner_lora", "zip", "/content/gemma4_doc2json_v3_outputs/v3_final_winner_lora")' \
  | colab exec -s "${SESSION}" --timeout 120
colab download -s "${SESSION}" /content/v3_final_winner_lora.zip "${PROJECT_DIR}/v3_final_winner_lora.zip"
unzip -o "${PROJECT_DIR}/v3_final_winner_lora.zip" -d "${ADAPTER_LOCAL}" >/dev/null
rm -f "${PROJECT_DIR}/v3_final_winner_lora.zip"

echo ">>> DONE! v3 results saved to ${OUT_LOCAL} and adapter to ${ADAPTER_LOCAL}."
