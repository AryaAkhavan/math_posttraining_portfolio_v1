#!/usr/bin/env bash
#SBATCH --job-name=mpt_main_continued_sft_retry
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

source slurm/common.sh

if [[ -z "${MPT_EXECUTION_MANIFEST:-}" ]]; then
  echo "Set MPT_EXECUTION_MANIFEST to the frozen source manifest" >&2
  exit 1
fi
if [[ -z "${MPT_COMPUTE_MATCH_SECONDS:-}" ]]; then
  echo "Set MPT_COMPUTE_MATCH_SECONDS to all main-GRPO allocated seconds" >&2
  exit 1
fi

.venv/bin/python scripts/execution_manifest.py verify \
  --manifest "$MPT_EXECUTION_MANIFEST"
.venv/bin/python scripts/verify_execution_inputs.py \
  --config configs/main_comparison.json \
  --phase main_continued_sft_retry \
  --output "artifacts/input_integrity_main_continued_sft_retry_${SLURM_JOB_ID}.json"
.venv/bin/python scripts/train_sft.py \
  --config configs/main_comparison.json \
  --data data/main_continued_sft_train.jsonl \
  --source-adapter checkpoints/main_sft/final_adapter \
  --allocation-start-epoch "$MPT_SLURM_JOB_START_EPOCH" \
  --allocation-end-epoch "$MPT_SLURM_JOB_END_EPOCH" \
  --target-allocation-seconds "$MPT_COMPUTE_MATCH_SECONDS" \
  --output-dir checkpoints/main_continued_sft_retry
