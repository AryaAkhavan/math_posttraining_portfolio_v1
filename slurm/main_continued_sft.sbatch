#!/usr/bin/env bash
#SBATCH --job-name=mpt_main_continued_sft
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:25:00
#SBATCH --output=logs/%x-%j.out

source slurm/common.sh

if [[ -z "${MPT_COMPUTE_MATCH_SECONDS:-}" ]]; then
  echo "Set MPT_COMPUTE_MATCH_SECONDS to the main GRPO allocated seconds" >&2
  exit 1
fi

.venv/bin/python scripts/train_sft.py \
  --config configs/main_comparison.json \
  --data data/main_continued_sft_train.jsonl \
  --source-adapter checkpoints/main_sft/final_adapter \
  --wall-clock-budget-seconds "$MPT_COMPUTE_MATCH_SECONDS" \
  --output-dir checkpoints/main_continued_sft
