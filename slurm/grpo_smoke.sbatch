#!/usr/bin/env bash
#SBATCH --job-name=mpt1_grpo_smoke
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out

source slurm/common.sh
.venv/bin/python scripts/train_grpo.py \
  --sft-adapter checkpoints/sft_smoke/final_adapter \
  --signal-predictions results/reward_signal_original/predictions.jsonl \
  --output-dir checkpoints/grpo_smoke
