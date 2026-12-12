#!/usr/bin/env bash
#SBATCH --job-name=mpt_main_grpo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:25:00
#SBATCH --output=logs/%x-%j.out

source slurm/common.sh
.venv/bin/python scripts/train_grpo.py \
  --config configs/main_comparison.json \
  --data data/main_grpo_train.jsonl \
  --sft-adapter checkpoints/main_sft/final_adapter \
  --output-dir checkpoints/main_grpo
