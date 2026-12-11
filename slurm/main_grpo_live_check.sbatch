#!/usr/bin/env bash
#SBATCH --job-name=mpt_main_grpo_live_check
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:25:00
#SBATCH --output=logs/%x-%j.out

source slurm/common.sh
.venv/bin/python scripts/train_grpo.py \
  --config configs/followup.json \
  --data data/grpo_live_check_train.jsonl \
  --sft-adapter checkpoints/main_sft/final_adapter \
  --output-dir checkpoints/main_grpo_live_check
