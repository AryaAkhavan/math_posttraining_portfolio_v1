#!/usr/bin/env bash
#SBATCH --job-name=mpt_main_sft
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out

source slurm/common.sh
.venv/bin/python scripts/train_sft.py \
  --config configs/followup.json \
  --data data/sft_train.jsonl \
  --output-dir checkpoints/main_sft \
  --verify-reload
