#!/usr/bin/env bash
#SBATCH --job-name=mpt1_sft_smoke
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:25:00
#SBATCH --output=logs/%x-%j.out

source slurm/common.sh

.venv/bin/python scripts/train_sft.py \
  --output-dir checkpoints/sft_smoke \
  --stop-after-step 5

.venv/bin/python scripts/train_sft.py \
  --output-dir checkpoints/sft_smoke \
  --resume-from-checkpoint checkpoints/sft_smoke/checkpoint-5 \
  --verify-reload

