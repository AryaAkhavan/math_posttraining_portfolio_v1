#!/usr/bin/env bash
#SBATCH --job-name=mpt_post_sft_signal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out

source slurm/common.sh
.venv/bin/python scripts/evaluate.py \
  --mode signal \
  --config configs/followup.json \
  --ids-file data/post_sft_signal_train_ids.json \
  --adapter checkpoints/main_sft/final_adapter \
  --output-dir results/post_sft_signal
