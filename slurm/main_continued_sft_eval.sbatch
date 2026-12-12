#!/usr/bin/env bash
#SBATCH --job-name=mpt_main_continued_sft_eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:35:00
#SBATCH --output=logs/%x-%j.out

source slurm/common.sh
.venv/bin/python scripts/evaluate.py \
  --mode baseline \
  --config configs/main_comparison.json \
  --ids-file data/main_validation_ids.json \
  --adapter checkpoints/main_continued_sft/final_adapter \
  --output-dir results/main_continued_sft
