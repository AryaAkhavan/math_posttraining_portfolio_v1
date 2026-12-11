#!/usr/bin/env bash
#SBATCH --job-name=mpt1_baseline
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:35:00
#SBATCH --output=logs/%x-%j.out

source slurm/common.sh
.venv/bin/python scripts/evaluate.py \
  --mode baseline \
  --output-dir results/baseline_original

