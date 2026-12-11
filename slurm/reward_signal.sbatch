#!/usr/bin/env bash
#SBATCH --job-name=mpt1_reward_signal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:55:00
#SBATCH --output=logs/%x-%j.out

source slurm/common.sh
.venv/bin/python scripts/evaluate.py \
  --mode signal \
  --output-dir results/reward_signal_original

