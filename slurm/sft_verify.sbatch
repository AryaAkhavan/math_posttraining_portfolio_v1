#!/usr/bin/env bash
#SBATCH --job-name=mpt1_sft_verify
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x-%j.out

source slurm/common.sh
.venv/bin/python scripts/verify_sft_artifact.py
