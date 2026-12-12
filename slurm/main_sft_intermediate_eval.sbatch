#!/usr/bin/env bash
#SBATCH --job-name=mpt_main_sft_intermediate_eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x-%j.out

source slurm/common.sh

case "${MPT_SFT_CHECKPOINT_STEP:-}" in
  32|64|96) ;;
  *)
    echo "Set MPT_SFT_CHECKPOINT_STEP to 32, 64, or 96" >&2
    exit 1
    ;;
esac

.venv/bin/python scripts/evaluate.py \
  --mode baseline \
  --config configs/followup.json \
  --ids-file data/baseline_validation_ids.json \
  --adapter "checkpoints/main_sft/checkpoint-${MPT_SFT_CHECKPOINT_STEP}" \
  --output-dir "results/main_sft_checkpoint_${MPT_SFT_CHECKPOINT_STEP}"
