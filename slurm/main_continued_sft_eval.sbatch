#!/usr/bin/env bash
#SBATCH --job-name=mpt_main_continued_sft_eval
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

source slurm/common.sh
.venv/bin/python scripts/execution_manifest.py verify \
  --manifest "${MPT_EXECUTION_MANIFEST:?Set MPT_EXECUTION_MANIFEST}"
.venv/bin/python scripts/verify_execution_inputs.py \
  --config configs/main_comparison.json \
  --phase main_continued_sft_eval \
  --output "artifacts/input_integrity_main_continued_sft_eval_${SLURM_JOB_ID}.json"
.venv/bin/python scripts/evaluate.py \
  --mode baseline \
  --config configs/main_comparison.json \
  --ids-file data/main_validation_ids.json \
  --adapter checkpoints/main_continued_sft_retry/final_adapter \
  --allocation-end-epoch "$MPT_SLURM_JOB_END_EPOCH" \
  --output-dir results/main_continued_sft
