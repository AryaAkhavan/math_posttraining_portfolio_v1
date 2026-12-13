#!/usr/bin/env bash
#SBATCH --job-name=mpt_main_grpo_eval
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
  --phase main_grpo_eval \
  --output "artifacts/input_integrity_main_grpo_eval_${SLURM_JOB_ID}.json"
.venv/bin/python scripts/verify_adapter_hash.py \
  --adapter checkpoints/main_grpo_resume_246/final_adapter \
  --expected-sha256 1bc0d8d75a2c6b21e2fbb8fbd01ed3805ef7b7c033dd7ac266032d9c3681c17c \
  --output "artifacts/adapter_integrity_main_grpo_eval_${SLURM_JOB_ID}.json"
.venv/bin/python scripts/evaluate.py \
  --mode baseline \
  --config configs/main_comparison.json \
  --ids-file data/main_validation_ids.json \
  --adapter checkpoints/main_grpo_resume_246/final_adapter \
  --allocation-end-epoch "$MPT_SLURM_JOB_END_EPOCH" \
  --output-dir results/main_grpo
