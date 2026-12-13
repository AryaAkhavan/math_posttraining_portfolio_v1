#!/usr/bin/env bash
#SBATCH --job-name=mpt_main_grpo_resume_246
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out

source slurm/common.sh
if [[ -z "${MPT_EXECUTION_MANIFEST:-}" ]]; then
  echo "Set MPT_EXECUTION_MANIFEST to the frozen source manifest" >&2
  exit 1
fi
.venv/bin/python scripts/execution_manifest.py verify \
  --manifest "$MPT_EXECUTION_MANIFEST"
.venv/bin/python scripts/verify_execution_inputs.py \
  --config configs/main_comparison.json \
  --phase main_grpo_resume_246 \
  --output "artifacts/input_integrity_main_grpo_resume_246_${SLURM_JOB_ID}.json"
.venv/bin/python scripts/train_grpo.py \
  --config configs/main_comparison.json \
  --data data/main_grpo_train.jsonl \
  --sft-adapter checkpoints/main_sft/final_adapter \
  --resume-from-checkpoint checkpoints/main_grpo_resume/checkpoint-246 \
  --prior-summary checkpoints/main_grpo_resume/summary.json \
  --allocation-start-epoch "$MPT_SLURM_JOB_START_EPOCH" \
  --allocation-end-epoch "$MPT_SLURM_JOB_END_EPOCH" \
  --output-dir checkpoints/main_grpo_resume_246
