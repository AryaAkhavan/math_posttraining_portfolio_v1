# Executing the prepared main comparison

Status: prepared, not authorized or launched. These commands preserve the existing original and main-SFT endpoints and run only the two continuation arms plus their endpoint evaluations.

## Fixed boundary

- Both arms load `checkpoints/main_sft/final_adapter`; the expected adapter digest is asserted before either optimizer starts.
- `data/main_grpo_train.jsonl` contains 256 TRAIN prompts sampled uniformly without replacement with seed 43.
- `data/main_continued_sft_train.jsonl` is a seed-44 permutation of all 7,217 TRAIN rows.
- Endpoint jobs use `data/main_validation_ids.json`, the existing prompt and parser, deterministic decoding, and a 1,024-token cap.
- The official test split stays unopened. The 32-update feasibility adapter is not an input to either arm.

The static maximum is 120 one-GPU minutes: 25 minutes for each continuation and 35 minutes for each endpoint. With 6,659 seconds already recorded, the worst-case cumulative allocation is 13,859 seconds, leaving 541 seconds under the 14,400-second ceiling. Failed allocations also count, so do not retry automatically.

## Sequential commands

Adapt account, partition, and scratch values to the cluster. Submit only one project job at a time.

```bash
export MPT_SCRATCH_DIR=/path/to/writable/scratch/math-posttraining
export SLURM_ACCOUNT=your-project-account
export SLURM_PARTITION=your-gpu-partition

.venv/bin/python scripts/prepare_data.py
.venv/bin/python scripts/gpu_budget.py initialize \
  --config configs/main_comparison.json

sbatch --account="$SLURM_ACCOUNT" --partition="$SLURM_PARTITION" \
  --export=ALL,MPT_SCRATCH_DIR="$MPT_SCRATCH_DIR" slurm/main_grpo.sbatch
.venv/bin/python scripts/gpu_budget.py record \
  --config configs/main_comparison.json --phase main_grpo --job-id GRPO_JOB_ID
```

Read the completed GRPO allocation from the append-only ledger, then give that exact target to the continued-SFT job:

```bash
export MPT_COMPUTE_MATCH_SECONDS=$(
  .venv/bin/python -c 'import json; x=json.load(open("artifacts/gpu_budget.json")); print(next(r["allocated_gpu_seconds"] for r in x["records"] if r["phase"] == "main_grpo"))'
)

sbatch --account="$SLURM_ACCOUNT" --partition="$SLURM_PARTITION" \
  --export=ALL,MPT_SCRATCH_DIR="$MPT_SCRATCH_DIR",MPT_COMPUTE_MATCH_SECONDS="$MPT_COMPUTE_MATCH_SECONDS" \
  slurm/main_continued_sft.sbatch
.venv/bin/python scripts/gpu_budget.py record \
  --config configs/main_comparison.json --phase main_continued_sft \
  --job-id CONTINUED_SFT_JOB_ID
```

The SFT callback includes model loading in its deadline and stops at an optimizer boundary with 45 seconds reserved for saving. Scheduler allocation also includes common setup and final saving, so exact equality is not asserted. Record and report the observed mismatch:

```bash
.venv/bin/python scripts/summarize_compute_match.py
```

Then run and record `slurm/main_grpo_eval.sbatch` and `slurm/main_continued_sft_eval.sbatch` with phase names `main_grpo_eval` and `main_continued_sft_eval`. Finally regenerate the paired evidence with all four endpoints:

```bash
export MAIN_GRPO_EVAL_SECONDS=$(
  .venv/bin/python -c 'import json; x=json.load(open("artifacts/gpu_budget.json")); print(next(r["allocated_gpu_seconds"] for r in x["records"] if r["phase"] == "main_grpo_eval"))'
)
export MAIN_CONTINUED_SFT_EVAL_SECONDS=$(
  .venv/bin/python -c 'import json; x=json.load(open("artifacts/gpu_budget.json")); print(next(r["allocated_gpu_seconds"] for r in x["records"] if r["phase"] == "main_continued_sft_eval"))'
)
.venv/bin/python scripts/analyze_endpoints.py \
  --endpoint original=results/main_original/predictions.jsonl \
  --endpoint main_sft=results/main_sft/predictions.jsonl \
  --endpoint main_grpo=results/main_grpo/predictions.jsonl \
  --endpoint continued_sft=results/main_continued_sft/predictions.jsonl \
  --allocated-seconds original=1959 \
  --allocated-seconds main_sft=848 \
  --allocated-seconds main_grpo="$MAIN_GRPO_EVAL_SECONDS" \
  --allocated-seconds continued_sft="$MAIN_CONTINUED_SFT_EVAL_SECONDS" \
  --reference main_sft \
  --output reports/evidence/paired_endpoints.json
.venv/bin/python scripts/build_report_assets.py
```

Report continuation training costs separately from endpoint-evaluation costs. Do not call equal update counts compute matching, and do not interpret a single training seed as seed-to-seed uncertainty.
