# Executing the prepared main comparison

Status: authorized, focused corrections pending validation, no phase launched. These commands preserve the existing original and main-SFT endpoints and run only the two continuation arms plus their endpoint evaluations.

## Fixed boundary

- Both arms load `checkpoints/main_sft/final_adapter`; the expected adapter digest is asserted before either optimizer starts.
- `data/main_grpo_train.jsonl` contains 256 TRAIN prompts sampled uniformly without replacement with seed 43.
- `data/main_continued_sft_train.jsonl` is a seed-44 permutation of all 7,217 TRAIN rows.
- Endpoint jobs use `data/main_validation_ids.json`, the existing prompt and parser, deterministic decoding, and a 1,024-token cap.
- The official test split stays unopened. The 32-update feasibility adapter is not an input to either arm.
- Every job verifies the recorded input hashes and actual single NVIDIA L40S before model work. Training jobs also verify the shared source-adapter digest before optimization.
- Scheduler start/end timestamps define the deadline, so common setup, loading, training, saving, and cleanup share the allocation. A partial training or evaluation is marked `INCOMPLETE`, retained, and never promoted to an endpoint.

The static maximum is 120 one-GPU minutes: 25 minutes for each continuation and 35 minutes for each endpoint. With 6,659 seconds already recorded, the worst-case cumulative allocation is 13,859 seconds, leaving 541 seconds under the 14,400-second ceiling. Failed allocations also count, so do not retry automatically.

## Sequential commands

Adapt account, partition, and scratch values to the cluster. Submit only one project job at a time.

```bash
export MPT_SCRATCH_DIR=/path/to/writable/scratch/math-posttraining
export MPT_EXECUTION_MANIFEST=artifacts/main_comparison_execution_manifest.json
export SLURM_ACCOUNT=your-project-account
export SLURM_PARTITION=your-gpu-partition

.venv/bin/python scripts/prepare_data.py
.venv/bin/python scripts/execution_manifest.py create \
  --commit EXECUTION_COMMIT --manifest "$MPT_EXECUTION_MANIFEST"
.venv/bin/python scripts/execution_manifest.py verify \
  --manifest "$MPT_EXECUTION_MANIFEST"
.venv/bin/python scripts/gpu_budget.py initialize \
  --config configs/main_comparison.json
.venv/bin/python scripts/verify_execution_inputs.py \
  --config configs/main_comparison.json --phase main_grpo
.venv/bin/python scripts/gpu_budget.py admit \
  --config configs/main_comparison.json --phase main_grpo

GRPO_JOB_ID=$(sbatch --parsable --account="$SLURM_ACCOUNT" --partition="$SLURM_PARTITION" \
  --gres=gpu:l40s:1 \
  --export=ALL,MPT_SCRATCH_DIR="$MPT_SCRATCH_DIR",MPT_EXECUTION_MANIFEST="$MPT_EXECUTION_MANIFEST" \
  slurm/main_grpo.sbatch
)
.venv/bin/python scripts/gpu_budget.py reserve \
  --config configs/main_comparison.json --phase main_grpo --job-id "$GRPO_JOB_ID"
.venv/bin/python scripts/gpu_budget.py record \
  --config configs/main_comparison.json --phase main_grpo --job-id "$GRPO_JOB_ID"
.venv/bin/python scripts/validate_phase_output.py --phase main_grpo
```

Read the completed GRPO allocation from the append-only ledger, then give that exact target to the continued-SFT job:

```bash
export MPT_COMPUTE_MATCH_SECONDS=$(
  .venv/bin/python -c 'import json; x=json.load(open("artifacts/gpu_budget.json")); print(next(r["allocated_gpu_seconds"] for r in x["records"] if r["phase"] == "main_grpo"))'
)

.venv/bin/python scripts/verify_execution_inputs.py \
  --config configs/main_comparison.json --phase main_continued_sft
.venv/bin/python scripts/gpu_budget.py admit \
  --config configs/main_comparison.json --phase main_continued_sft
CONTINUED_SFT_JOB_ID=$(sbatch --parsable --account="$SLURM_ACCOUNT" --partition="$SLURM_PARTITION" \
  --gres=gpu:l40s:1 \
  --export=ALL,MPT_SCRATCH_DIR="$MPT_SCRATCH_DIR",MPT_EXECUTION_MANIFEST="$MPT_EXECUTION_MANIFEST",MPT_COMPUTE_MATCH_SECONDS="$MPT_COMPUTE_MATCH_SECONDS" \
  slurm/main_continued_sft.sbatch
)
.venv/bin/python scripts/gpu_budget.py reserve \
  --config configs/main_comparison.json --phase main_continued_sft \
  --job-id "$CONTINUED_SFT_JOB_ID"
.venv/bin/python scripts/gpu_budget.py record \
  --config configs/main_comparison.json --phase main_continued_sft \
  --job-id "$CONTINUED_SFT_JOB_ID"
.venv/bin/python scripts/validate_phase_output.py --phase main_continued_sft
```

The SFT deadline is the earlier of the scheduler end and scheduler-start plus the completed GRPO allocation. At an optimizer boundary it reserves 45 seconds for saving plus at least 10 seconds for a possible next update. Exact equality is not asserted; record and report the observed mismatch:

```bash
.venv/bin/python scripts/summarize_compute_match.py
```

Then run each evaluation sequentially with the same verify, admit, submit, reserve, record, and `validate_phase_output.py` sequence, using phase names `main_grpo_eval` and `main_continued_sft_eval`. Finally regenerate the paired evidence with all four endpoints and the direct between-arm contrast:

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
  --validation-ids data/main_validation_ids.json \
  --contrast main_sft=original \
  --contrast main_grpo=main_sft \
  --contrast continued_sft=main_sft \
  --contrast main_grpo=continued_sft \
  --primary-contrast main_grpo=continued_sft \
  --output reports/evidence/paired_endpoints.json
.venv/bin/python scripts/build_report_assets.py
```

The primary result is `main_grpo_minus_continued_sft`: its paired percentage-point difference, wins/losses/ties, and seeded 10,000-resample fixed-question interval. Report continuation training costs separately from endpoint-evaluation costs. Do not infer the direct contrast from separate intervals, call equal update counts compute matching, or interpret a single training seed as seed-to-seed uncertainty.
