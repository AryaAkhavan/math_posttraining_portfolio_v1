# Executing the prepared main comparison

Status: **complete**. The distinct corrected `main_continued_sft_retry` phase completed and validated, followed sequentially by both unchanged endpoints and the prespecified paired analysis. The failed 25-second `main_continued_sft` allocation remains immutable comparison cost.

## Fixed boundary

- Both arms load `checkpoints/main_sft/final_adapter`; the expected adapter digest is asserted before either optimizer starts.
- `data/main_grpo_train.jsonl` contains 256 TRAIN prompts sampled uniformly without replacement with seed 43.
- `data/main_continued_sft_train.jsonl` is a seed-44 permutation of all 7,217 TRAIN rows.
- Endpoint jobs use `data/main_validation_ids.json`, the existing prompt and parser, deterministic decoding, and a 1,024-token cap.
- The official test split stays unopened. The 32-update feasibility adapter is not an input to either arm.
- Every job verifies the recorded input hashes and actual single NVIDIA L40S before model work. Training jobs also verify the shared source-adapter digest before optimization.
- Scheduler start/end timestamps define the deadline, so common setup, loading, training, saving, and cleanup share the allocation. A partial training or evaluation is marked `INCOMPLETE`, retained, and never promoted to an endpoint.

The cumulative development ceiling is 21,600 one-GPU seconds and the comparison ceiling is 14,400 seconds. Final project use is 13,150 seconds and final comparison use is 6,491 seconds, including every failed allocation. No reservation remains.

## Measured stop boundary

- Slurm job/state: `8728865`, `FAILED` because the training entry point deliberately raised on an incomplete artifact.
- Queue/allocation: 24 seconds waiting; 1,400 seconds allocated on one NVIDIA L40S.
- Training: 211/256 updates, 1,336.89 seconds, 104 mixed groups, and 104 nonzero-gradient updates.
- Recovery: `checkpoint-211` contains adapter, optimizer, scheduler, Trainer, and RNG state; a separate `incomplete_adapter_step_211` is retained. There is no `final_adapter`.
- Gate: `scripts/validate_phase_output.py --phase main_grpo` exits 1 with `training artifact is not complete: INCOMPLETE`.
- Blocked phases: continued SFT, GRPO endpoint evaluation, and continued-SFT endpoint evaluation were not submitted.

Checkpoint-211 resume job `8751349` waited 20 seconds and allocated 813 one-L40S seconds. It began with the exact expected adapter digest and global step, restored optimizer/scheduler/RNG state, and processed fixed call indices 211–245. Its guard saved complete recovery state at checkpoint 246, wrote an incomplete adapter, and exited nonzero. The validator rejected it. At that recovery boundary the direct contrast was still unavailable; the later authorized phases below completed it without changing the original 242/256 or main-SFT 204/256 records.

## Authorized resume preflight

`scripts/verify_grpo_resume.py` must pass before submission. It requires the adapter, optimizer, scheduler, Trainer, RNG, and training-argument files; matches the checkpoint and incomplete-adapter bytes; and checks the source-SFT lineage. The multi-resume check independently validates original call indices 0–210 and preserved resume indices 211–245, then requires their stored 246-group concatenation to be byte-for-byte equivalent as parsed JSON records. It also checks both callback boundaries, adapter-digest continuity, and all 246 production tensor audits before deriving the digest expected at the next `on_train_begin`.

Pinned Transformers restores the PEFT adapter before `on_train_begin`, then restores optimizer and scheduler state. With `ignore_data_skip=False`, it fast-forwards 246 batches and restores RNG state immediately before the next batch. `shuffle_dataset=False`, `num_iterations=1`, and accumulation 1 make one skipped batch exactly one fixed prompt group. The new reward audit must cover call indices 246–255 and the complete output must cover 0–255.

The resume writes to the new `checkpoints/main_grpo_resume_246` directory. Both earlier incomplete directories remain immutable. Continued SFT and evaluation are gated on a complete 256-update summary and final adapter in the new directory.

## Frozen sequential commands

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
.venv/bin/python scripts/verify_grpo_resume.py
.venv/bin/python scripts/verify_execution_inputs.py \
  --config configs/main_comparison.json --phase main_grpo_resume_246
.venv/bin/python scripts/gpu_budget.py admit \
  --config configs/main_comparison.json --phase main_grpo_resume_246

GRPO_RESUME_JOB_ID=$(sbatch --parsable --account="$SLURM_ACCOUNT" --partition="$SLURM_PARTITION" \
  --gres=gpu:l40s:1 \
  --export=ALL,MPT_SCRATCH_DIR="$MPT_SCRATCH_DIR",MPT_EXECUTION_MANIFEST="$MPT_EXECUTION_MANIFEST" \
  slurm/main_grpo_resume_246.sbatch
)
.venv/bin/python scripts/gpu_budget.py reserve \
  --config configs/main_comparison.json --phase main_grpo_resume_246 --job-id "$GRPO_RESUME_JOB_ID"
.venv/bin/python scripts/gpu_budget.py record \
  --config configs/main_comparison.json --phase main_grpo_resume_246 --job-id "$GRPO_RESUME_JOB_ID"
.venv/bin/python scripts/validate_phase_output.py --phase main_grpo_resume_246
```

Only after `main_grpo_resume_246` passes the validator may the sum of all three GRPO allocations be supplied to continued SFT:

```bash
export MPT_COMPUTE_MATCH_SECONDS=$(
  .venv/bin/python -c 'import json; c=json.load(open("configs/main_comparison.json")); x=json.load(open("artifacts/gpu_budget.json")); p=set(c["compute_accounting"]["grpo_allocation_phases"]); print(sum(r["allocated_gpu_seconds"] for r in x["records"] if r["phase"] in p))'
)

.venv/bin/python scripts/verify_execution_inputs.py \
  --config configs/main_comparison.json --phase main_continued_sft_retry
.venv/bin/python scripts/gpu_budget.py admit \
  --config configs/main_comparison.json --phase main_continued_sft_retry
CONTINUED_SFT_JOB_ID=$(sbatch --parsable --account="$SLURM_ACCOUNT" --partition="$SLURM_PARTITION" \
  --gres=gpu:l40s:1 \
  --export=ALL,MPT_SCRATCH_DIR="$MPT_SCRATCH_DIR",MPT_EXECUTION_MANIFEST="$MPT_EXECUTION_MANIFEST",MPT_COMPUTE_MATCH_SECONDS="$MPT_COMPUTE_MATCH_SECONDS" \
  slurm/main_continued_sft_retry.sbatch
)
.venv/bin/python scripts/gpu_budget.py reserve \
  --config configs/main_comparison.json --phase main_continued_sft_retry \
  --job-id "$CONTINUED_SFT_JOB_ID"
.venv/bin/python scripts/gpu_budget.py record \
  --config configs/main_comparison.json --phase main_continued_sft_retry \
  --job-id "$CONTINUED_SFT_JOB_ID"
.venv/bin/python scripts/validate_phase_output.py --phase main_continued_sft_retry
```

Before SFT submission, the original 450-step safety ceiling was replaced using the frozen rule `ceil(450 * actual_total_GRPO_seconds / 1500)`. With 2,344 actual GRPO seconds, this is 704 steps. The amended value is both the hard step ceiling and the horizon of the explicitly configured zero-warmup linear learning-rate schedule. This preserves the original ratio of safety steps to planned GRPO seconds while making the changed schedule visible. The decision, possible data reuse, and timing evidence are recorded in `reports/evidence/sft_compute_amendment.json`; the amendment must be committed and manifested before SFT starts.

The SFT deadline is the earlier of the scheduler end and scheduler-start plus the completed GRPO allocation. At an optimizer boundary it reserves 45 seconds for saving plus at least 10 seconds for a possible next update. Hitting the amended step ceiling before the deadline is explicitly `INCOMPLETE`, not a compute match. Exact allocation equality is not asserted; record and report the observed mismatch:

```bash
.venv/bin/python scripts/summarize_compute_match.py
```

The first SFT submission passed manifest, data-integrity, adapter-lineage, GPU,
and budget checks, then failed while constructing the pinned `SFTConfig`:
`warmup_ratio` is not a supported Transformers 5.27/TRL 1.20 argument. No
trainer or optimizer existed yet and no output artifact was created. The code
now uses the installed API's equivalent `warmup_steps=0` field, and the pinned
test suite constructs that exact schedule on CPU. This is a compatibility
correction, not evidence from a successful training retry; the sequence remains
stopped until a new allocation is explicitly authorized.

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

If every phase completes, the primary result is `main_grpo_minus_continued_sft`: its paired percentage-point difference, wins/losses/ties, and seeded 10,000-resample fixed-question interval. Report continuation training costs separately from endpoint-evaluation costs. Do not infer the direct contrast from separate intervals, call equal update counts compute matching, or interpret a single training seed as seed-to-seed uncertainty.

## Completed outcome

Corrected continued-SFT job `8755041` verified the original shared adapter and completed 526 optimizer updates in 2,293 allocated seconds. It consumed 8,401 fixed-order examples, changed the LoRA adapter, and preserved the frozen base probe. This exact count includes the one-example partial accumulation update at the first epoch boundary; the preserved run summary's nominal `526 × 16 = 8,416` field overcounts by 15. The successful attempt was 51 seconds below the frozen 2,344-second GRPO target; including failed job `8752246`, total SFT cost was 2,318 seconds, 26 seconds below GRPO.

GRPO endpoint job `8755478` verified the final adapter SHA-256 and scored 210/256. Continued-SFT endpoint job `8755819` scored 211/256. Both used the same validation IDs, deterministic decoder, parser, and 1,024-token cap; neither truncated or failed technically. The primary GRPO-minus-continued-SFT result is −0.390625 percentage points, with 16 wins, 17 losses, 223 ties, and a seeded fixed-question 95% bootstrap interval of [−4.6875, +3.90625] points. This is a one-seed development result, not a general algorithm ranking.
