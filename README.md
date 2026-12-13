# What does RL add after SFT?

> What does reinforcement learning add after supervised fine-tuning, compared with additional supervised training under a comparable GPU budget?

This public work-in-progress builds an inspectable answer on GSM8K with `Qwen/Qwen2.5-Math-1.5B-Instruct`. Stage 1 validates the data, evaluator, exact reward, completion-only LoRA SFT, checkpoint resumption, and TRL GRPO paths. The bounded follow-up ran the fixed main SFT branch and verified live GRPO updates. The first controlled-comparison allocation then stopped honestly at 211/256 GRPO updates; its partial checkpoint was preserved but was not evaluated or presented as an endpoint.

The code keeps the important tensors and equations visible in a CS336-style reference implementation while using TRL and PEFT for production training. [WALKTHROUGH.md](WALKTHROUGH.md) follows data, rewards, advantages, gradients, and updated parameters through the real code. [STAGE1_REPORT.md](STAGE1_REPORT.md) and [MAIN_RUN_PLAN.md](MAIN_RUN_PLAN.md) separate measured results from future plans.

## Stage 1 results

| Check | Result | Interpretation |
|---|---:|---|
| Untouched validation baseline | 61/64 correct (95.31%) | Strong starting model on the development reserve |
| Pre-SFT signal | 4/32 mixed groups; 28 all-correct | Sparse but present group-relative signal |
| SFT smoke | 15/15 updates; adapter digest changed | The LoRA adapter was genuinely updated, saved, reloaded, and resumed |
| GRPO smoke | 5/5 all-correct groups; adapter unchanged | Zero advantages correctly produced zero gradients and no parameter update |
| GPU allocation | 1,955 seconds (0.5431 GPU-hours) | Includes every failed attempt and verification allocation |

The five-group GRPO outcome is reported plainly: it did **not** update the adapter. Controlled tests against installed TRL 1.20 verify both loss values and gradients for mixed rewards, unequal lengths, padding, zero-variance groups, and gradient accumulation; the sampled production groups simply had no learning signal.

A machine-readable lightweight summary is in [reports/stage1_summary.json](reports/stage1_summary.json).

## Bounded follow-up results

| Check | Result | Interpretation |
|---|---:|---|
| Original endpoint | 242/256 correct (94.53%) | Fixed development-validation reference |
| Main SFT endpoint | 204/256 correct (79.69%) | SFT regressed by 14.84 points and shortened responses sharply |
| SFT fixed-64 schedule | 60, 54, 54, 53, 53 correct at updates 0, 32, 64, 96, 128 | The decline appeared by update 32 and did not recover |
| Post-SFT signal | 22 mixed, 36 all-correct, 6 all-incorrect groups | The fixed 64-group diagnostic found substantial RL signal |
| Fixed GRPO live check | 19/32 mixed; 19 nonzero-gradient updates | The adapter changed and the frozen base did not |
| Cumulative GPU allocation | 6,659 seconds (1.8497 GPU-hours) | Stage 1, failures, and the full bounded follow-up included |

The GRPO live check completed all 32 prompts fixed before outcomes were observed. It verifies production gradients and parameter updates, not improved held-out performance. The main SFT regression is equally important: a completed comparison would test whether GRPO recovers from this particular SFT policy better than comparable-compute additional SFT.

See [FOLLOWUP_REPORT.md](FOLLOWUP_REPORT.md) and [reports/followup_results.json](reports/followup_results.json) for timings, memory, parsing/truncation counts, and the measured next-step recommendation.

![Validation accuracy at completed checkpoints](reports/figures/accuracy_vs_gpu.svg)

## Controlled-comparison attempt

The exact execution revision was `71ec16314a3515d10802ec054a96f0144f861aa9`. Job `8728865` used one NVIDIA L40S for 1,400 allocated seconds and completed 211 of the required 256 fixed GRPO updates. The full-job deadline guard reserved enough time for a recoverable checkpoint and incomplete adapter, then the entry point exited nonzero as designed. The phase validator rejected the artifact, so continued SFT and both new endpoint evaluations were not submitted.

The first partial run found 104 mixed, 93 all-correct, and 14 all-incorrect groups. A later authorized checkpoint-211 resume was verified against model, optimizer, scheduler, Trainer, RNG, adapter-digest, and fixed-data state, but its 15-minute job also stopped incomplete at update 246. Across both allocations, 120 mixed groups produced 120 nonzero LoRA-gradient updates; 126 uniform groups produced zero gradients. These measurements diagnose optimization only: there is still no GRPO endpoint accuracy or direct GRPO-minus-continued-SFT contrast.

Cumulative project allocation is 8,872 seconds (2.4644 GPU-hours), including both failed GRPO allocations. Continued SFT and endpoint jobs were not submitted. See the [v3 Markdown report](reports/Posttraining_Mathematical_Reasoning_Fixed_Compute_2026-12-13_v3.md), [v3 PDF](reports/Posttraining_Mathematical_Reasoning_Fixed_Compute_2026-12-13_v3.pdf), [first incomplete-run evidence](reports/evidence/main_grpo_incomplete.json), and [resume evidence](reports/evidence/main_grpo_resume_incomplete.json).

A checkpoint-246-only recovery is now authorized. Its preflight validates the complete two-segment history before restoring state; no fresh GRPO restart is permitted. Continued SFT remains gated on that recovery and on a committed, explicit amendment resolving the original 450-step ceiling against the actual total cost of all GRPO allocations.

## My contribution

I built and audited the end-to-end development pipeline: immutable TRAIN-only data preparation, stable prompt IDs, strict answer parsing and reward alignment, completion-only LoRA SFT with real checkpoint resumption, exact installed-TRL loss/gradient tests, production GRPO tensor and parameter audits, append-only GPU accounting, paired endpoint analysis, and one-GPU Slurm entry points. I also preserved failed attempts and corrected the masking, cache, BF16 reload, prompt-length, and padded-generation audits without changing the configured training objective.

The earlier reports remain versioned. The checkpoint-211 resume outcome and stopped sequence are documented in [RUN_MAIN_COMPARISON.md](RUN_MAIN_COMPARISON.md). The one-time test protocol remains sealed in [FINAL_TEST_PLAN.md](FINAL_TEST_PLAN.md).

## Frozen inputs

- Model/tokenizer: `Qwen/Qwen2.5-Math-1.5B-Instruct` at commit `aafeb0fc6f22cbf0eaeed126eff8be45b0360a35` (Apache-2.0).
- Dataset: `openai/gsm8k`, configuration `main`, immutable train parquet at commit `740312add88f781978c0658806c59bc2815b9866` (MIT).
- Development split: seed 42, 7,217 training examples and 256 validation examples, with normalized duplicate questions kept together. The official test split is never loaded or used.
- Prompt/reward protocol: question-only prompt and exact numeric comparison. The preferred output is one numeric `\boxed{...}` marker; the frozen parser also accepts one legacy terminal `Final answer: ...` line. Multiple, malformed, or conflicting markers are invalid. Gold reasoning is used only as an SFT completion; the GRPO prompt never contains the gold answer.

## Reproduce on a Slurm GPU cluster

Python 3.12.4, PyTorch 2.11.0, Transformers 5.27.0, Datasets 5.2.0, TRL 1.20.0, PEFT 0.22.0, and Accelerate 1.16.0 were used. `uv.lock` pins the full environment.

```bash
module load python/3.12.4                    # adapt to the cluster
export UV_CACHE_DIR=/path/to/scratch/uv-cache
export HF_HOME=/path/to/scratch/huggingface
uv sync --frozen --extra test
.venv/bin/python -m pytest -q
.venv/bin/python scripts/prepare_data.py
.venv/bin/python scripts/gpu_budget.py initialize
```

GPU entry points refuse to run outside Slurm or with anything other than one visible GPU. The repository leaves account, partition, and scratch location configurable:

```bash
export MPT_SCRATCH_DIR=/path/to/writable/scratch/math-posttraining
export SLURM_ACCOUNT=your-project-account
export SLURM_PARTITION=your-gpu-partition
mkdir -p logs
sbatch --account="$SLURM_ACCOUNT" --partition="$SLURM_PARTITION" \
  --export=ALL,MPT_SCRATCH_DIR="$MPT_SCRATCH_DIR" slurm/baseline.sbatch
```

Run only one project job at a time and record every completed or failed allocation:

```bash
.venv/bin/python scripts/gpu_budget.py record --phase baseline --job-id JOB_ID
.venv/bin/python scripts/gpu_budget.py status
```

The Stage 1 scripts are `baseline.sbatch`, `reward_signal.sbatch`, `sft_smoke.sbatch`, `sft_verify.sbatch`, and `grpo_smoke.sbatch`. The bounded follow-up scripts are `main_original_eval.sbatch`, `main_sft.sbatch`, `main_sft_intermediate_eval.sbatch`, `main_sft_eval.sbatch`, `post_sft_signal.sbatch`, and conditionally `main_grpo_live_check.sbatch`. See the configs before submitting: time limits and phase names are deliberately explicit.

The measured follow-up is reproduced sequentially—never submit these concurrently:

```bash
.venv/bin/python scripts/gpu_budget.py initialize --config configs/followup.json

sbatch --account="$SLURM_ACCOUNT" --partition="$SLURM_PARTITION" \
  --export=ALL,MPT_SCRATCH_DIR="$MPT_SCRATCH_DIR" slurm/main_original_eval.sbatch
.venv/bin/python scripts/gpu_budget.py record --config configs/followup.json \
  --phase main_original_eval --job-id JOB_ID

# Repeat submit-then-record for main_sft, main_sft_eval, and post_sft_signal.
# Submit main_grpo_live_check only when the complete signal summary has a
# mixed_reward_groups value greater than zero.
```

The corresponding ledger phase names are `main_sft`, `main_sft_eval`, `post_sft_signal`, and `main_grpo_live_check`. Inspect `summary.json` after each phase before continuing.

## Outputs and boundaries

- `data/`: frozen JSONL splits and fixed ID selections.
- `results/`: per-completion evaluation records and summaries.
- `checkpoints/`: Trainer checkpoints, final LoRA adapters, reward alignment, masks, and gradient audits.
- `artifacts/gpu_budget.json`: cumulative allocated GPU seconds, including failures.
- `reports/`: small tracked summaries suitable for reviewing without model artifacts.

Generated data, predictions, checkpoints, logs, credentials, and local environment files are excluded from Git. This repository is a development portfolio, not a released model or a claim that SFT/GRPO improves GSM8K performance.
