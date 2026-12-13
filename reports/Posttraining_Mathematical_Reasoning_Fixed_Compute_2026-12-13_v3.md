# Post-training Mathematical Reasoning Under a Fixed Compute Budget

**Technical report v3 — 13 December 2026**

**Status.** The controlled comparison remains incomplete. A fully verified resume from checkpoint 211 completed 35 additional updates, but its authorized 15-minute allocation stopped safely at update 246/256. Continued SFT and both new endpoint evaluations were not submitted. Checkpoint 246 is recoverable but is not an endpoint.

## 1. Question and immutable evidence

The study asks: **after a shared supervised fine-tuning stage, what does GRPO add relative to spending comparable GPU time on continued SFT?** It uses pinned `Qwen/Qwen2.5-Math-1.5B-Instruct`, rank-16 LoRA adapters, and a TRAIN-derived GSM8K development reserve. The official GSM8K test split remains unopened.

The frozen parser prefers one numeric `\boxed{...}` marker and also accepts one legacy terminal `Final answer: ...` line. Multiple, malformed, or conflicting markers are invalid. Both continuation arms must start from main-SFT adapter digest `2f1a20b3eb7227434a1893a17208469457c09d0abcaabe043f98fd8ec2b17c8e`.

Only two complete 256-row endpoints exist:

| Endpoint | Status | Exact accuracy | Format-valid | Truncated | Evaluation allocation |
|---|---|---:|---:|---:|---:|
| Original | complete | 242/256 (94.53%) | 254/256 | 0 | 1,959 s |
| Main SFT | complete | 204/256 (79.69%) | 256/256 | 0 | 848 s |
| Main SFT → GRPO | training incomplete at 246/256; not evaluated | — | — | — | — |
| Main SFT → continued SFT | not run | — | — | — | — |

Main SFT changed accuracy by −14.84 percentage points relative to the original model. Its fixed-question paired bootstrap interval is [−19.92, −9.77] points. This describes question resampling only, not training-seed uncertainty.

## 2. Resume implementation and verification

Resume execution commit `00a313fcd726e2094763358ddac537dd6517242a` preserves the configured model, LoRA, DAPO objective, reward, seed, data order, and maximum of 256 updates. All **61 tests passed** in the pinned environment, including installed-TRL loss and gradient comparisons.

Before GPU submission, the CPU preflight verified:

- checkpoint adapter, optimizer, scheduler, Trainer, RNG, and training-argument files;
- byte equality between checkpoint 211 and its preserved incomplete adapter;
- shared-SFT lineage and all 211 prior reward groups against fixed dataset rows 0–210;
- the expected checkpoint adapter digest `2f3426ee...50ac`.

Pinned Transformers reloads the PEFT adapter and Trainer state, fast-forwards 211 unshuffled batches, and restores checkpoint RNG immediately before the next batch. Live `on_train_begin` assertions observed global step 211 and the exact expected adapter digest. The restored scheduler continued at learning rate `1.7578125e-6` on the first resumed update rather than restarting.

Resume output was isolated under `checkpoints/main_grpo_resume`, leaving the original incomplete run unchanged.

## 3. Measured resume outcome

Job `8751349` waited 20 seconds, then ran on one NVIDIA L40S from 09:02:05 to 09:15:38 on 13 December 2026. Slurm recorded `FAILED` and 813 allocated GPU-seconds. The nonzero state is deliberate: the job saved explicit incomplete artifacts and then raised because it had not reached update 256.

| Resume-segment diagnostic | Measurement |
|---|---:|
| Starting / ending global step | 211 / 246 |
| Completed updates | 35 |
| Mixed / all-correct / all-incorrect groups | 16 / 16 / 3 |
| Nonzero / zero-gradient updates | 16 / 19 |
| Nonzero gradient L2 range | 0.2401–0.8220 |
| Training time | 711.46 s |
| Steady update mean / maximum | 19.89 s / 51.56 s |
| Peak allocated / reserved memory | 3.59 GB / 4.13 GB |

The resume adapter changed, and the frozen base probe remained identical. The deadline guard preserved `checkpoint-246` with adapter, optimizer, scheduler, Trainer, and RNG state, plus a loadable `incomplete_adapter_step_246`. No `final_adapter` exists. The phase validator exits 1 with `training artifact is not complete: INCOMPLETE`.

Across the original and resumed allocations, the partial arm contains 246 groups and 984 completions:

- 120 mixed, 109 all-correct, and 17 all-incorrect groups;
- exactly 120 nonzero-gradient and 126 zero-gradient updates;
- 718 correct completions, 982 format-valid completions, two format failures, and one truncation;
- 2,213 total allocated GPU-seconds.

These are optimization diagnostics, not endpoint evidence. Ten configured GRPO updates remain.

## 4. Why the comparison stopped

The user authorized one faithful 15-minute resume and explicitly prohibited automatically chaining a failed resume into a fresh retry. The resume path was supported and submitted, so the fresh 45-minute alternative no longer applied. When the resume stopped at 246/256, the sequence therefore terminated:

- no fresh GRPO run was submitted;
- continued SFT was not submitted and has no compute-match allocation;
- neither continuation was evaluated;
- the primary GRPO-minus-continued-SFT difference, paired wins/losses/ties, and interval remain unavailable.

No partial adapter was selected by validation performance or relabelled as a complete arm.

## 5. GPU accounting

The project ledger contains 17 allocations. The earlier 16 jobs total 8,059 seconds; resume job `8751349` adds 813 seconds.

| Accounting boundary | Used | Authorized | Remaining |
|---|---:|---:|---:|
| Cumulative development | 8,872 s (2.4644 h) | 21,600 s (6 h) | 12,728 s |
| Controlled comparison | 2,213 s | 14,400 s (4 h) | 12,187 s |

Every failed allocation is included and there are no outstanding reservations. The unrelated queued jobs were left untouched.

## 6. Next decision and scope

Completing the scientific comparison now requires a new explicit instruction. The latest faithful recovery point is checkpoint 246 with ten updates remaining; neither another resume nor a fresh run is currently authorized or queued. Any future compute match must transparently specify whether the GRPO arm cost includes both failed allocations and any new recovery allocation.

This remains a development study on a TRAIN-derived reserve, not a final benchmark or a general GRPO-versus-SFT claim. Exact dependencies are locked in `uv.lock`; the execution procedure and stopping rule are in `RUN_MAIN_COMPARISON.md`. Raw weights, logs, predictions, credentials, and private cluster paths remain excluded from Git.

## References

1. Shao et al. (2024), [*DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*](https://arxiv.org/abs/2402.03300).
2. Yu et al. (2025), [*DAPO: An Open-Source LLM Reinforcement Learning System at Scale*](https://arxiv.org/abs/2503.14476).
3. OpenAI, [GSM8K dataset card](https://huggingface.co/datasets/openai/gsm8k).
