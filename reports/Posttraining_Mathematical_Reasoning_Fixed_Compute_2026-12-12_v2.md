# Post-training Mathematical Reasoning Under a Fixed Compute Budget

**Technical report v2 — 12 December 2026**

**Status.** Stage 1 and the bounded follow-up are complete. The controlled comparison stopped at its first continuation phase because main GRPO completed 211 of 256 required updates inside the 25-minute allocation. The recovery checkpoint is complete, but the arm is explicitly `INCOMPLETE`; continued SFT and both new endpoint evaluations were not submitted. No partial checkpoint is treated as an endpoint.

## 1. Question and fixed design

This study asks: **after a shared supervised fine-tuning stage, what does GRPO add relative to spending comparable GPU time on continued SFT?** It uses `Qwen/Qwen2.5-Math-1.5B-Instruct`, rank-16 LoRA adapters, and GSM8K mathematical word problems. Model and tokenizer are pinned to revision `aafeb0fc6f22cbf0eaeed126eff8be45b0360a35`; the dataset train parquet is pinned to revision `740312add88f781978c0658806c59bc2815b9866`.

Development uses only the official TRAIN split. A seed-42, duplicate-group-aware split reserves 256 questions for deterministic validation and leaves 7,217 for training. The official GSM8K test split remains unopened. Every endpoint uses the same question-only prompt, deterministic decoding, and 1,024-token cap. The frozen parser prefers exactly one numeric `\boxed{...}` marker and also accepts one legacy terminal `Final answer: ...` line; multiple, malformed, or conflicting markers are invalid. Exact numeric equality supplies the reward.

The shared SFT adapter trained on 2,048 fixed examples for one epoch: 128 optimizer updates, microbatch 1, accumulation 16, completion-only loss, maximum length 1,536, learning rate `2e-4`, and LoRA on q/k/v/o projections. Both planned continuation arms start from its digest `2f1a20b3eb7227434a1893a17208469457c09d0abcaabe043f98fd8ec2b17c8e`. The separate 32-update feasibility adapter is not an input.

## 2. Implementation and validation

The repository implements immutable data IDs and splits, prompt and target construction, strict answer parsing, binary reward alignment, endpoint validation, paired statistics, deadline arithmetic, and append-only GPU accounting. TRL 1.20 performs production SFT/GRPO generation and loss computation, log-probability extraction, optimization, and Trainer checkpointing. PEFT inserts, freezes, saves, and reloads LoRA adapters.

For rewards `r` within a four-completion group, the independently tested reference computes

`A_i = (r_i - mean(r)) / (sample_std(r) + 1e-4)`.

TRL broadcasts each scalar advantage across that response's active completion tokens. With `loss_type="dapo"`, token-level importance sampling, one policy iteration, and `beta=0`, the active token losses are summed and divided by the generation batch's active-token count. The reward and group standardization are detached; gradients flow through current-policy log probabilities only to 4,358,144 trainable LoRA parameters.

Execution commit `71ec16314a3515d10802ec054a96f0144f861aa9` added the direct planned contrast, exact endpoint-ID validation, full-allocation deadlines, recoverable GRPO checkpoints, incomplete-artifact gates, actual L40S checks, and idempotent budget recording. The pinned CPU suite passed all **58 tests**, including loss and leaf-gradient agreement with installed TRL for unequal lengths, padding, uniform rewards, and gradient accumulation. The source/data manifest and frozen hashes were verified before submission.

## 3. Completed endpoint evidence

Only two 256-row endpoints are complete:

| Checkpoint | Status | Exact accuracy | Format-valid | Truncated | Mean response tokens | Training allocation | Evaluation allocation |
|---|---|---:|---:|---:|---:|---:|---:|
| Original | complete | 242/256 (94.53%) | 254/256 | 0 | 313.9 | — | 1,959 s |
| Main SFT | complete | 204/256 (79.69%) | 256/256 | 0 | 82.5 | 572 s | 848 s |
| Main SFT → GRPO | incomplete training; not evaluated | — | — | — | — | 1,400 s attempted | — |
| Main SFT → continued SFT | not run | — | — | — | — | — | — |

The original-minus-main-SFT paired outcomes contain 43 original-only successes, five SFT-only successes, and 208 ties. Main SFT changed accuracy by −14.84 percentage points; the seeded 10,000-resample fixed-question interval is [−19.92, −9.77] points. This interval does not measure training-seed variation.

The fixed-64 SFT schedule scored 60, 54, 54, 53, and 53 correct at optimizer updates 0, 32, 64, 96, and 128. The decline appeared by update 32 and did not recover. Main SFT also shortened total generated tokens on the 256 questions from 80,352 to 21,124. A later continuation must therefore be interpreted as recovery or further change from this particular regressed SFT policy, not as a general SFT result.

## 4. Reward signal before the main attempt

The fixed 64-prompt TRAIN-only diagnostic found 22 mixed, 36 all-correct, and six all-incorrect groups among four completions per prompt. Of 256 completions, 195 were correct, 253 format-valid, one was truncated, and none failed technically. Its later-supplied engineering screen of at least 8/64 mixed groups passed.

The separate fixed 32-group live check completed all groups. Nineteen mixed groups produced 19 nonzero-gradient optimizer updates; 13 all-correct groups produced 13 zero-gradient updates. The adapter changed, the frozen base probe did not, and training used 198 allocated seconds. This verified live optimization but was never presented as held-out improvement.

## 5. Controlled-comparison attempt

Main-GRPO job `8728865` was submitted at 07:36:01, started at 07:36:25, and ended at 07:59:45 on 12 December 2026. Queue wait was 24 seconds. Slurm recorded one NVIDIA L40S, state `FAILED`, and 1,400 allocated GPU-seconds. The state is expected from the honesty gate: after saving incomplete artifacts, the entry point raised `GRPO incomplete: 211/256 updates`.

The job verified the exact shared adapter digest, execution manifest, and fixed seed-43 data hashes. It completed 211 optimizer updates in 1,336.89 training seconds:

| Partial-run diagnostic | Measured value |
|---|---:|
| Completed/configured groups | 211/256 (82.42%) |
| Sampled completions | 844 |
| Correct completions | 614 |
| Format-valid / format-invalid completions | 842 / 2 |
| Truncated completions | 1 |
| Mixed groups | 104 |
| All-correct / all-incorrect groups | 93 / 14 |
| Nonzero / zero-gradient updates | 104 / 107 |
| Nonzero gradient L2 range | 0.1033–0.8022 |
| Mean / maximum measured update time | 6.23 s / 51.01 s |
| Peak allocated / reserved GPU memory | 4.22 GB / 5.02 GB |

The two format failures comprise one malformed final marker and one missing final marker. TRL's clipped-completion metric identifies the one length-capped completion. The adapter digest changed and the frozen base probe remained byte-identical. The final `checkpoint-211` contains adapter, optimizer, scheduler, Trainer, and RNG state; `incomplete_adapter_step_211` preserves a loadable adapter. No `final_adapter` exists. `validate_phase_output.py` exits 1 with `training artifact is not complete: INCOMPLETE`.

These partial diagnostics confirm the reward-to-gradient path but do not answer the scientific question. In particular:

- continued SFT was not submitted;
- neither continuation endpoint was evaluated;
- the primary `main_grpo_minus_continued_sft` accuracy difference, wins/losses/ties, and interval are unavailable;
- no partial GRPO checkpoint was selected by validation performance or promoted to an endpoint.

## 6. GPU ledger and stopping rule

| Job | Phase | State | Allocated GPU-seconds |
|---:|---|---|---:|
| 8715203 | baseline | COMPLETED | 484 |
| 8715938 | reward signal | COMPLETED | 1,030 |
| 8716444 | SFT smoke attempt | FAILED | 60 |
| 8716677 | SFT smoke attempt | FAILED | 67 |
| 8716731 | SFT smoke attempt | FAILED | 102 |
| 8716756 | SFT smoke | COMPLETED | 56 |
| 8716779 | GRPO smoke | COMPLETED | 156 |
| 8717147 | original endpoint | COMPLETED | 1,959 |
| 8717416 | main SFT | COMPLETED | 572 |
| 8717513 | main-SFT endpoint | COMPLETED | 848 |
| 8717652 | post-SFT signal | COMPLETED | 332 |
| 8717701 | fixed GRPO live check | COMPLETED | 198 |
| 8719899 | SFT update-32 evaluation | COMPLETED | 315 |
| 8720028 | SFT update-64 evaluation | COMPLETED | 255 |
| 8720132 | SFT update-96 evaluation | COMPLETED | 225 |
| 8728865 | main GRPO | FAILED / artifact INCOMPLETE | 1,400 |
|  | **Total** |  | **8,059** |

The total is 2.2386 GPU-hours, including every failed allocation. The original 14,400-second cap has 6,341 seconds remaining; the comparison used 1,400 of its 7,200-second allowance. There are no outstanding reservations. The two unrelated queued jobs were left untouched.

The requested rule was to stop on any failed, timed-out, incomplete, or unverifiable phase, with no automatic retry. That rule blocked all subsequent jobs. The official GSM8K test split remains sealed.

## 7. Next decision

The measured 25-minute GRPO ceiling is insufficient for the fixed workload with a conservative full-job guard: the guard must account for the observed 51.01-second worst update and retain 60 seconds for saving. A clean retry with unchanged objective, data, source adapter, seeds, and evaluation protocol but **30-minute ceilings for both continuation jobs** and unchanged 35-minute endpoint ceilings has a future maximum of 7,800 GPU-seconds.

From the current ledger, this requires explicit authorization to:

1. increase the cumulative project cap by **1,500 seconds**, from 14,400 to 15,900;
2. increase the comparison cap by **2,000 seconds**, from 7,200 to 9,200, counting the failed 1,400-second attempt; and
3. replace the two 25-minute continuation ceilings with 30-minute ceilings.

No retry or resume is queued. If that allocation is not justified, the correct conclusion is that the comparison remains incomplete, with the implementation and live-learning signal demonstrated but the primary endpoint question unanswered.

## 8. Reproducibility and scope

This is a development study on a TRAIN-derived reserve, not a final benchmark. Exact package versions are locked in `uv.lock`: Python 3.12.4, PyTorch 2.11.0, Transformers 5.27.0, TRL 1.20.0, PEFT 0.22.0, Datasets 5.2.0, and Accelerate 1.16.0. The frozen run procedure is in `RUN_MAIN_COMPARISON.md`; lightweight evidence is in `reports/evidence/main_grpo_incomplete.json` and `reports/followup_results.json`. Generated model weights, raw predictions, logs, credentials, and machine-specific paths are excluded from Git.

## References

1. Shao et al. (2024), [*DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*](https://arxiv.org/abs/2402.03300).
2. Yu et al. (2025), [*DAPO: An Open-Source LLM Reinforcement Learning System at Scale*](https://arxiv.org/abs/2503.14476).
3. OpenAI, [GSM8K dataset card](https://huggingface.co/datasets/openai/gsm8k).
