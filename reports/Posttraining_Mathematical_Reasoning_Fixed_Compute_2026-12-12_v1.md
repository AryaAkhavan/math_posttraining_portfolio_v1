# Post-training Mathematical Reasoning Under a Fixed Compute Budget

**Technical report draft v1 — 12 December 2026**

**Status.** The shared SFT stage, reward-variation diagnostic, and bounded live-GRPO implementation check are complete. The compute-matched GRPO-versus-continued-SFT arms are configured but not authorized or run. Empty result cells are intentional.

## 1. Question and setup

This study asks: **after a shared supervised fine-tuning stage, what does GRPO add relative to spending comparable GPU time on continued SFT?** The comparison uses `Qwen/Qwen2.5-Math-1.5B-Instruct`, LoRA adapters, and GSM8K mathematical word problems. The model and tokenizer are pinned to commit `aafeb0fc6f22cbf0eaeed126eff8be45b0360a35`; the dataset train parquet is pinned to commit `740312add88f781978c0658806c59bc2815b9866`.

Only the official TRAIN split is used during development. A seed-42, duplicate-group-aware split reserves 256 questions for deterministic validation and leaves 7,217 for training. The official test split remains unopened. Every evaluation uses the same question-only chat prompt, strict single terminal numeric `\boxed{...}` parser, exact numeric reward, deterministic decoding, and 1,024-token completion cap.

The common SFT adapter starts from the original checkpoint and trains on 2,048 fixed examples for one epoch: 128 optimizer updates, microbatch 1, accumulation 16, completion-only loss, maximum sequence length 1,536, learning rate `2e-4`, and rank-16/alpha-32 LoRA on q/k/v/o projections. Both future continuation arms are required to load this exact adapter digest. The 32-update feasibility adapter is kept separate.

Compute matching is based on measured allocated GPU-seconds on one NVIDIA L40S, not optimizer-step counts. Continuation accounting includes common job setup, model/adapter loading, generation or SFT forward/backward work, reward calculation, optimizer updates, and saving. Queue time and endpoint evaluation are excluded from arm matching and reported separately.

## 2. Implementation

The repository implements data freezing and stable IDs, prompt and target construction, exact-answer parsing, binary rewards, endpoint aggregation, paired analysis, GPU-ledger checks, and training audits. TRL 1.20 supplies production SFT and GRPO training, token log-probabilities, clipped ratios, generation, optimizer/scheduler state, gradient accumulation, and checkpoint machinery. PEFT supplies LoRA insertion, freezing, adapter saving, and reloading.

For rewards `r` within a four-completion group, the independently tested reference computes

`A_i = (r_i - mean(r)) / (sample_std(r) + 1e-4)`.

TRL broadcasts each scalar advantage over that response's active completion tokens. The completion mask has shape `(B,T)` and excludes prompt and padding tokens. With the configured `loss_type="dapo"`, token-level importance ratios, one policy iteration, and `beta=0`, active token losses are summed and divided by the generation batch's active-token count. The on-policy ratio is numerically one but retains gradients through current-policy log probabilities. The binary reward and group standardization are not differentiated; gradients reach only the 4,358,144 LoRA parameters.

The installed-version integration tests compare independent scalar losses and leaf-log-probability gradients directly with TRL's production `_compute_loss`, covering unequal response lengths, padding, zero-variance groups, and two-microbatch gradient accumulation. The current exact-environment suite contains 48 passing tests.

This configuration uses DAPO's active-token normalization, but it is **not** the complete DAPO algorithm: it does not implement DAPO's dynamic sampling, asymmetric clipping, or overlong-reward shaping. GRPO was introduced in DeepSeekMath as a group-relative alternative to a learned critic [1]. DAPO later identified uniform-reward groups as a zero-gradient efficiency problem and proposed dynamic sampling among a broader collection of changes [2]. The zero-gradient behavior observed here follows the established mean-centered objective; it is not a new discovery.

## 3. Completed results

### 3.1 Main SFT and fixed validation endpoints

Main SFT completed all 128 updates over exactly 2,048 examples. Training processed 472,329 input tokens in 506.22 seconds; the allocation was 572 seconds. The adapter digest changed, a frozen base-model probe remained identical, and a fresh reload reproduced the saved adapter digest. Peak allocated CUDA memory was 3.30 GB.

| Checkpoint | Accuracy | Difference vs. original | Mean response tokens | Format-valid | Training allocation | Evaluation allocation | Peak eval memory |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 242/256 (94.53%) | — | 313.9 | 254/256 | — | 1,959 s | 3.13 GB |
| Main SFT | 204/256 (79.69%) | −14.84 pp | 82.5 | 256/256 | 572 s | 848 s | 3.14 GB |
| Main SFT → GRPO | **not run** | — | — | — | — | — | — |
| Main SFT → continued SFT | **not run** | — | — | — | — | — | — |

The planned fixed-64 validation schedule was also completed from the preserved checkpoints, without retraining:

| SFT optimizer update | Correct | Format-valid | Truncated | Separate evaluation allocation |
|---:|---:|---:|---:|---:|
| 0 (original) | 60/64 (93.75%) | 63/64 | 0 | part of 256-row endpoint |
| 32 | 54/64 (84.38%) | 63/64 | 1 | 315 s |
| 64 | 54/64 (84.38%) | 64/64 | 0 | 255 s |
| 96 | 53/64 (82.81%) | 64/64 | 0 | 225 s |
| 128 | 53/64 (82.81%) | 64/64 | 0 | part of 256-row endpoint |

The decline was already visible at update 32 and did not recover. These are repeated measurements on the same fixed questions, not independent validation samples; the step-128 subset is extracted from the completed 256-row endpoint. All three intermediate jobs had zero technical failures.

The paired comparison contains 43 questions where original was correct and SFT was wrong, five with the reverse pattern, and 208 ties. The paired accuracy change is −14.84 percentage points. A deterministic 10,000-resample paired bootstrap interval is [−19.92, −9.77] points. This interval resamples the fixed questions only; it does not estimate training-seed variability.

![Validation accuracy at evaluated checkpoints](figures/accuracy_vs_gpu.svg)

Only like-for-like 256-row endpoints appear in this figure; the fixed-64 SFT schedule is tabulated above. The horizontal coordinate is cumulative project allocation at each completed endpoint, so it includes earlier failed allocations rather than retroactively presenting an idealized run.

### 3.2 Reward variation and live optimization

The 64-prompt TRAIN-only diagnostic generated four completions per fixed prompt. It found 22 mixed groups (34.38%), 36 all-correct, and six all-incorrect. Of 256 completions, 195 were correct, 253 were format-valid, one was truncated, and none failed technically. The job allocated 332 GPU-seconds and peaked at 3.29 GB.

The newly supplied operational screen requires at least 8 mixed groups out of 64 with no unresolved scoring/grouping bug. The observed 22 passes this engineering threshold. Because the outcomes had already been inspected before the threshold was supplied, it is a **later operational decision**, not a prespecified statistical test.

The separately fixed 32-group live check then completed every group from the untouched main SFT adapter. Nineteen groups were mixed and 13 all-correct. Those groups corresponded exactly to 19 finite nonzero-gradient updates and 13 zero-gradient updates. Nonzero adapter-gradient L2 norms ranged from 0.2598 to 0.5937. The adapter digest changed; the frozen base probe did not. Training took 174.22 seconds within a 198-second allocation and peaked at 3.51 GB. This verifies live production optimization, not improved reasoning; the feasibility adapter was not evaluated and will not seed either comparison arm.

![Actual GRPO reward variation and gradient norms](figures/grpo_signal.svg)

### 3.3 Resource ledger

Stage 1, including three failed SFT attempts and artifact verification, consumed 1,955 GPU-seconds. The bounded follow-up consumed 4,704 seconds: original endpoint 1,959; main SFT 572; three intermediate SFT evaluations 795; SFT endpoint 848; reward diagnostic 332; live GRPO 198. Cumulative use is **6,659 one-GPU seconds (1.8497 GPU-hours)**, leaving 7,741 seconds under the four-hour authorization. No full continuation was launched.

## 4. Training diagnosis

The five-group Stage 1 GRPO smoke run sampled only correct completions. Group centering therefore produced zero advantages, zero gradient norms, and no adapter change. That result established correct zero-variance behavior but was too small to diagnose task suitability. The later fixed 64-group diagnostic found substantial variation, and the separate fixed live check verified parameter updates without choosing prompts by reward.

The more consequential completed result is that SFT sharply shortened outputs and reduced validation accuracy. Generated tokens fell from 80,352 to 21,124 across the same 256 questions, while exact correctness fell by 38. A later continuation comparison must therefore be described as testing recovery or further change from this particular regressed SFT policy. It cannot support a general claim that supervised fine-tuning is harmful.

One debugging investigation changed the audit but not the objective. TRL 1.20 creates a temporary completion mask, converts it into labels with prompt positions set to `-100`, and removes the temporary column. The first audit incorrectly expected that column to remain and failed before any update. The corrected audit reads the production labels, verifies a masked prompt prefix and supervised completion suffix, and collates unequal examples to prove that padding labels are also `-100`. The 60 failed GPU-seconds remain in the ledger. Other preserved corrections include routing Triton caches away from a full home quota, relaxing an overly strict BF16 logit check only after exact adapter equality was proved, and fixing response-token counts to stop at the first EOS in padded generation batches.

## 5. Remaining controlled comparison

The executable design is prepared but not authorized. `configs/main_comparison.json` freezes 256 uniformly sampled GRPO TRAIN prompts with seed 43 and a separate seed-44 permutation of every SFT TRAIN row. Both arms assert the shared source-adapter digest. Main GRPO uses 256 updates, four completions per prompt, temperature 0.8, top-p 0.95, DAPO token normalization, group reward scaling, token importance ratios, `epsilon=0.2`, `beta=0`, and one policy iteration. Continued SFT uses completion-only loss at `1e-4` and stops at an optimizer boundary against the completed GRPO allocation, reserving time to save.

The remaining static ceiling is 120 GPU-minutes: 25 for each continuation and 35 for each endpoint. Worst-case cumulative usage would be 13,859 seconds, leaving 541 seconds under the existing cap. The 32-update check projects approximately 23 training minutes for 256 GRPO updates. Any failed allocation still counts, stops the sequence, and is not automatically retried.

After both endpoints exist, `scripts/analyze_endpoints.py` will pair all four predictions by question and report accuracy, wins/losses/ties, fixed-question bootstrap intervals, response length, format validity, truncation, tokens, memory, and separate evaluation cost. One training seed cannot estimate training-seed variability.

## 6. Scope and reproducibility

This is a development case study using a TRAIN-derived validation reserve. It is not a final benchmark result. Exact versions are locked in `uv.lock`: Python 3.12.4, PyTorch 2.11.0, Transformers 5.27.0, TRL 1.20.0, PEFT 0.22.0, Datasets 5.2.0, and Accelerate 1.16.0. Reproduction commands and compute-accounting boundaries are in `RUN_MAIN_COMPARISON.md`; machine-readable evidence is under `reports/evidence/` and `reports/figures/`.

The separate final-test plan keeps the official GSM8K test split sealed until checkpoints and interpretation are frozen. It specifies one deterministic evaluation of all four checkpoints on all 1,319 documented test examples [3], with an estimated 6.4 GPU-hour point cost and 12-hour conservative ceiling, requiring separate authorization.

## References

1. Shao et al. (2024), [*DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*](https://arxiv.org/abs/2402.03300).
2. Yu et al. (2025), [*DAPO: An Open-Source LLM Reinforcement Learning System at Scale*](https://arxiv.org/abs/2503.14476).
3. OpenAI, [GSM8K dataset card](https://huggingface.co/datasets/openai/gsm8k), documenting 1,319 examples in the held-out split.
