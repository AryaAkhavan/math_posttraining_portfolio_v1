# Post-training Mathematical Reasoning Under a Fixed Compute Budget

Technical report v5 — 13 December 2026

## Abstract

This one-seed development study asks: **after shared supervised fine-tuning, what does GRPO add relative to additional supervised training under a comparable measured GPU budget?** Both continuation arms started from the same `Qwen/Qwen2.5-Math-1.5B-Instruct` LoRA adapter. GRPO used 2,344 one-L40S seconds across a faithful multi-resume execution; successful continued SFT used 2,293 seconds, or 2,318 seconds after including a preserved 25-second failed setup attempt. On the same 256 fixed TRAIN-derived validation questions, GRPO scored 210/256 (82.03%) and continued SFT scored 211/256 (82.42%). The direct GRPO-minus-continued-SFT estimate was −0.390625 percentage points: 16 paired wins, 17 losses, and 223 ties. A seeded 10,000-resample fixed-question 95% bootstrap interval was [−4.6875, +3.90625] points. This run therefore did not resolve an advantage for GRPO. Both continuations modestly recovered from the shared SFT checkpoint's 204/256 score but remained below the original model's 242/256. The official GSM8K test split remained unopened.

## 1. Question and evidence boundary

The comparison is deliberately narrow. The source checkpoint, data IDs, prompt, parser, reward, generation cap, decoding mode, and endpoint evaluator were fixed before the continuation results. Both arms update only rank-16 LoRA matrices on attention projections; the 1.54B-parameter base model remains frozen. The validation reserve contains 256 examples split from GSM8K TRAIN with stable IDs. It is suitable for development decisions, not a final benchmark.

The endpoint protocol is one deterministic completion per question with `max_new_tokens=1024`. Correctness requires one unambiguous terminal numeric answer under the same strict parser used by the reward. Format failures remain incorrect outcomes. Missing, duplicated, technically failed, or incomplete records make an endpoint invalid. The paired interval resamples these 256 fixed questions; it does not estimate variation across training seeds.

## 2. Training implementations

### 2.1 Shared SFT checkpoint

The main SFT branch consumed 2,048 fixed examples in one epoch and 128 optimizer updates. It changed the LoRA adapter and left the frozen base probe unchanged. Its endpoint was unexpectedly worse and much shorter than the original model: 204/256 correct with 82.52 mean generated tokens, compared with 242/256 and 313.88 tokens for the original. The continuation comparison therefore asks which method better recovers from this particular regressed policy, not whether post-training beats the untouched model.

### 2.2 GRPO

For each of 256 fixed TRAIN-only prompts, TRL generated four completions. The binary exact-answer rewards were standardized within each group with sample standard deviation and epsilon `1e-4`. With `beta=0`, `num_iterations=1`, and `loss_type="dapo"`, uniform-reward groups have zero advantages and no policy-gradient update. Mixed groups pass gradients through response-token log probabilities into trainable LoRA weights. Independent PyTorch calculations are tested against installed TRL 1.20 for loss values and gradients under unequal lengths, padding, zero-variance groups, and gradient accumulation.

The arm required three preserved allocations. Job `8728865` stopped safely at update 211; job `8751349` faithfully resumed to 246; job `8752209` restored adapter, optimizer, scheduler, Trainer, RNG, and fixed data position and finished at 256. Recursive preflight validated both earlier reward/tensor histories and adapter-digest continuity. Across 1,024 completions, the 256 groups contained 125 mixed, 114 all-correct, and 17 all-incorrect groups. Exactly 125 updates had nonzero LoRA gradients and 131 uniform groups had zero gradients. Total allocation was 2,344 seconds. The final adapter SHA-256 is `1bc0d8d75a2c6b21e2fbb8fbd01ed3805ef7b7c033dd7ac266032d9c3681c17c`.

### 2.3 Continued SFT

Continued SFT began from the same original shared main-SFT adapter, whose digest `2f1a20b3eb7227434a1893a17208469457c09d0abcaabe043f98fd8ec2b17c8e` was verified before optimization. The frozen settings were learning rate `1e-4`, linear scheduling, zero warmup, fixed seed-44 data order, completion-only labels, batch size one, and gradient accumulation 16. The 704-step schedule horizon was a safety ceiling derived before execution; wall-clock matching, not reaching 704, was the target.

The first allocation, job `8752246`, failed before trainer construction because pinned Transformers 5.27 / TRL 1.20 accepts `warmup_steps`, not `warmup_ratio`. It used 25 seconds and made zero updates. That record remains immutable. The distinct corrected job `8755041` used `warmup_steps=0`, passed the exact pinned-constructor test, and wrote to a new directory. Its deadline guard stopped after update 526, consuming 8,416 examples or 1.164 fixed-order passes. Training took 2,216.35 seconds inside a 2,293-second allocation. Peak allocated/reserved memory was 3.30/3.51 GB. The 4,358,144 trainable LoRA parameters changed to digest `e823e86c944eb4f34df657b41314f7ab2e10dc45ca67f8f1e9e6ddd1221b3f6b`; the frozen base probe did not.

The successful attempt was 51 seconds (2.18%) below GRPO. Counting the failed 25 seconds, SFT used 2,318 seconds, 26 seconds (1.11%) below GRPO. Both differences are reported; the 2,344-second target was not changed after observing them.

## 3. Endpoint results

| Model | Correct | Format failures | Truncations | Mean / median output tokens | Eval GPU-s |
|---|---:|---:|---:|---:|---:|
| Original | 242/256 (94.53%) | 2 | 0 | 313.88 / 292.0 | 1,959 |
| Shared main SFT | 204/256 (79.69%) | 0 | 0 | 82.52 / 75.0 | 848 |
| Main SFT → GRPO | 210/256 (82.03%) | 1 | 0 | 82.01 / 77.5 | 915 |
| Main SFT → continued SFT | 211/256 (82.42%) | 0 | 0 | 87.34 / 80.5 | 914 |

All endpoints had zero technical failures. GRPO generated 20,994 tokens in 850.08 seconds; continued SFT generated 22,358 in 849.08 seconds. The similar evaluation allocations confirm that endpoint cost did not drive the training compute comparison.

The prespecified direct paired result was:

| Contrast | Difference | Wins | Losses | Ties | Seeded fixed-question 95% interval |
|---|---:|---:|---:|---:|---:|
| GRPO − continued SFT | −0.390625 points | 16 | 17 | 223 | [−4.6875, +3.90625] |
| GRPO − shared SFT | +2.34375 points | 9 | 3 | 244 | [−0.390625, +5.078125] |
| Continued SFT − shared SFT | +2.734375 points | 20 | 13 | 223 | [−1.5625, +7.03125] |
| Shared SFT − original | −14.84375 points | 5 | 43 | 208 | [−19.921875, −9.765625] |

The primary interval includes effects favoring either continuation. With one training seed, it cannot support equivalence, non-inferiority, or a general algorithm ranking. Both continuation estimates versus shared SFT are small and their fixed-question intervals include zero. The largest and clearest measured effect is the earlier main-SFT regression relative to the original model.

## 4. Resource accounting

The append-only ledger contains every successful and failed allocation.

| Boundary | Used | Authorized | Remaining |
|---|---:|---:|---:|
| Cumulative development | 13,150 s (3.6528 h) | 21,600 s | 8,450 s |
| Controlled comparison | 6,491 s (1.8031 h) | 14,400 s | 7,909 s |

Comparison cost comprises 2,344 seconds for GRPO training, 25 seconds for failed SFT setup, 2,293 seconds for successful SFT, 915 seconds for GRPO evaluation, and 914 seconds for continued-SFT evaluation. No reservation remains. The two unrelated queued jobs were untouched.

## 5. Implementation lessons and bugs

The project preserved failures because they are useful engineering evidence:

1. TRL consumes its temporary completion mask into `labels`; the audit was corrected to inspect the actual `-100` production label mask rather than expecting the temporary column.
2. Triton and extension caches had to be routed from a full home quota to project scratch.
3. A BF16 reload audit needed BF16-consistent loading rather than comparing against an unintended dtype path.
4. Generated batches required EOS-aware response spans so right-padding was not counted as completion length.
5. The GRPO deadline guard preserved complete resumable Trainer state; multi-resume validation had to prove both historical segments rather than trust only the latest concatenated file.
6. The SFT compatibility failure exposed `warmup_ratio` versus `warmup_steps`; the correction was constructor-tested in the exact pinned environment before the single authorized retry.

None of these fixes changed the configured GRPO objective, reward, endpoint protocol, or frozen scientific inputs.

## 6. Conclusion and next decision

In this development run, GRPO did not add a resolved exact-answer advantage over comparable-compute continued SFT after the shared SFT checkpoint. The point estimate slightly favored continued SFT, but the direct fixed-question interval is wide enough to contain practically meaningful effects in either direction. Both continuations recovered roughly 2–3 points from the shared SFT checkpoint and remained about 12 points below the original model.

The next decision should not be an automatic larger experiment. First inspect why the shared main-SFT objective caused a 14.84-point development regression and strong response shortening. If the original frozen question is retained, the cleanest extension is to repeat only the two continuation arms with additional prespecified training seeds from the same shared checkpoint and analyze seed-level variation. The official test split should remain sealed until a final checkpoint-selection rule and seed plan are fixed.

## References

1. Shao et al. (2024), [*DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*](https://arxiv.org/abs/2402.03300).
2. Yu et al. (2025), [*DAPO: An Open-Source LLM Reinforcement Learning System at Scale*](https://arxiv.org/abs/2503.14476).
3. OpenAI, [GSM8K dataset card](https://huggingface.co/datasets/openai/gsm8k).
