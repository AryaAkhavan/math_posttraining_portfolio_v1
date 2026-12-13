# Stage 1 walkthrough

This repository keeps the production path conventional—TRL and PEFT do the model training—while exposing the central masking and GRPO equations as small PyTorch functions that can be explained at a whiteboard.

## Data flow

`scripts/prepare_data.py` downloads the immutable official GSM8K train parquet directly, groups equal normalized questions, and freezes a seed-42 split into `data/train.jsonl` (7,217 rows) and `data/validation.jsonl` (256 rows). Stable IDs contain the source index and a question hash. The same script produces two training views from the train side only:

1. `sft_train.jsonl` pairs a question-only chat prompt with the worked GSM8K solution and one terminal numeric box.
2. `grpo_train.jsonl` pairs that same prompt with only the exact final value used by the reward function.

`scripts/evaluate.py` joins fixed ID lists back to the frozen rows, builds the same chat prompt at runtime, generates completions, and stores one record per completion before aggregating correctness, format, truncation, failure, timing, and memory metrics. SFT consumes the prompt/completion view and writes a LoRA adapter plus Trainer checkpoints. GRPO loads that saved adapter as trainable, samples responses from the prompt-only view, sends decoded responses and aligned references to the binary reward, and saves a new adapter and detailed audits. The official test split is outside this flow.

For the bounded follow-up, data preparation freezes three additional selections before observing outcomes: all 256 development-validation IDs, 64 uniformly seed-sampled TRAIN IDs for the post-SFT signal diagnostic, and 32 uniformly seed-sampled TRAIN IDs for the conditional GRPO live-update check. Their hashes are recorded in `reports/followup_plan.json`. The main SFT configuration consumes exactly `128 updates × 16 examples/update = 2,048 examples`, so the fixed prefix is traversed once. Original and post-SFT evaluations use the same validation ID file, prompt builder, parser, token cap, and evaluator.

## One SFT batch

`scripts/train_sft.py` reads conversational prompt-completion rows from `data/sft_train.jsonl`. The prompt contains the system instruction and GSM8K question; the completion contains the worked solution and ends in exactly one numeric `\\boxed{...}` answer. `SFTConfig(completion_only_loss=True)` asks TRL to build a binary completion mask. Before training, the script obtains a real batch from TRL's collator and asserts that prompt and padding labels are `-100` while completion labels remain supervised. PEFT freezes every base-model parameter and makes only rank-16 LoRA matrices on `q_proj`, `k_proj`, `v_proj`, and `o_proj` trainable.

For a causal-LM label at token position `t`, the model predicts that token from positions before `t`. TRL handles this one-token shift internally. Our audit checks the labels and mask at the collator boundary, then checks finite loss and gradients at every optimizer update.

## One GRPO update

For one prompt, TRL samples four completions. `src/math_posttraining/rewards.py` maps each completion to exactly one scalar: 1 only when `src/math_posttraining/answers.py` finds one unambiguous, numerically correct terminal marker; otherwise 0. The preferred model-native marker is a single numeric `\\boxed{...}` expression. The earlier `Final answer: ...` form remains accepted for compatibility, but multiple markers, malformed boxes, and free-floating numbers are rejected. The gold answer never enters the prompt.

For group rewards `r` of shape `(4,)`, `compute_group_relative_advantages` in `src/math_posttraining/grpo_reference.py` implements

`A_i = (r_i - mean(r)) / (sample_std(r) + 1e-4)`.

Each scalar advantage is broadcast across that completion's response tokens. For policy log probabilities of shape `(B, T)`, the completion mask has the same shape and is one only on real response tokens. With the configured `loss_type="dapo"`, `beta=0`, `num_iterations=1`, and token-level importance ratios, the educational function computes the on-policy ratio `exp(log_pi - stop_gradient(log_pi))`, multiplies it by the advantage, sums only active response tokens, and divides by TRL's generation-batch active-token normalizer. The ratio is numerically one but retains the policy gradient. There is no reference model or KL term because beta is zero.

Backpropagation follows this path: binary completion rewards → sample-standardized group advantages → advantages broadcast to active response tokens → DAPO token loss → policy-logit gradients → LoRA parameter gradients. An all-equal reward group has zero advantages and therefore contributes no policy-gradient signal. The reward and standardization are not differentiated; only the sampled policy log probabilities connect the loss to trainable parameters.

TRL handles generation, log-probability extraction, its clipped-ratio production loss, gradient checkpointing, optimizer state, and LoRA updates. The narrow `AuditedGRPOTrainer` in `scripts/train_grpo.py` observes TRL's actual completion masks, advantages, and DAPO token normalizer without replacing its loss.

The separate 32-prompt signal run is the gate for the smoke test. For this implementation check only, `order_smoke_rows_by_reward_variation` puts training prompts with previously observed mixed rewards first, records every selected ID, and fails if the fixed signal run found none. This increases—but cannot guarantee—the chance that five newly sampled groups exercise a non-zero policy gradient without changing the reward or objective. The main comparison does not use this ordering or select prompts by outcome.

The follow-up live-update check is deliberately different from that Stage 1 smoke selection. Its 32 IDs and order are fixed before the 64-prompt diagnostic runs, `--signal-predictions` is not passed, and all 32 groups run if the diagnostic contains any mixed group. This makes the check suitable for verifying production parameter updates without choosing prompts after seeing their rewards. It remains an implementation diagnostic, not evidence of better held-out accuracy.

## Focused correction and installed-version check

The first independent draft used population standard deviation and a generic old-policy clipped surrogate. That did not precisely describe the configured TRL objective. It was corrected to TRL 1.20's sample standard deviation and its one-iteration on-policy DAPO normalization. `tests/test_trl_objective_integration.py` calls the installed TRL 1.20 `_compute_loss` path with controlled leaf log probabilities and compares both scalar losses and per-token gradients to the independent function. It covers unequal response lengths, right padding, zero-variance reward groups, and a two-microbatch accumulation window. The focused pre-execution revision passes all 58 tests in the exact installed environment. If the pinned TRL version or production objective changes, the assertions fail instead of silently presenting a stale equation.

The untouched model naturally emitted boxed answers even when the first prompt requested a `Final answer:` line. Its 64 preserved generations initially scored as format failures, revealing a parser/prompt mismatch rather than a model-quality result. The correction added strict single-box parsing, changed future prompts and SFT targets to that same protocol, and rescored the preserved generations separately—without regenerating or relabelling the original output. This parser correction does not change the configured training objective.

A later artifact check found that `generate(num_return_sequences=4)` right-pads every sampled sequence to the longest response in its group. The first evaluator counted that padding as response tokens, although decoded answers and rewards were unaffected. `completion_token_span` now stops at the first EOS (Qwen uses the same ID for padding), with a focused regression test. The affected signal-run token counts are not used as throughput evidence; baseline single-completion lengths and TRL's active completion masks remain exact.

An earlier data-loading call requested the train split through the repository builder. Datasets returned only train rows to the code, but also materialized the public test parquet in its cache. Preparation now downloads the immutable train parquet by filename and opens it through the Parquet loader, so the official test split is neither loaded nor inspected.

The first SFT allocation failed before any optimizer update because its audit expected TRL's temporary `completion_mask` to remain in the prepared dataset. Inspection of the installed TRL 1.20 source showed that TRL intentionally consumes that mask while building `labels` and then removes the column. The corrected audit treats retained labels as the production loss mask, checks a contiguous `-100` prompt prefix and supervised completion suffix, and collates two unequal sequences to verify that attention-mask padding also has label `-100`. The training objective itself was unchanged, and the failed 60 GPU-seconds remain in the budget ledger.

The corrected SFT retry reached its first forward pass, where Triton's fused RMSNorm compilation tried to write under the already-full home quota and failed. `slurm/common.sh` now routes both Triton and PyTorch extension caches to project scratch. The second failed allocation (67 seconds) is also retained in the ledger; no optimizer update occurred in either failed attempt.

The next SFT allocation completed all training, checkpointing, and saving, then failed only because an in-memory versus reloaded BF16 logit tolerance was too tight. The completed artifacts were reused: `scripts/verify_sft_artifact.py` proved that the pre-save, checkpoint-15, and final reload adapter digests are identical, the two saved safetensor hashes match, fresh-load logits match exactly, and checkpoint steps 5→15 retain optimizer/scheduler state. No training was repeated for this verification.

The first GRPO summary reported two-token prompts because `apply_chat_template(..., return_dict=True)` was measured with `len(result)`, which counts dictionary keys. `validate_prompt_lengths` now reads `result["input_ids"]`; regression tests cover the return shape. A CPU-only correction over the exact selected rows records the real 104–188 token range, so no GPU rerun was needed.

## What the production GRPO result means

The separate signal run found four mixed groups among 32 prompts, but the five newly sampled groups after SFT were all correct. TRL correctly produced zero advantages, zero loss, and no adapter change. This verifies the zero-variance path and exposes a task-signal blocker; it does not verify a production parameter update. The controlled installed-TRL tests still verify the non-zero gradient equation for mixed rewards. Running more seeds simply to obtain an update would bias the smoke result, so the main comparison remains behind a post-SFT reward-variation gate.

The broader pre-registered follow-up changed the evidence without rewriting the Stage 1 result. On 64 uniformly selected post-SFT TRAIN prompts, 22 groups were mixed, 36 all-correct, and six all-incorrect. That passed the development gate. The separately fixed 32-group live check then observed 19 mixed and 13 all-correct groups. The mixed groups produced exactly 19 nonzero-gradient optimizer steps, while the uniform groups produced exactly 13 zero-gradient steps. The LoRA digest changed across the complete run and the frozen-base probe did not. Thus the real TRL/PEFT path now verifies a production parameter update, while still making no held-out-improvement claim.

The same-ID endpoint also exposed an important modeling result: main SFT fell from 242/256 to 204/256 exact answers and reduced generated tokens from 80,352 to 21,124. The evaluator settings did not change. This makes later continuation results interpretable as recovery or further change from a regressed, much shorter-output SFT policy—not a clean demonstration that SFT first improved the task.

## Freeze and checkpoint boundaries

The SFT smoke run starts with a fresh LoRA adapter, stops after step 5 with a full Trainer checkpoint, and resumes the same run to step 15 with optimizer and scheduler state. Its final adapter is saved and reloaded onto a fresh base model; fixed-input logits must agree within the recorded tolerance. GRPO then loads that SFT adapter once with `is_trainable=True`. A frozen-base probe must remain byte-for-byte unchanged, while the adapter digest must change when mixed rewards provide a learning signal.

These smoke artifacts verify implementation paths. They are not evidence that either SFT or GRPO improves mathematical reasoning.

## Completed compute-matched comparison

`configs/main_comparison.json` is the frozen execution configuration for the continuation attempt. Data preparation freezes 256 seed-43 TRAIN prompts for GRPO and a separate seed-44 permutation of all 7,217 TRAIN rows for continued SFT. Both training entry points load `checkpoints/main_sft/final_adapter` and assert its expected digest, so neither can accidentally branch from the feasibility adapter.

GRPO runs 256 groups with the same tested objective and writes recoverable Trainer checkpoints every 64 updates. Both training jobs derive their deadline from Slurm's allocation start/end timestamps, so common setup, model loading, training, saving, and cleanup share the measured boundary. The GRPO callback reserves 60 seconds for saving plus at least 30 seconds for another update; if all 256 updates cannot fit, it saves an explicitly incomplete adapter and Trainer state, exits nonzero, and blocks later phases. Continued SFT loads the shared adapter as trainable, uses completion-only loss at `1e-4`, and stops only after a complete optimizer update. Its effective deadline is the earlier of the Slurm end and allocation-start plus the completed GRPO allocation, with 45 seconds reserved for saving and at least 10 for a possible next update. `scripts/summarize_compute_match.py` records the observed allocation difference instead of claiming exact equality.

Both new endpoints reuse the same 256 IDs and evaluator. The evaluator retains partial records under an `INCOMPLETE` marker if its scheduler guard fires, and such records cannot become an endpoint. `scripts/analyze_endpoints.py` requires exactly one deterministic completion for every frozen ID, rejects missing, extra, duplicated, or technically failed records, and retains format failures and truncations as scored outcomes. It reports the direct primary contrast `main_grpo_minus_continued_sft`—percentage-point difference, paired wins/losses/ties, and a seeded 10,000-resample fixed-question interval—alongside comparisons with main SFT and the original model. That interval describes variation across the fixed questions only; one training seed cannot estimate seed-to-seed training variation. `scripts/build_report_assets.py` then regenerates figures from saved evidence without inventing points for unrun arms.

## What happened at the execution boundary

Main-GRPO job `8728865` verified the frozen source-adapter digest and data hashes, then ran the real TRL/PEFT path for 211 of 256 updates. Its observed maximum update duration was 51.01 seconds. With 60 seconds reserved to save, the full-allocation guard stopped before starting work that could overrun the Slurm boundary. It wrote a recoverable `checkpoint-211` containing optimizer, scheduler, and RNG state, saved an explicitly incomplete adapter, and raised rather than relabelling 211 updates as the planned arm.

Among those 211 fixed-order groups, 104 were mixed, 93 all-correct, and 14 all-incorrect. Group centering made the 107 uniform groups zero-gradient and the 104 mixed groups nonzero-gradient; the LoRA digest changed while the frozen base probe stayed identical. This is a useful confirmation of the reward-to-gradient path described above, but the phase validator correctly rejects it as an endpoint. Continued SFT and both new evaluations therefore never ran, and no direct GRPO-minus-continued-SFT estimate exists.

The authorized recovery resumes rather than replays those updates. A CPU
preflight verifies model, optimizer, scheduler, Trainer, and RNG files; matches
the checkpoint adapter to the preserved incomplete adapter; and validates the
211 recorded groups against rows 0–210 of the fixed dataset. Transformers loads
the checkpoint adapter and Trainer state, skips exactly 211 unshuffled batches,
then restores checkpoint RNG before row 211 is generated. An `on_train_begin`
assertion checks both global step 211 and the audited checkpoint adapter digest.
New reward records must cover fixed call indices 211–255. Recovery output is
separate, so the original incomplete records remain immutable.

The preflight and live assertions passed, but the 15-minute resume completed
only call indices 211–245. The tail's 35 updates averaged 19.89 seconds after
warmup and included a 51.56-second maximum, so the full-allocation guard saved
checkpoint 246 before the remaining ten updates. Sixteen mixed resumed groups
produced sixteen nonzero-gradient updates; nineteen uniform groups produced
zero gradients. Because the output is still `INCOMPLETE`, neither this adapter
nor checkpoint 246 enters endpoint evaluation. The no-chaining rule also means
the authorized fresh-run alternative was not submitted after the resume.

The checkpoint-246 recovery adds a recursive history check rather than treating
the latest directory as a monolithic run. It validates groups 0–210 from the
first allocation and 211–245 from the second, requires the saved 246-group
concatenation to equal those preserved segments, and checks tensor-audit counts
and adapter digests at both allocation boundaries. Only then may Transformers
restore step 246 and fast-forward the fixed dataloader to group 246. The ten new
groups are written to a third directory; earlier checkpoints and audit records
remain unchanged.

That final recovery completed all ten remaining groups. Five were mixed and
produced nonzero LoRA gradients; five were uniform and produced zero gradients.
Across the complete 256-group arm, the counts are 125 mixed and 131 uniform,
with a changed adapter and unchanged frozen-base probe.

The first continued-SFT allocation exposed a configuration compatibility bug
before training: Transformers 5.27/TRL 1.20 names the zero-warmup argument
`warmup_steps`, not `warmup_ratio`. Manifest, data, adapter, GPU, and budget
checks had passed, but `SFTConfig` construction raised before `SFTTrainer` or an
optimizer existed. The 25-second failure remains an immutable ledger entry.

The separately authorized retry used a new phase and output directory. Its
preflight constructed the exact production `SFTConfig` in the pinned
environment and verified the original shared main-SFT adapter digest. The
retry kept learning rate `1e-4`, linear scheduling over the frozen 704-step
horizon, `warmup_steps=0`, fixed seed-44 order, completion-only masking, batch
size one, and 16-step gradient accumulation. The Slurm-derived 2,344-second
compute target stopped the run after optimizer update 526, before the 704-step
safety ceiling. A later CPU-only reconciliation found that the original
`526 × 16 = 8,416` metadata calculation was an upper bound, not the exact
count. The first pass has 451 full 16-example updates and one one-example
flush; the next 74 updates consume 1,184 rows. The exact total is therefore
`7,217 + 1,184 = 8,401` examples, or 1.164057 fixed-order passes. The raw run
summary remains historical evidence, while current reporting records both its
8,416 field and the 15-example correction. Only 4,358,144 LoRA parameters were
trainable; their
digest changed from `2f1a20...` to `e823e8...`, while the frozen base probe was
identical. The production label audit counted 176 masked prompt tokens, 75
supervised completion tokens, and 63 collated padding tokens.

The successful SFT attempt allocated 2,293 seconds, 51 seconds (2.18%) below
GRPO's 2,344 seconds. Counting the preserved failed attempt gives 2,318 total
SFT seconds, 26 seconds (1.11%) below GRPO. The code reports both quantities;
it does not move the compute target after seeing the run.

## Endpoint data flow and result

After both training validators passed, the jobs ran sequentially through the
same `scripts/evaluate.py` path. The GRPO job first checked its final adapter
against the recorded SHA-256. Each evaluator then joined the same 256 IDs to
the frozen validation rows, constructed the same question-only chat prompt,
used deterministic decoding with `max_new_tokens=1024`, and applied the same
strict terminal-answer parser. The official test split remained unopened.

The resulting accuracies were 242/256 for the original model, 204/256 for the
shared SFT adapter, 210/256 for the GRPO continuation, and 211/256 for continued
SFT. GRPO had one format failure; continued SFT had none. Neither continuation
had a truncation or technical failure. Their mean output lengths were 82.01 and
87.34 generated tokens, respectively, and their evaluation allocations were
915 and 914 seconds.

`scripts/analyze_endpoints.py` aligns correctness by stable example ID before
subtracting it. For the primary GRPO-minus-continued-SFT contrast, GRPO won 16
examples, lost 17, and tied 223, giving −0.390625 percentage points. The seeded
10,000-resample fixed-question interval is [−4.6875, +3.90625] percentage
points. This interval captures question sampling variation for the frozen
models; it does not capture training-seed variation. With one seed and a
TRAIN-derived development reserve, the proper conclusion is that this run did
not resolve an advantage for GRPO over comparable-compute continued SFT.

## CPU-only post-hoc diagnosis

The exploratory diagnosis in
`reports/COMPARISON_CPU_DIAGNOSIS_2026-12-13.md` reads only the preserved data,
tokenizer, run summaries, and endpoint completions. It does not generate new
text or inspect the official test split. The audit reconstructs TRL 1.20's
conversational prompt-completion boundary by separately applying the Qwen chat
template to the prompt and full conversation, then taking their common token
prefix. Across all 7,217 SFT rows, the reconstructed prompt boundary matched,
every label target matched `sft_completion`, EOS was present, no completion
was truncated, and no example was fully masked.

The saved responses nevertheless show a strong style association: original
responses had a median 292 generated tokens and 120/256 used code fences,
whereas shared-SFT responses had a median 75 tokens and no code fences, close
to the training target median of 83 assistant-content tokens. This establishes
target-style imitation, not that response length caused the accuracy change.
The same diagnosis manually classifies the 43 original-correct/shared-SFT-wrong
cases and all 33 disagreements between the two continuations. Those annotations
are explicitly post hoc and were not used to tune any model or to revise the
prespecified comparison.

## Ownership boundary

Our code owns immutable data selection, prompt construction, exact parsing and
rewards, reward/ID alignment, reference advantages and DAPO loss, label and
completion-mask audits, parameter digests, deadline guards, append-only GPU
accounting, endpoint validation, and paired statistics. TRL owns production
generation, response log probabilities, group-relative advantage plumbing,
DAPO reduction, gradient accumulation, optimizer and scheduler stepping, and
Trainer checkpoint restoration. PEFT owns LoRA injection and adapter
serialization; Transformers owns the base model, tokenizer, causal-LM forward
pass, and deterministic generation. The independent functions and installed
TRL tests verify the production objective without replacing it.
