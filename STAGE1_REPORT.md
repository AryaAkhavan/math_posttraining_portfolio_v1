# Stage 1 report

Status date: 11 December 2026 (Europe/London). Stage 1 is complete. Smoke artifacts validate implementation paths; they are not claims of improved reasoning.

## Environment, data, and tests

- Created an isolated repository without changing existing research projects, caches, environments, or jobs. Unrelated queued jobs remained untouched.
- Ran every GPU operation through Slurm on one NVIDIA L40S (46,068 MiB, driver 580.178.04).
- Locked Python 3.12.4, PyTorch 2.11.0, Transformers 5.27.0, TRL 1.20.0, PEFT 0.22.0, Datasets 5.2.0, and Accelerate 1.16.0 in `uv.lock`.
- Froze the model/tokenizer at `aafeb0fc6f22cbf0eaeed126eff8be45b0360a35` and GSM8K at `740312add88f781978c0658806c59bc2815b9866`.
- Loaded only the immutable official train parquet. The seed-42 split has 7,217 training and 256 validation examples, stable IDs, and zero normalized-question overlap. Regenerating the corrected SFT/GRPO views left train, validation, and ID hashes unchanged.
- All 38 tests pass in the installed remote environment. Three call TRL 1.20's real `GRPOTrainer._compute_loss` and match independent scalar losses and leaf-log-probability gradients at `rtol=0`, `atol=1e-7` for unequal lengths, padding, zero-variance groups, and two-microbatch accumulation.

The first Datasets call asked the repository builder for `split="train"`. It returned no test row to the code, but Datasets also materialized its public test parquet in cache. Preparation now downloads the immutable train parquet by filename. No official test example was inspected, scored, or used.

## Untouched-model baseline

The baseline completed in 484 allocated seconds: one deterministic completion for each of 64 fixed validation IDs, with a 1,024-token cap.

- Correct final answers: 61/64 (95.31%).
- Format-valid: 63/64 (98.44%); truncated: 0; technical failures: 0.
- Response tokens: mean 303.0, median 284, p90 413, range 176–599.
- Generation: 19,394 tokens in 450.53 seconds (43.05 tokens/second).
- Peak CUDA memory: 3,119,497,728 allocated / 3,323,985,920 reserved bytes.

The original prompt requested `Final answer: ...`, while the model naturally emitted boxed answers. Strict single-box support was added and the preserved generations were rescored separately; no output was regenerated, and this is not an RL gain. The three errors were one unsupported LaTeX-fraction/model-protocol case and two valid but wrong final values. The fixed-order sample is in `results/baseline_original_rescored/error_sample.json`.

## Reward-signal check

The reward-signal check completed in 1,030 seconds. It sampled four completions for each of 32 fixed training prompts at temperature 0.8, top-p 0.95, seed 20261212.

- Mixed groups: 4/32 (12.5%).
- All-correct: 28/32 (87.5%); all-incorrect: 0/32.
- Correct completions: 123/128 (96.09%); format-valid: 127/128 (99.22%).
- Truncated: 0; technical failures: 0.
- Four-completion generation: 970.90 seconds total (30.34 seconds/group).
- Peak CUDA memory: 3,239,549,440 allocated / 3,433,037,824 reserved bytes.

The first sampled evaluator counted batch padding as generated tokens. Rewards, decoded text, groups, elapsed time, and memory were unaffected. `completion_token_span` now stops at the first EOS and has regression tests; the affected signal token-throughput field is excluded from planning.

## SFT smoke test

The completed path used 64 fixed rows, completion-only loss, LoRA rank 16/alpha 32 on `q_proj`, `k_proj`, `v_proj`, and `o_proj`, batch size 1, accumulation 4, learning rate `2e-4`, and 15 optimizer updates.

- Trainable: 4,358,144 / 1,548,072,448 parameters (0.2815%); the frozen base probe remained unchanged.
- The real TRL labels masked 117 prompt tokens and supervised 46 completion tokens in the audited sequence; an unequal two-row batch added eight padding tokens, all labelled `-100`.
- Adapter digest changed by step 5. Checkpoint 5 contains optimizer, scheduler, RNG, and trainer state; the resumed run reached step 15 with a complete 1–15 log history and continued learning-rate schedule.
- All logged losses and gradients were finite. Gradient norms ranged from 0.2778 to 0.6114.
- The 15 updates processed 14,472 input tokens. Phase 1 and resumed training took 13.28 and 13.77 seconds. First-update compilation took 7.96 seconds; later phase-1 updates averaged 1.12 seconds. The resumed first update took 3.22 seconds and the remaining updates were about 0.98–1.15 seconds.
- Peak training CUDA memory was 3,290,967,552 allocated / 3,477,078,016 reserved bytes.
- The pre-save, checkpoint-15 reload, and final-adapter reload digests are identical. Checkpoint-15 and final safetensor SHA-256 values match. Fresh-load logits have max/mean absolute difference 0, cosine 0.999996, and the same top token.

Three bounded attempts exposed real integration issues. The first failed after 60 seconds because the audit expected TRL's temporary completion-mask column after TRL had consumed it into labels. The second failed after 67 seconds because Triton tried to compile under a full home quota; caches now point to configurable scratch storage. The next allocation successfully trained and saved everything in 102 seconds, then its overly tight BF16 in-memory/reload logit check failed. An artifact-only allocation verified the completed result in 56 seconds without retraining.

## GRPO smoke test

The GRPO smoke allocation completed five TRL GRPO updates in 156 seconds from the verified, trainable SFT adapter. The configured objective was unchanged: DAPO active-token normalization, group-scaled rewards, token-level importance ratios, `epsilon=0.2`, one policy iteration, `beta=0`, and therefore no reference model or KL penalty.

- Model+adapter load: 2.02 seconds; training section: 97.82 seconds.
- Warm update: 26.69 seconds. Four later updates averaged 17.44 seconds (range 10.64–21.08).
- Production completion masks covered 6,221 active response tokens across 20 completions, or 311.1 tokens/completion.
- Peak CUDA memory: 3,687,708,672 allocated / 4,177,526,784 reserved bytes.
- Corrected prompt lengths across the 32-row smoke pool were 104–188 tokens (4,544 total), all below the 512-token cap. The original summary's value of 2 counted tokenizer dictionary keys; `prompt_length_correction.json` preserves and corrects that audit without a GPU rerun.

All five newly sampled groups were all-correct. Their advantages were exactly zero, loss was zero, gradients were finite but zero-valued, and the adapter digest did not change. This is the mathematically correct behavior, not a successful policy update. The installed-TRL tests demonstrate non-zero, correctly normalized gradients for controlled mixed rewards, but this production sample did not verify an actual parameter update.

## GPU budget

Actual allocation was 1,955 one-GPU seconds (0.5431 GPU-hours), including every failure:

- baseline: 484 seconds;
- reward signal: 1,030 seconds;
- SFT attempts/verification: 60 + 67 + 102 + 56 seconds;
- GRPO: 156 seconds.

This leaves 12,445 seconds under the hard four-GPU-hour limit. The final reduced static wall-time plan was 119 minutes. No full experiment was launched.

## Conclusion and recommendation

The repository now has a working evaluator, exact reward, completion-only SFT with genuine checkpoint resumption, and a production TRL GRPO path with audited masks, rewards, normalization, gradients, memory, timing, and saved adapters. The untouched model is already strong on this GSM8K development reserve. Reward variation was sparse before SFT (12.5%) and absent in the five post-SFT GRPO groups, so Stage 1 does not justify the full GRPO comparison yet.

The recommended next action is the pre-registered promotion gate in `MAIN_RUN_PLAN.md`: run the main SFT branch, then measure four-sample reward variation on a broader, uniformly seeded TRAIN-only prompt set. Launch the main GRPO-versus-compute-matched-SFT continuation only if that post-SFT gate has useful mixed-group frequency and no parser/truncation fault. Otherwise stop and reassess task difficulty in a separately approved scope rather than spending compute on zero-advantage updates.
