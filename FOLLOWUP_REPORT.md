# Bounded follow-up report

Status date: 12 December 2026 (Europe/London). The authorized follow-up is complete. This is a development diagnostic, not evidence that the GRPO checkpoint improves held-out performance. The full GRPO-versus-continued-SFT comparison was not launched.

## Main SFT branch

The main branch consumed the fixed first 2,048 SFT rows exactly once: batch size 1, accumulation 16, 128 optimizer updates, completion-only loss, learning rate `2e-4`, and the unchanged rank-16 q/k/v/o LoRA configuration.

- The run processed 472,329 input tokens in 506.22 training seconds (about 933 tokens/second). The allocation was 572 seconds.
- All 4,358,144 trainable parameters were LoRA parameters. The adapter digest changed, the frozen embedding probe did not, and a fresh reload reproduced the saved adapter digest exactly.
- Warm-up took 7.96 seconds; the other 127 updates averaged 3.88 seconds. Peak CUDA memory was 3,298,975,232 allocated / 3,619,684,352 reserved bytes.
- Checkpoints 32, 64, 96, and 128 and the final adapter are preserved. The earlier smoke adapter and checkpoints are separate and unchanged.

The planned deterministic 64-row checkpoint schedule was completed from the preserved adapters without retraining. Correctness was 60/64 for the original model, then 54/64, 54/64, 53/64, and 53/64 at updates 32, 64, 96, and 128. The last value is the same 64-row subset extracted from the completed 256-row endpoint. The three separate intermediate jobs allocated 315, 255, and 225 seconds; all had zero technical failures.

## Same-ID endpoint evaluation

Both checkpoints used the same 256 fixed validation IDs, current prompt, strict parser, deterministic generation, and 1,024-token cap.

| Checkpoint | Correct | Format-valid | Truncated | Technical failures | Generated tokens | Generation seconds |
|---|---:|---:|---:|---:|---:|---:|
| Original | 242/256 (94.53%) | 254/256 | 0 | 0 | 80,352 | 1,901.70 |
| Main SFT | 204/256 (79.69%) | 256/256 | 0 | 0 | 21,124 | 788.42 |

Main SFT reduced exact-answer correctness by 38 examples, or 14.84 percentage points. Its responses averaged 82.5 generated tokens versus 313.9 for the original. The faster endpoint is therefore an output-length result, not higher raw decoding throughput: measured token throughput was 26.79 tokens/second after SFT versus 42.25 originally. This unexpectedly large shortening and accuracy regression is central to interpreting any later continuation comparison.

## Post-SFT learning signal

The pre-registered diagnostic sampled four completions for each of 64 uniformly selected TRAIN-only prompts. Its ID hash was frozen before any outcome was observed.

- Mixed groups: 22/64 (34.38%).
- All-correct groups: 36/64 (56.25%); all-incorrect: 6/64 (9.38%).
- Correct completions: 195/256 (76.17%).
- Format-valid: 253/256, so there were three parser/format failures. One completion was truncated. There were no technical failures.
- Generation took 308.11 seconds for 23,246 generated tokens (75.45 tokens/second). Peak CUDA memory was 3,291,640,832 allocated / 3,569,352,704 reserved bytes. The allocation was 332 seconds.

The later operational screen requires at least 8/64 mixed groups with no unresolved scoring or grouping bug, so 22/64 passes. Because this threshold was supplied after the outcome had been inspected, it is recorded as a later engineering decision rather than a prespecified statistical threshold. The earlier five-group all-correct smoke sample was not evidence that the task was unsuitable; the broader fixed sample showed substantial group-relative variation.

## Fixed 32-group GRPO live-update check

Because mixed rewards were observed, the separately pre-registered 32 TRAIN-only prompts ran to completion from the exact saved main SFT adapter. No prompt was selected or reordered using observed rewards.

- Reward groups: 19 mixed, 13 all-correct, 0 all-incorrect.
- The 19 mixed groups produced 19 nonzero-gradient updates; the 13 uniform groups produced 13 zero-gradient updates. Nonzero gradient L2 norms ranged from 0.2598 to 0.5937.
- Production masks covered 10,154 active completion tokens across 128 completions. All advantages were finite, and the DAPO normalizer equalled active response-token count in every group.
- The adapter digest changed after all 32 updates, while the frozen base probe remained identical. This verifies a real production LoRA update.
- Training took 174.22 seconds. Warm-up was 7.43 seconds and later updates averaged 5.30 seconds. Peak CUDA memory was 3,507,147,776 allocated / 3,900,702,720 reserved bytes. The allocation was 198 seconds.

This run checks implementation only. It has no post-GRPO held-out evaluation and must not be presented as evidence of improvement.

## GPU budget

Follow-up allocations were 1,959 seconds for the original endpoint, 572 for main SFT, 795 for the three intermediate SFT checkpoint evaluations, 848 for the main-SFT endpoint, 332 for the signal diagnostic, and 198 for the GRPO live check: 4,704 seconds total.

Including all Stage 1 allocations and failed attempts, cumulative usage is 6,659 one-GPU seconds, or 1.8497 GPU-hours. The four-hour ceiling is 14,400 seconds, leaving 7,741 seconds. No full continuation experiment was launched, and unrelated jobs were left untouched.

## Recommendation

The implementation and signal gates now pass, so the next separately approved experiment should be the already planned paired continuation from this exact main SFT adapter: 256 fixed GRPO prompt groups versus fixed-order continued SFT matched to the GRPO arm's measured allocated GPU-seconds, followed by the same 256-row endpoint for both checkpoints.

Do not tune or replace the main SFT branch after seeing this validation regression; preserving it keeps the comparison fixed. Interpret the later result as whether RL can recover or improve from this particular regressed SFT policy relative to equal-compute additional SFT—not as a general claim that SFT is harmful. The 32-update measurement projects the 256-update GRPO training section to roughly 23 minutes. The executable comparison retains a 120-minute static ceiling; it fits the current authorization by 541 seconds, so any failed allocation must stop the sequence rather than trigger an automatic retry. A second seed remains conditional on the first comparison being informative and requires separate authorization.
