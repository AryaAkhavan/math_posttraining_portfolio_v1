# Main comparison plan

This is a measured, conditional development plan—not authorization to launch the full experiment and not a claim that the Stage 1 adapters improve reasoning. Decisions use the frozen 256-row validation reserve. The official GSM8K test split remains sealed for a later one-time final comparison.

## Authorized bounded follow-up

Before the full comparison, run only the original 256-row endpoint, the 2,048-example main SFT branch, its matching 256-row endpoint, and the fixed 64-prompt post-SFT signal diagnostic. If that diagnostic contains any mixed reward group, complete the separately fixed 32-prompt GRPO live-update check from the main SFT adapter. This diagnostic verifies whether production nonzero gradients change adapter parameters; it does not authorize either 256-update continuation arm below. The fixed selection seeds, hashes, and 180-minute maximum are recorded in `configs/followup.json` and `reports/followup_plan.json`.

## Fixed comparison

1. Evaluate the immutable original checkpoint deterministically on all 256 validation IDs.
2. Train one main LoRA SFT adapter from the original checkpoint on 2,048 fixed training IDs for one epoch:
   - completion-only loss, maximum length 1,536;
   - rank 16, alpha 32, q/k/v/o projection targets;
   - learning rate 2e-4, per-device batch 1, accumulation 16, effective batch 16;
   - 128 optimizer updates;
   - intermediate deterministic evaluation on 64 fixed validation IDs every 32 updates, then all 256 at the endpoint.
3. Before GRPO, run a pre-registered signal gate on 64 uniformly seed-selected TRAIN-only prompts from the post-SFT policy: four completions, temperature 0.8, top-p 0.95, 1,024-token cap, and the same exact reward. Do not reorder or choose these gate IDs by outcome.
4. Only if the gate shows useful mixed-group frequency with no parser/truncation fault, branch both continuations from the exact same main SFT adapter:
   - SFT-to-GRPO: 256 uniformly seed-selected training prompts, four completions each, one update per prompt group, DAPO loss, group reward scaling, token importance ratios, epsilon 0.2, beta 0, and one policy iteration.
   - Continued SFT: fixed seeded training order, completion-only loss, learning rate 1e-4, stopped when its measured allocated GPU-seconds equal the GRPO continuation.
5. Evaluate original, main SFT, SFT-to-GRPO, and continued-SFT on the same 256 validation IDs with the same prompt, parser, 1,024-token cap, and generation implementation.

Equal optimizer-step counts are not equal compute. Each arm records GPU-seconds, examples, prompt/completion tokens, updates, peak memory, and throughput. The continuation comparison is GPU-time matched; actual updates/examples/tokens remain reported outcomes.

## Stage 1 measurements

- Original evaluation: 64 completions took 450.53 generation seconds for 19,394 tokens (43.05 tokens/second), with mean response length 303.0 and no truncation. Linear scaling gives 30.0 generation minutes for 256 examples before allowing for full-set length variation.
- Four-sample signal generation: 32 prompt groups took 970.90 seconds, or 30.34 seconds/group.
- SFT: the first compiled update took 7.96 seconds; later effective-batch-4 updates averaged 1.12 seconds. After reload/resume, the first update took 3.22 seconds and later updates were 0.98–1.15 seconds. Peak memory was 3.29 GB allocated / 3.48 GB reserved.
- GRPO: model+adapter load took 2.02 seconds. Five updates took 97.82 seconds; warm update 26.69 seconds, later mean 17.44 seconds (10.64–21.08 range). The run processed 6,221 active completion tokens and peaked at 3.69 GB allocated / 4.18 GB reserved.
- Stage 1 allocation, including failures, was 1,955 seconds (0.543 GPU-hours). Queue time is excluded from every runtime estimate.

## Estimated one-seed runtime

- Four 256-example endpoint evaluations: point estimate 120 generation minutes; planning range 100–160 minutes because the other checkpoints' response distributions are unknown.
- Three intermediate 64-example SFT evaluations: about 22.5 minutes; plan 18–30 minutes.
- Main SFT training: scaling the measured four-example updates to 16 examples gives roughly 8–11 minutes of steady work; plan 10–16 minutes including compilation and checkpoints. Measure the first five main updates before accepting this estimate.
- Post-SFT 64-prompt reward gate: point estimate 32.4 minutes; plan 30–45 minutes.
- Main GRPO continuation: applying the measured steady-update range to 256 updates gives 46–90 minutes; use a 75-minute point estimate and a 50–95 minute planning range.
- Continued SFT: allocate exactly the GRPO arm's measured 50–95 minutes, then report how many fixed-order updates/examples/tokens fit.

Total point estimate is about 5.6 one-GPU hours. The planning range is 4.3–7.4 GPU-hours, plus unknown queue time. This estimate is for a later approved run and is not part of the completed four-GPU-hour Stage 1 budget.

If the central comparison is informative and another roughly 3–5 GPU-hours is affordable, repeat only the GRPO-versus-continued-SFT continuations with a second seed from the same frozen main SFT branch. Do not add a sweep, second model, task, or algorithm.

## Metrics and artifacts

- Primary development metric: exact final-answer correctness.
- Separately report format validity, truncation, technical failures, response lengths, and inference throughput.
- Preserve each ID, text, parsed/reference answer, score, token counts, settings, and timing.
- For GRPO retain reward groups, active completion masks, advantages, normalization, finite gradients, adapter digests, and all-correct/all-incorrect/mixed counts.
- A correct final answer does not certify every reasoning step; the gold number appearing in explanation text is never sufficient for reward.

## Promotion decision

The main GRPO arm is currently blocked. Stage 1 found 4/32 mixed groups before SFT but 0/5 in the production run after SFT, yielding zero advantages and no update. Run the fixed 64-prompt post-SFT gate above before allocating the continuation arms. If it is again nearly uniform, stop and report that the model/task/reward combination lacks useful group-relative signal. Reassessing task difficulty would require a separately approved scope; it must not be disguised as a parser tweak or extra seed search.
