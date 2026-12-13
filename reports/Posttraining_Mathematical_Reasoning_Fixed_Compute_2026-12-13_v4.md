# Post-training Mathematical Reasoning Under a Fixed Compute Budget

Technical report v4 — 13 December 2026

**Status.** The 256-update GRPO training arm is complete, but the controlled comparison is not. Continued SFT failed during configuration before trainer construction or any optimizer update. The stopping rule was applied: the failed allocation was counted, no retry was submitted, and neither new endpoint evaluation ran.

## 1. Question and evidence boundary

The question is: *after a shared supervised fine-tuning stage, what does GRPO add relative to spending comparable GPU time on continued SFT?* Both continuations were designed to start from the same `main_sft` LoRA adapter, use one NVIDIA L40S, and be evaluated on the same 256 fixed TRAIN-derived validation questions with deterministic decoding. The official GSM8K test split remains unopened.

Only two endpoints therefore remain available:

| Model | Status | Correct | Format-valid | Evaluation allocation |
|---|---|---:|---:|---:|
| Original | complete | 242/256 (94.53%) | 254/256 | 1,959 s |
| Shared main SFT | complete | 204/256 (79.69%) | 256/256 | 848 s |
| Main SFT → GRPO | training complete; not evaluated | — | — | — |
| Main SFT → continued SFT | no trained artifact | — | — | — |

The direct paired GRPO-minus-continued-SFT contrast is unavailable. The complete GRPO training audit is not a held-out performance result.

## 2. Faithful multi-resume GRPO completion

The recovery implementation was frozen at commit `c21d30e17f5fb2a0ce55afe6119fd3504d4c2d7f`. Before the final submission, 66 pinned tests passed and the real CPU preflight recursively validated both preserved segments:

- reward groups and production tensor audits 0–210 from the first allocation;
- groups and audits 211–245 from the first resume;
- exact equality of the stored 246-group concatenation with those two segments;
- adapter-digest continuity at steps 211 and 246; and
- adapter, optimizer, scheduler, Trainer, RNG, and training-argument state at checkpoint 246.

Job `8752209` restored global step 246 and completed the ten remaining fixed groups in 131 allocated GPU-seconds. Its live `on_train_begin` assertion observed the expected step and adapter digest. The final segment took 68.33 training seconds, used at most 3.57 GB allocated and 4.01 GB reserved GPU memory, changed the LoRA adapter, and left the frozen base probe unchanged.

| Final-segment diagnostic | Measurement |
|---|---:|
| Mixed / all-correct / all-incorrect groups | 5 / 5 / 0 |
| Nonzero / zero-gradient updates | 5 / 5 |
| Nonzero gradient L2 range | 0.2228–0.4997 |
| Steady update mean / maximum | 6.51 s / 11.87 s |

Across all three allocations, the completed arm has 256 groups and 1,024 completions: 125 groups were mixed, 114 all-correct, and 17 all-incorrect; 752 completions received reward one. The 125 mixed groups correspond exactly to 125 nonzero-gradient updates, while 131 uniform groups correspond to zero-gradient updates. The complete final adapter hash is `1bc0d8d75a2c6b21e2fbb8fbd01ed3805ef7b7c033dd7ac266032d9c3681c17c`.

## 3. Continued-SFT compute amendment

All GRPO allocations count toward the cost of producing that arm:

| Allocation | State | GPU-seconds |
|---|---|---:|
| Initial GRPO, job `8728865` | failed incomplete at 211 | 1,400 |
| Resume, job `8751349` | failed incomplete at 246 | 813 |
| Final resume, job `8752209` | completed at 256 | 131 |
| **Compute target** |  | **2,344** |

The original continued-SFT safety ceiling of 450 updates was tied to a 1,500-second GRPO plan and could have stopped before the actual 2,344-second target. Before SFT submission, the ceiling and learning-rate horizon were explicitly amended using the predeclared rule

\[
N_{\mathrm{SFT}}=\left\lceil 450\times\frac{2344}{1500}\right\rceil=704.
\]

The frozen schedule was linear at learning rate `1e-4`, with zero warmup and a 704-step horizon. The wall-clock target remained 2,344 seconds; reaching 704 first would be marked incomplete. At the ceiling, 11,264 examples or 1.561 passes through the 7,217-row fixed order were possible. This amendment is disclosed because changing the schedule horizon is a scientific setting change.

## 4. Genuine SFT execution failure

Continued-SFT job `8752246` passed the source manifest, fixed-data hashes, one-L40S check, budget admission, and original shared-adapter lineage. It then failed after model and adapter loading, while constructing `SFTConfig`:

```text
TypeError: SFTConfig.__init__() got an unexpected keyword argument 'warmup_ratio'
```

The allocation lasted 25 seconds. No `SFTTrainer`, optimizer step, checkpoint, or adapter artifact was produced. The cause was an API mismatch: pinned Transformers 5.27 / TRL 1.20 exposes `warmup_steps`, not `warmup_ratio`. The repository now uses the equivalent explicit `warmup_steps=0` field. All 67 pinned CPU tests pass, including construction of the exact corrected `SFTConfig(max_steps=704, lr_scheduler_type="linear", warmup_steps=0)`.

That correction has not been retried on GPU. The failure is therefore not converted into a successful result, and the GRPO endpoint was not evaluated in isolation after its paired SFT arm failed.

## 5. Accounting and next decision

The append-only ledger now contains 19 allocations.

| Boundary | Used | Authorized | Remaining |
|---|---:|---:|---:|
| Cumulative development | 9,028 s (2.5078 h) | 21,600 s | 12,572 s |
| Controlled comparison | 2,369 s | 14,400 s | 12,031 s |

Every failed allocation is included and no reservation remains. The two unrelated queued jobs were untouched.

The next decision is whether to authorize one corrected continued-SFT attempt from the original shared main-SFT adapter. It must use a new ledger phase and output directory so job `8752246` and its failure record remain immutable. If that arm completes and validates, the two unchanged endpoint evaluations can run sequentially and produce the primary paired contrast. No such retry is currently authorized or queued.

This remains a one-seed development comparison on a TRAIN-derived reserve, not a final benchmark or a general SFT-versus-GRPO conclusion.

## References

1. Shao et al. (2024), [*DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*](https://arxiv.org/abs/2402.03300).
2. Yu et al. (2025), [*DAPO: An Open-Source LLM Reinforcement Learning System at Scale*](https://arxiv.org/abs/2503.14476).
3. OpenAI, [GSM8K dataset card](https://huggingface.co/datasets/openai/gsm8k).
