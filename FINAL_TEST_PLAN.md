# One-time final-test plan

Status: sealed and unexecuted. Development uses only the frozen TRAIN-derived validation reserve. No official GSM8K test example has been loaded or inspected.

After the one-seed development comparison is complete and the report interpretation is frozen:

1. Freeze the four checkpoint paths and adapter digests: original, main SFT, main SFT→GRPO, and main SFT→continued SFT.
2. Freeze the current question-only prompt, strict single-marker parser (preferred numeric box plus the supported legacy `Final answer:` line), deterministic decoding, 1,024-token cap, exact-answer metric, software lockfile, and immutable dataset revision.
3. Download the immutable official `main` test parquet once and evaluate all four checkpoints on all 1,319 documented examples. Preserve every completion and publish paired correctness flags.
4. Report exact-answer accuracy, format validity, truncation, response length, paired differences, and fixed-question bootstrap intervals. Do not tune, rerun a favorable seed, or change parsing after seeing test outcomes.

The public GSM8K dataset card documents 1,319 test examples. Scaling the measured development endpoints gives a point estimate of roughly 6.4 one-GPU hours if the three adapter checkpoints remain SFT-like in response length; a conservative ceiling is 12 one-GPU hours because continuation response lengths are unknown. This cost is separate from the prepared development comparison and requires new authorization.
