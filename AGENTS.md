# Project instructions

This repository is an educational mathematical-reasoning post-training project. Its owner intends to understand, modify, and explain every important operation during RL post-training interviews.

## Implementation style

- Follow the clarity conventions of Stanford CS336: small, clearly named functions; explicit inputs and outputs; direct control flow; and focused correctness tests.
- State important tensor shapes, mask semantics, reductions, and gradient paths next to the relevant operation. Explain non-obvious ordering, detaching, and normalization choices.
- Keep configuration values explicit and make the path from `configs/stage1.json`, `configs/followup.json`, or `configs/main_comparison.json` to each training entry point easy to trace.
- Keep data preparation, reward/evaluation, and training code in a small number of logically organized modules. Avoid generic internal frameworks, unnecessary inheritance, and excessive tiny files.
- Use TRL and PEFT for production SFT and GRPO. Educational PyTorch reference functions must match the objective configured for the production trainer and must fail clearly if that configuration changes.
- Prefer focused tests for token alignment, prompt/completion and padding masks, reward grouping, zero-variance groups, loss normalization, padding invariance, and gradient flow.
- Keep `WALKTHROUGH.md` tied to actual code. Distinguish operations implemented here from operations delegated to TRL/PEFT.

## Experiment safety

- Use Slurm for every GPU operation. Never train or generate on a login node.
- Use one GPU at a time for this project. Cumulative development allocation,
  including failed jobs, must remain at or below six GPU-hours. The controlled
  comparison has its own four-GPU-hour ceiling, also including failed attempts.
- Preserve unrelated research data, environments, caches, checkpoints, and jobs. Do not modify code used by an active job or restart work merely for style changes.
- Never load or inspect the official GSM8K test split during development.
- Do not present smoke tests as evidence of model improvement.

## CS336 source and licensing boundary

The official `stanford-cs336/assignment5-alignment` and `stanford-cs336/assignment1-basics` repositories were inspected for organizational and testing style. No course implementation code is copied into this repository, and no assignment TODOs are completed here. The educational GRPO functions are independently written for this project's configured TRL objective. Because no course code is reused, no course-code licence text is incorporated. If this changes, add an explicit provenance note and preserve the source's applicable licence before committing the reuse.

