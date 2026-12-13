#!/usr/bin/env python3
"""CPU-only preflight for the authorized GRPO checkpoint resume."""

from __future__ import annotations

import argparse
from pathlib import Path

from math_posttraining.io import read_json, read_jsonl, write_json
from train_grpo import validate_grpo_resume_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/main_comparison.json")
    parser.add_argument("--data", default="data/main_grpo_train.jsonl")
    parser.add_argument(
        "--checkpoint", default="checkpoints/main_grpo_resume/checkpoint-246"
    )
    parser.add_argument(
        "--prior-summary", default="checkpoints/main_grpo_resume/summary.json"
    )
    parser.add_argument(
        "--output", default="artifacts/main_grpo_resume_preflight.json"
    )
    args = parser.parse_args()

    config = read_json(args.config)
    grpo = config["grpo"]
    rows = read_jsonl(args.data)[: grpo["train_examples"]]
    audit, prior_records = validate_grpo_resume_checkpoint(
        checkpoint=Path(args.checkpoint),
        prior_summary_path=Path(args.prior_summary),
        expected_source_digest=config["shared_sft_adapter"]["expected_digest"],
        configured_updates=grpo["max_steps"],
        group_size=grpo["num_generations"],
        rows=rows,
    )
    audit.update(
        {
            "status": "VERIFIED",
            "prior_reward_records": len(prior_records),
            "remaining_updates": grpo["max_steps"]
            - audit["checkpoint_global_step"],
            "objective": {
                "loss_type": grpo["loss_type"],
                "scale_rewards": grpo["scale_rewards"],
                "importance_sampling_level": grpo[
                    "importance_sampling_level"
                ],
                "num_iterations": grpo["num_iterations"],
                "epsilon": grpo["epsilon"],
                "beta": grpo["beta"],
            },
        }
    )
    write_json(args.output, audit)
    print(f"resume_checkpoint_step={audit['checkpoint_global_step']}")
    print(f"remaining_updates={audit['remaining_updates']}")
    print("resume_preflight=VERIFIED")


if __name__ == "__main__":
    main()
