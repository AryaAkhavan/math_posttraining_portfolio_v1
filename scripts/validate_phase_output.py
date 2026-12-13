#!/usr/bin/env python3
"""Validate that one comparison phase produced its required complete outputs."""

from __future__ import annotations

import argparse
from pathlib import Path

from math_posttraining.io import read_json, read_jsonl
from math_posttraining.reporting import endpoint_summary


def validate_training(summary_path: Path, adapter_path: Path, expected_updates: int | None) -> None:
    summary = read_json(summary_path)
    if summary.get("status") != "COMPLETE":
        raise ValueError(f"training artifact is not complete: {summary.get('status')}")
    if expected_updates is not None and summary.get("global_step") != expected_updates:
        raise ValueError(
            f"training stopped at {summary.get('global_step')}, expected {expected_updates}"
        )
    if not (adapter_path / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(f"final adapter is missing from {adapter_path}")
    if summary_path.with_name("INCOMPLETE.json").exists():
        raise ValueError(f"incomplete marker exists beside {summary_path}")


def validate_evaluation(
    summary_path: Path, predictions_path: Path, validation_ids_path: Path
) -> None:
    summary = read_json(summary_path)
    if summary.get("status") != "COMPLETE":
        raise ValueError(f"evaluation is not complete: {summary.get('status')}")
    expected_ids = read_json(validation_ids_path)
    endpoint_summary(read_jsonl(predictions_path), expected_ids)
    if summary.get("example_count") != len(expected_ids):
        raise ValueError("evaluation summary count does not match frozen IDs")
    if summary_path.with_name("INCOMPLETE.json").exists():
        raise ValueError(f"incomplete marker exists beside {summary_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase",
        required=True,
        choices=[
            "main_grpo",
            "main_grpo_resume",
            "main_grpo_resume_246",
            "main_continued_sft",
            "main_continued_sft_retry",
            "main_grpo_eval",
            "main_continued_sft_eval",
        ],
    )
    args = parser.parse_args()

    if args.phase in {"main_grpo", "main_grpo_resume", "main_grpo_resume_246"}:
        output_name = {
            "main_grpo": "main_grpo",
            "main_grpo_resume": "main_grpo_resume",
            "main_grpo_resume_246": "main_grpo_resume_246",
        }[args.phase]
        validate_training(
            Path(f"checkpoints/{output_name}/summary.json"),
            Path(f"checkpoints/{output_name}/final_adapter"),
            expected_updates=256,
        )
    elif args.phase in {"main_continued_sft", "main_continued_sft_retry"}:
        output_name = (
            "main_continued_sft_retry"
            if args.phase == "main_continued_sft_retry"
            else "main_continued_sft"
        )
        validate_training(
            Path(f"checkpoints/{output_name}/summary.json"),
            Path(f"checkpoints/{output_name}/final_adapter"),
            expected_updates=None,
        )
    else:
        name = "main_grpo" if args.phase == "main_grpo_eval" else "main_continued_sft"
        validate_evaluation(
            Path(f"results/{name}/summary.json"),
            Path(f"results/{name}/predictions.jsonl"),
            Path("data/main_validation_ids.json"),
        )
    print(f"{args.phase}=COMPLETE")


if __name__ == "__main__":
    main()
