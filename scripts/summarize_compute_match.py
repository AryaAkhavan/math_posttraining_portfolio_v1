#!/usr/bin/env python3
"""Summarize measured GPU-time matching after both continuation jobs end."""

from __future__ import annotations

import argparse

from math_posttraining.io import read_json, write_json


def one_phase_record(ledger: dict, phase: str) -> dict:
    records = [record for record in ledger["records"] if record["phase"] == phase]
    if len(records) != 1:
        raise ValueError(f"expected one {phase} record, found {len(records)}")
    if records[0]["state"] != "COMPLETED":
        raise ValueError(f"{phase} did not complete successfully")
    return records[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/main_comparison.json")
    parser.add_argument("--ledger", default="artifacts/gpu_budget.json")
    parser.add_argument("--grpo-summary", default="checkpoints/main_grpo/summary.json")
    parser.add_argument(
        "--sft-summary", default="checkpoints/main_continued_sft/summary.json"
    )
    parser.add_argument("--output", default="results/main_compute_match.json")
    args = parser.parse_args()

    config = read_json(args.config)
    ledger = read_json(args.ledger)
    grpo_record = one_phase_record(ledger, "main_grpo")
    sft_record = one_phase_record(ledger, "main_continued_sft")
    grpo_seconds = int(grpo_record["allocated_gpu_seconds"])
    sft_seconds = int(sft_record["allocated_gpu_seconds"])
    difference = sft_seconds - grpo_seconds

    write_json(
        args.output,
        {
            "match_target": "main GRPO allocated GPU-seconds",
            "grpo_allocated_gpu_seconds": grpo_seconds,
            "continued_sft_allocated_gpu_seconds": sft_seconds,
            "continued_sft_minus_grpo_gpu_seconds": difference,
            "absolute_mismatch_gpu_seconds": abs(difference),
            "relative_mismatch": difference / grpo_seconds,
            "accounting": config["compute_accounting"],
            "grpo_training": read_json(args.grpo_summary),
            "continued_sft_training": read_json(args.sft_summary),
        },
    )


if __name__ == "__main__":
    main()
