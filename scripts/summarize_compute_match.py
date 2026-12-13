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


def grpo_allocation_records(ledger: dict, phases: list[str]) -> list[dict]:
    """Return every allocation used to produce the completed GRPO endpoint."""

    if not phases:
        raise ValueError("GRPO allocation phase list is empty")
    records = [one_phase_record_allowing_failure(ledger, phase) for phase in phases]
    if records[-1]["state"] != "COMPLETED":
        raise ValueError("the final GRPO recovery allocation did not complete")
    return records


def one_phase_record_allowing_failure(ledger: dict, phase: str) -> dict:
    records = [record for record in ledger["records"] if record["phase"] == phase]
    if len(records) != 1:
        raise ValueError(f"expected one {phase} record, found {len(records)}")
    return records[0]


def build_compute_match_summary(
    *, config: dict, ledger: dict, grpo_training: dict, sft_training: dict
) -> dict:
    """Compare GRPO cost with both successful-only and total SFT cost."""

    grpo_records = grpo_allocation_records(
        ledger, list(config["compute_accounting"]["grpo_allocation_phases"])
    )
    successful_sft_phase = str(config["compute_accounting"]["successful_sft_phase"])
    sft_record = one_phase_record(ledger, successful_sft_phase)
    sft_allocation_records = [
        one_phase_record_allowing_failure(ledger, phase)
        for phase in config["compute_accounting"]["sft_allocation_phases"]
    ]
    grpo_seconds = sum(int(record["allocated_gpu_seconds"]) for record in grpo_records)
    sft_seconds = int(sft_record["allocated_gpu_seconds"])
    total_sft_seconds = sum(
        int(record["allocated_gpu_seconds"]) for record in sft_allocation_records
    )
    successful_difference = sft_seconds - grpo_seconds
    total_difference = total_sft_seconds - grpo_seconds
    return {
        "match_target": "main GRPO allocated GPU-seconds",
        "grpo_allocated_gpu_seconds": grpo_seconds,
        "grpo_allocation_segments": grpo_records,
        "successful_sft_phase": successful_sft_phase,
        "successful_sft_allocated_gpu_seconds": sft_seconds,
        "successful_sft_minus_grpo_gpu_seconds": successful_difference,
        "successful_sft_absolute_mismatch_gpu_seconds": abs(successful_difference),
        "successful_sft_relative_mismatch": successful_difference / grpo_seconds,
        "sft_allocation_segments": sft_allocation_records,
        "total_sft_allocated_gpu_seconds_including_failures": total_sft_seconds,
        "total_sft_minus_grpo_gpu_seconds": total_difference,
        "total_sft_absolute_mismatch_gpu_seconds": abs(total_difference),
        "total_sft_relative_mismatch": total_difference / grpo_seconds,
        "accounting": config["compute_accounting"],
        "grpo_training": grpo_training,
        "continued_sft_training": sft_training,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/main_comparison.json")
    parser.add_argument("--ledger", default="artifacts/gpu_budget.json")
    parser.add_argument(
        "--grpo-summary", default="checkpoints/main_grpo_resume_246/summary.json"
    )
    parser.add_argument(
        "--sft-summary", default="checkpoints/main_continued_sft_retry/summary.json"
    )
    parser.add_argument("--output", default="results/main_compute_match.json")
    args = parser.parse_args()

    config = read_json(args.config)
    ledger = read_json(args.ledger)
    write_json(
        args.output,
        build_compute_match_summary(
            config=config,
            ledger=ledger,
            grpo_training=read_json(args.grpo_summary),
            sft_training=read_json(args.sft_summary),
        ),
    )


if __name__ == "__main__":
    main()
