#!/usr/bin/env python3
"""Initialize, reconcile, and display the Stage 1 Slurm budget ledger."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess

from math_posttraining.gpu_budget import (
    build_record,
    cumulative_gpu_seconds,
    validate_plan,
)
from math_posttraining.io import read_json, write_json


def initialize(config_path: str, ledger_path: Path) -> dict:
    config = read_json(config_path)
    budget = config["gpu_budget"]
    validate_plan(budget)
    if ledger_path.exists():
        ledger = read_json(ledger_path)
        # Replanning is allowed after a completed phase reveals its actual
        # allocation, but records are never discarded or rewritten.
        ledger["planned_max_gpu_seconds"] = budget["planned_total_gpu_minutes"] * 60
        ledger["planned_phase_minutes"] = budget["planned"]
        write_json(ledger_path, ledger)
        return ledger
    ledger = {
        "limit_gpu_seconds": budget["limit_gpu_minutes"] * 60,
        "planned_max_gpu_seconds": budget["planned_total_gpu_minutes"] * 60,
        "planned_phase_minutes": budget["planned"],
        "records": [],
    }
    write_json(ledger_path, ledger)
    return ledger


def query_sacct(job_id: str) -> dict[str, str]:
    command = [
        "sacct",
        "-X",
        "-n",
        "-P",
        "-j",
        job_id,
        "-o",
        "JobIDRaw,State,ElapsedRaw,AllocTRES",
    ]
    output = subprocess.check_output(command, text=True)
    rows = [line.split("|") for line in output.splitlines() if line.strip()]
    exact = [row for row in rows if row[0] == str(job_id)]
    if len(exact) != 1:
        raise ValueError(f"expected one sacct row for job {job_id}, got {len(exact)}")
    job, state, elapsed, alloc_tres = exact[0][:4]
    return {
        "job_id": job,
        "state": state.split()[0],
        "elapsed_seconds": elapsed,
        "alloc_tres": alloc_tres,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["initialize", "record", "status"])
    parser.add_argument("--config", default="configs/stage1.json")
    parser.add_argument("--ledger", default="artifacts/gpu_budget.json")
    parser.add_argument("--phase")
    parser.add_argument("--job-id")
    args = parser.parse_args()

    ledger_path = Path(args.ledger)
    ledger = initialize(args.config, ledger_path)
    if args.command == "record":
        if not args.phase or not args.job_id:
            parser.error("record requires --phase and --job-id")
        if args.phase not in ledger["planned_phase_minutes"]:
            raise ValueError(f"unknown planned phase: {args.phase}")
        if any(record["job_id"] == str(args.job_id) for record in ledger["records"]):
            raise ValueError(f"job already recorded: {args.job_id}")
        sacct = query_sacct(args.job_id)
        if sacct["state"] in {"PENDING", "RUNNING"}:
            raise ValueError("record a job only after its allocation ends")
        record = build_record(
            phase=args.phase,
            job_id=sacct["job_id"],
            state=sacct["state"],
            elapsed_seconds=int(sacct["elapsed_seconds"]),
            alloc_tres=sacct["alloc_tres"],
        )
        ledger["records"].append(record)
        used = cumulative_gpu_seconds(ledger["records"])
        if used > ledger["limit_gpu_seconds"]:
            raise RuntimeError("recorded GPU allocation exceeds Stage 1 limit")
        write_json(ledger_path, ledger)

    used = cumulative_gpu_seconds(ledger["records"])
    print(f"used_gpu_seconds={used}")
    print(f"used_gpu_hours={used / 3600:.6f}")
    print(f"remaining_gpu_seconds={ledger['limit_gpu_seconds'] - used}")
    print(f"planned_max_gpu_seconds={ledger['planned_max_gpu_seconds']}")


if __name__ == "__main__":
    main()

