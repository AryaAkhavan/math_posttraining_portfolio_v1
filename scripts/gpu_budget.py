#!/usr/bin/env python3
"""Initialize, reconcile, and display the Stage 1 Slurm budget ledger."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess

from math_posttraining.gpu_budget import (
    admission_report,
    build_record,
    cumulative_gpu_seconds,
    persist_terminal_record,
    reserve_job,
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
        ledger["limit_gpu_seconds"] = budget["limit_gpu_minutes"] * 60
        ledger["planned_max_gpu_seconds"] = (
            budget.get(
                "comparison_limit_gpu_minutes",
                budget["planned_total_gpu_minutes"],
            )
            * 60
        )
        ledger["planned_phase_minutes"] = budget["planned"]
        ledger["comparison_phases"] = budget.get(
            "comparison_phases", list(budget["planned"])
        )
        ledger.setdefault("reservations", [])
        write_json(ledger_path, ledger)
        return ledger
    ledger = {
        "limit_gpu_seconds": budget["limit_gpu_minutes"] * 60,
        "planned_max_gpu_seconds": budget.get(
            "comparison_limit_gpu_minutes", budget["planned_total_gpu_minutes"]
        )
        * 60,
        "planned_phase_minutes": budget["planned"],
        "comparison_phases": budget.get(
            "comparison_phases", list(budget["planned"])
        ),
        "records": [],
        "reservations": [],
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
    parser.add_argument(
        "command", choices=["initialize", "admit", "reserve", "record", "status"]
    )
    parser.add_argument("--config", default="configs/stage1.json")
    parser.add_argument("--ledger", default="artifacts/gpu_budget.json")
    parser.add_argument("--phase")
    parser.add_argument("--job-id")
    args = parser.parse_args()

    ledger_path = Path(args.ledger)
    ledger = initialize(args.config, ledger_path)
    if args.command == "admit":
        if not args.phase:
            parser.error("admit requires --phase")
        report = admission_report(ledger, args.phase)
        for key, value in report.items():
            print(f"{key}={value}")
        return
    if args.command == "reserve":
        if not args.phase or not args.job_id:
            parser.error("reserve requires --phase and --job-id")
        reservation = reserve_job(ledger, phase=args.phase, job_id=args.job_id)
        write_json(ledger_path, ledger)
        print(f"reserved_job_id={reservation['job_id']}")
        print(f"reserved_gpu_seconds={reservation['maximum_gpu_seconds']}")
        return
    if args.command == "record":
        if not args.phase or not args.job_id:
            parser.error("record requires --phase and --job-id")
        existing = [
            record for record in ledger["records"] if record["job_id"] == str(args.job_id)
        ]
        if not existing and args.phase not in ledger["planned_phase_minutes"]:
            raise ValueError(f"unknown planned phase: {args.phase}")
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
        _, violations = persist_terminal_record(ledger, record)
        write_json(ledger_path, ledger)
        if violations:
            raise RuntimeError("; ".join(violations))

    used = cumulative_gpu_seconds(ledger["records"])
    print(f"used_gpu_seconds={used}")
    print(f"used_gpu_hours={used / 3600:.6f}")
    print(f"remaining_gpu_seconds={ledger['limit_gpu_seconds'] - used}")
    print(f"planned_max_gpu_seconds={ledger['planned_max_gpu_seconds']}")
    print(f"outstanding_reservations={len(ledger.get('reservations', []))}")


if __name__ == "__main__":
    main()

