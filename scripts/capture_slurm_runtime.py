#!/usr/bin/env python3
"""Capture the scheduler's allocation boundary for an active job."""

from __future__ import annotations

import argparse
import subprocess

from math_posttraining.io import write_json
from math_posttraining.runtime import parse_slurm_timestamp


def query_active_job(job_id: str) -> dict[str, object]:
    output = subprocess.check_output(
        ["squeue", "-h", "-j", job_id, "-o", "%i|%S|%e|%l|%T"],
        text=True,
    ).strip()
    rows = [line.split("|") for line in output.splitlines() if line.strip()]
    exact = [row for row in rows if row[0] == str(job_id)]
    if len(exact) != 1:
        raise ValueError(f"expected one active Slurm row for {job_id}, got {len(exact)}")
    _, start, end, time_limit, state = exact[0]
    start_epoch = parse_slurm_timestamp(start)
    end_epoch = parse_slurm_timestamp(end)
    if end_epoch <= start_epoch:
        raise ValueError("Slurm allocation end is not after its start")
    return {
        "job_id": str(job_id),
        "state": state,
        "start": start,
        "end": end,
        "time_limit": time_limit,
        "start_epoch": start_epoch,
        "end_epoch": end_epoch,
        "allocation_limit_seconds": end_epoch - start_epoch,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    context = query_active_job(args.job_id)
    write_json(args.output, context)
    print(f"{context['start_epoch']:.0f} {context['end_epoch']:.0f}")


if __name__ == "__main__":
    main()
