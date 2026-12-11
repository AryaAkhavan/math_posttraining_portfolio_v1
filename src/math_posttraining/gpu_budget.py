"""Conservative Stage 1 GPU budget accounting."""

from __future__ import annotations

from datetime import datetime, timezone
import re
from typing import Any, Mapping


def validate_plan(gpu_budget: Mapping[str, Any]) -> None:
    planned = gpu_budget["planned"]
    planned_total = sum(int(minutes) for minutes in planned.values())
    if planned_total != gpu_budget["planned_total_gpu_minutes"]:
        raise ValueError("planned phase minutes do not add up to planned total")
    if planned_total > gpu_budget["limit_gpu_minutes"]:
        raise ValueError("planned Slurm time limits exceed the GPU budget")
    if not gpu_budget["one_gpu_only"]:
        raise ValueError("Stage 1 must be configured for one GPU only")


def gpu_count_from_alloc_tres(alloc_tres: str) -> int:
    """Extract allocated GPUs from Slurm's AllocTRES field."""

    generic = re.findall(r"(?:^|,)gres/gpu=(\d+)(?:,|$)", alloc_tres)
    if len(generic) == 1:
        return int(generic[0])
    typed = re.findall(r"(?:^|,)gres/gpu:[^=,]+=(\d+)(?:,|$)", alloc_tres)
    if len(typed) != 1:
        raise ValueError(f"cannot determine one GPU count from AllocTRES={alloc_tres!r}")
    return int(typed[0])


def build_record(
    *, phase: str, job_id: str, state: str, elapsed_seconds: int, alloc_tres: str
) -> dict[str, Any]:
    gpu_count = gpu_count_from_alloc_tres(alloc_tres)
    if gpu_count != 1:
        raise ValueError(f"Stage 1 job {job_id} allocated {gpu_count} GPUs")
    return {
        "phase": phase,
        "job_id": str(job_id),
        "state": state,
        "elapsed_seconds": int(elapsed_seconds),
        "gpu_count": gpu_count,
        "allocated_gpu_seconds": int(elapsed_seconds) * gpu_count,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def cumulative_gpu_seconds(records: list[Mapping[str, Any]]) -> int:
    return sum(int(record["allocated_gpu_seconds"]) for record in records)

