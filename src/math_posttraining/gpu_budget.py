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
    comparison_limit = int(
        gpu_budget.get("comparison_limit_gpu_minutes", planned_total)
    )
    if comparison_limit > gpu_budget["limit_gpu_minutes"]:
        raise ValueError("comparison ceiling exceeds the cumulative GPU budget")
    comparison_phases = list(
        gpu_budget.get("comparison_phases", gpu_budget["planned"])
    )
    if not set(gpu_budget["planned"]).issubset(comparison_phases):
        raise ValueError("every planned phase must count toward the comparison cap")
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
    return {
        "phase": phase,
        "job_id": str(job_id),
        "state": state,
        "elapsed_seconds": int(elapsed_seconds),
        "gpu_count": gpu_count,
        "allocated_gpu_seconds": int(elapsed_seconds) * gpu_count,
        "alloc_tres": alloc_tres,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def cumulative_gpu_seconds(records: list[Mapping[str, Any]]) -> int:
    return sum(int(record["allocated_gpu_seconds"]) for record in records)


def persist_terminal_record(
    ledger: dict[str, Any], record: Mapping[str, Any]
) -> tuple[bool, list[str]]:
    """Append one terminal allocation and return policy violations.

    Mutation happens before violations are returned so callers can persist an
    overspend or wrong-GPU allocation before raising. Re-recording the same
    job is a no-op only when its immutable accounting fields agree.
    """

    existing = [
        item for item in ledger["records"] if item["job_id"] == record["job_id"]
    ]
    if len(existing) > 1:
        raise ValueError(f"ledger contains duplicate job ID {record['job_id']}")
    added = not existing
    if existing:
        fields = [
            "phase",
            "job_id",
            "state",
            "elapsed_seconds",
            "gpu_count",
            "allocated_gpu_seconds",
        ]
        mismatched = [
            field for field in fields if existing[0].get(field) != record.get(field)
        ]
        if mismatched:
            raise ValueError(
                f"recorded job {record['job_id']} disagrees on {mismatched}"
            )
    else:
        ledger["records"].append(dict(record))

    ledger.setdefault("reservations", [])
    ledger["reservations"] = [
        reservation
        for reservation in ledger["reservations"]
        if reservation["job_id"] != record["job_id"]
    ]
    used = cumulative_gpu_seconds(ledger["records"])
    violations = []
    if int(record["gpu_count"]) != 1:
        violations.append(
            f"job {record['job_id']} allocated {record['gpu_count']} GPUs"
        )
    if used > int(ledger["limit_gpu_seconds"]):
        violations.append(
            f"cumulative allocation {used} exceeds {ledger['limit_gpu_seconds']} seconds"
        )
    return added, violations


def admission_report(ledger: Mapping[str, Any], next_phase: str) -> dict[str, Any]:
    """Check sequential admission against project and comparison ceilings."""

    planned = ledger["planned_phase_minutes"]
    phase_order = list(planned)
    if next_phase not in planned:
        raise ValueError(f"unknown planned phase: {next_phase}")
    reservations = list(ledger.get("reservations", []))
    if reservations:
        raise ValueError("another comparison allocation is already reserved")

    planned_records = [
        record for record in ledger["records"] if record["phase"] in planned
    ]
    by_phase: dict[str, list[Mapping[str, Any]]] = {
        phase: [record for record in planned_records if record["phase"] == phase]
        for phase in phase_order
    }
    if any(len(records) > 1 for records in by_phase.values()):
        raise ValueError("a comparison phase has multiple recorded allocations")
    for phase, records in by_phase.items():
        if records and records[0]["state"] != "COMPLETED":
            raise ValueError(f"comparison phase {phase} ended {records[0]['state']}")

    next_index = phase_order.index(next_phase)
    for phase in phase_order[:next_index]:
        if not by_phase[phase]:
            raise ValueError(f"earlier comparison phase {phase} is not recorded")
    if by_phase[next_phase]:
        raise ValueError(f"comparison phase {next_phase} is already recorded")
    for phase in phase_order[next_index + 1 :]:
        if by_phase[phase]:
            raise ValueError(f"later comparison phase {phase} is already recorded")

    remaining_phases = phase_order[next_index:]
    remaining_max_seconds = sum(int(planned[phase]) * 60 for phase in remaining_phases)
    project_used_seconds = cumulative_gpu_seconds(list(ledger["records"]))
    comparison_phases = set(ledger.get("comparison_phases", planned))
    comparison_records = [
        record
        for record in ledger["records"]
        if record["phase"] in comparison_phases
    ]
    comparison_used_seconds = cumulative_gpu_seconds(comparison_records)
    project_worst_case_seconds = project_used_seconds + remaining_max_seconds
    comparison_worst_case_seconds = comparison_used_seconds + remaining_max_seconds
    project_limit_seconds = int(ledger["limit_gpu_seconds"])
    comparison_limit_seconds = int(ledger["planned_max_gpu_seconds"])
    if project_worst_case_seconds > project_limit_seconds:
        raise ValueError("remaining phases do not fit the cumulative project cap")
    if comparison_worst_case_seconds > comparison_limit_seconds:
        raise ValueError("remaining phases do not fit the comparison cap")
    return {
        "next_phase": next_phase,
        "remaining_phases": remaining_phases,
        "remaining_max_gpu_seconds": remaining_max_seconds,
        "project_used_gpu_seconds": project_used_seconds,
        "comparison_used_gpu_seconds": comparison_used_seconds,
        "project_worst_case_gpu_seconds": project_worst_case_seconds,
        "comparison_worst_case_gpu_seconds": comparison_worst_case_seconds,
        "project_margin_gpu_seconds": project_limit_seconds
        - project_worst_case_seconds,
        "comparison_margin_gpu_seconds": comparison_limit_seconds
        - comparison_worst_case_seconds,
    }


def reserve_job(
    ledger: dict[str, Any], *, phase: str, job_id: str
) -> dict[str, Any]:
    """Reserve a submitted phase's full ceiling until terminal accounting."""

    admission_report(ledger, phase)
    if any(record["job_id"] == str(job_id) for record in ledger["records"]):
        raise ValueError(f"job is already terminally recorded: {job_id}")
    reservation = {
        "phase": phase,
        "job_id": str(job_id),
        "maximum_gpu_seconds": int(ledger["planned_phase_minutes"][phase]) * 60,
        "reserved_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    ledger.setdefault("reservations", []).append(reservation)
    return reservation

