"""Pure deadline arithmetic for bounded Slurm jobs."""

from __future__ import annotations

from datetime import datetime


def parse_slurm_timestamp(value: str) -> float:
    """Convert Slurm's local ISO timestamp to Unix seconds."""

    if value in {"", "N/A", "Unknown"}:
        raise ValueError(f"Slurm did not provide a usable timestamp: {value!r}")
    return datetime.fromisoformat(value).timestamp()


def effective_deadline_epoch(
    *,
    allocation_start_epoch: float,
    allocation_end_epoch: float,
    target_allocation_seconds: float | None = None,
) -> float:
    """Return the earlier of the Slurm end and a compute-match target.

    The target is measured from the scheduler's allocation start, not Python
    process startup, so module setup, loading, training, saving, and cleanup
    all consume the same measured budget.
    """

    if allocation_end_epoch <= allocation_start_epoch:
        raise ValueError("allocation end must be after allocation start")
    if target_allocation_seconds is None:
        return allocation_end_epoch
    if target_allocation_seconds <= 0:
        raise ValueError("target allocation seconds must be positive")
    return min(
        allocation_end_epoch,
        allocation_start_epoch + target_allocation_seconds,
    )


def should_stop_before_next_unit(
    *,
    now_epoch: float,
    deadline_epoch: float,
    save_reserve_seconds: float,
    fallback_next_unit_seconds: float,
    observed_unit_seconds: list[float] | tuple[float, ...] = (),
) -> bool:
    """Decide at a safe boundary whether another unit can fit.

    A unit is one optimizer update or one evaluation example. The next-unit
    estimate is the larger of a configured conservative fallback and every
    observed duration, preventing a fast recent unit from erasing headroom.
    """

    if save_reserve_seconds < 0:
        raise ValueError("save reserve must be nonnegative")
    if fallback_next_unit_seconds <= 0:
        raise ValueError("fallback next-unit duration must be positive")
    if any(duration <= 0 for duration in observed_unit_seconds):
        raise ValueError("observed unit durations must be positive")
    next_unit_seconds = max(
        [fallback_next_unit_seconds, *observed_unit_seconds]
    )
    return now_epoch + next_unit_seconds + save_reserve_seconds >= deadline_epoch


def training_completion_status(
    *, completed_updates: int, configured_updates: int, deadline_triggered: bool
) -> str:
    """Classify a bounded training result without promoting a partial run."""

    if configured_updates <= 0 or not 0 <= completed_updates <= configured_updates:
        raise ValueError("invalid completed/configured update counts")
    if completed_updates == configured_updates:
        return "COMPLETE"
    if deadline_triggered:
        return "INCOMPLETE"
    raise ValueError("training stopped early without the deadline guard")
