"""Pure helpers for post-hoc analysis of preserved training artifacts."""

from __future__ import annotations

import math
from typing import Sequence


def linear_percentile(sorted_values: Sequence[int], probability: float) -> float:
    """Return a linearly interpolated percentile from an already sorted sequence."""

    if not sorted_values:
        raise ValueError("cannot summarize an empty sequence")
    if not 0.0 <= probability <= 1.0:
        raise ValueError("probability must be between zero and one")
    position = probability * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(sorted_values[lower])
    weight = position - lower
    return (1.0 - weight) * sorted_values[lower] + weight * sorted_values[upper]


def summarize_integer_values(values: Sequence[int]) -> dict[str, float | int]:
    """Summarize non-negative integer lengths with explicit percentile semantics."""

    if not values:
        raise ValueError("cannot summarize an empty sequence")
    if any(value < 0 for value in values):
        raise ValueError("length summaries require non-negative values")
    ordered = sorted(values)
    return {
        "count": len(ordered),
        "minimum": ordered[0],
        "p25": linear_percentile(ordered, 0.25),
        "median": linear_percentile(ordered, 0.50),
        "p75": linear_percentile(ordered, 0.75),
        "p90": linear_percentile(ordered, 0.90),
        "p95": linear_percentile(ordered, 0.95),
        "p99": linear_percentile(ordered, 0.99),
        "maximum": ordered[-1],
        "mean": sum(ordered) / len(ordered),
    }


def reconcile_examples_consumed(
    *,
    dataset_examples: int,
    gradient_accumulation_steps: int,
    optimizer_updates: int,
    per_device_train_batch_size: int = 1,
) -> dict[str, int | float]:
    """Count microbatches when Trainer flushes accumulation at epoch boundaries.

    A dataset of ``N`` rows, batch size ``B``, and accumulation ``G`` has
    ``ceil(ceil(N / B) / G)`` optimizer updates per full epoch. The final
    update may have fewer than ``B * G`` examples; multiplying every update
    by that nominal batch therefore overcounts whenever an epoch boundary was
    crossed. This assumes the single-device, non-dropping dataloader used by
    this project.
    """

    if dataset_examples <= 0:
        raise ValueError("dataset_examples must be positive")
    if gradient_accumulation_steps <= 0:
        raise ValueError("gradient_accumulation_steps must be positive")
    if per_device_train_batch_size <= 0:
        raise ValueError("per_device_train_batch_size must be positive")
    if optimizer_updates < 0:
        raise ValueError("optimizer_updates cannot be negative")

    examples_per_full_update = (
        per_device_train_batch_size * gradient_accumulation_steps
    )
    microbatches_per_epoch = math.ceil(
        dataset_examples / per_device_train_batch_size
    )
    updates_per_epoch = math.ceil(
        microbatches_per_epoch / gradient_accumulation_steps
    )
    complete_epochs, updates_in_partial_epoch = divmod(
        optimizer_updates, updates_per_epoch
    )
    examples_in_partial_epoch = min(
        dataset_examples,
        updates_in_partial_epoch * examples_per_full_update,
    )
    actual_examples = complete_epochs * dataset_examples + examples_in_partial_epoch
    naive_examples = optimizer_updates * examples_per_full_update
    final_partial_update_examples = dataset_examples - (
        (updates_per_epoch - 1) * examples_per_full_update
    )
    return {
        "dataset_examples": dataset_examples,
        "per_device_train_batch_size": per_device_train_batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "optimizer_updates": optimizer_updates,
        "optimizer_updates_per_complete_epoch": updates_per_epoch,
        "complete_epochs": complete_epochs,
        "updates_in_partial_epoch": updates_in_partial_epoch,
        "examples_in_partial_epoch": examples_in_partial_epoch,
        "examples_in_final_update_of_complete_epoch": final_partial_update_examples,
        "actual_examples_consumed": actual_examples,
        "naive_updates_times_accumulation": naive_examples,
        "naive_overcount": naive_examples - actual_examples,
        "reconciled_epoch": actual_examples / dataset_examples,
    }


def common_prefix_length(left: Sequence[int], right: Sequence[int]) -> int:
    """Count equal leading token IDs, matching TRL's completion-mask boundary."""

    length = 0
    for left_token, right_token in zip(left, right, strict=False):
        if left_token != right_token:
            break
        length += 1
    return length
