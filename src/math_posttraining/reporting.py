"""Paired endpoint statistics for the fixed development validation reserve."""

from __future__ import annotations

import math
import random
import statistics
from typing import Any, Iterable


def prediction_by_id(
    rows: Iterable[dict[str, Any]], expected_ids: Iterable[str] | None = None
) -> dict[str, dict[str, Any]]:
    """Index a complete deterministic endpoint and reject invalid record sets."""

    indexed: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row.get("technical_failure") is not None:
            raise ValueError(f"technical failure for {row.get('id')}: {row['technical_failure']}")
        if row.get("completion_index") != 0:
            raise ValueError(
                f"endpoint record for {row.get('id')} is not deterministic completion 0"
            )
        example_id = str(row["id"])
        if example_id in indexed:
            raise ValueError(f"multiple endpoint completions for {example_id}")
        indexed[example_id] = row
    if not indexed:
        raise ValueError("endpoint has no prediction records")
    if expected_ids is not None:
        expected = [str(example_id) for example_id in expected_ids]
        if len(expected) != len(set(expected)):
            raise ValueError("frozen validation IDs contain duplicates")
        missing = sorted(set(expected) - set(indexed))
        extra = sorted(set(indexed) - set(expected))
        if missing or extra:
            raise ValueError(
                "endpoint does not exactly match frozen validation IDs: "
                f"missing={missing[:3]}, extra={extra[:3]}"
            )
    return indexed


def endpoint_summary(
    rows: Iterable[dict[str, Any]], expected_ids: Iterable[str] | None = None
) -> dict[str, Any]:
    """Summarize one deterministic endpoint without dropping invalid formats."""

    indexed = prediction_by_id(rows, expected_ids)
    records = list(indexed.values())
    lengths = [int(row["generated_tokens"]) for row in records]
    correct = sum(bool(row["correct"]) for row in records)
    return {
        "examples": len(records),
        "correct": correct,
        "accuracy": correct / len(records),
        "format_valid": sum(bool(row["format_valid"]) for row in records),
        "truncated": sum(bool(row["truncated"]) for row in records),
        "technical_failures": 0,
        "generated_tokens": sum(lengths),
        "mean_generated_tokens": statistics.fmean(lengths),
        "median_generated_tokens": statistics.median(lengths),
    }


def percentile(sorted_values: list[float], probability: float) -> float:
    """Linearly interpolate a percentile from an already sorted sample."""

    if not sorted_values:
        raise ValueError("cannot take a percentile of an empty sample")
    if not 0 <= probability <= 1:
        raise ValueError("probability must be in [0, 1]")
    position = probability * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    weight = position - lower
    return sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight


def paired_bootstrap_interval(
    differences: list[int], *, samples: int, seed: int, confidence: float = 0.95
) -> tuple[float, float]:
    """Percentile interval for the mean paired correctness difference.

    Each value is candidate correctness minus reference correctness for the
    same question and is therefore one of ``{-1, 0, 1}``. This interval
    describes uncertainty across this fixed question set; it does not capture
    training-seed variation.
    """

    if not differences:
        raise ValueError("paired differences are empty")
    if samples <= 0:
        raise ValueError("bootstrap sample count must be positive")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")
    generator = random.Random(seed)
    count = len(differences)
    means = [
        sum(differences[generator.randrange(count)] for _ in range(count)) / count
        for _ in range(samples)
    ]
    means.sort()
    tail = (1 - confidence) / 2
    return percentile(means, tail), percentile(means, 1 - tail)


def paired_endpoint_summary(
    reference_rows: Iterable[dict[str, Any]],
    candidate_rows: Iterable[dict[str, Any]],
    *,
    bootstrap_samples: int = 10_000,
    bootstrap_seed: int = 20261220,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return paired accuracy evidence and per-question correctness flags."""

    reference = prediction_by_id(reference_rows)
    candidate = prediction_by_id(candidate_rows)
    if set(reference) != set(candidate):
        missing_candidate = sorted(set(reference) - set(candidate))
        missing_reference = sorted(set(candidate) - set(reference))
        raise ValueError(
            "endpoint ID sets differ: "
            f"missing candidate={missing_candidate[:3]}, "
            f"missing reference={missing_reference[:3]}"
        )

    paired_rows = []
    differences = []
    for example_id in reference:
        reference_correct = bool(reference[example_id]["correct"])
        candidate_correct = bool(candidate[example_id]["correct"])
        difference = int(candidate_correct) - int(reference_correct)
        differences.append(difference)
        paired_rows.append(
            {
                "id": example_id,
                "reference_correct": reference_correct,
                "candidate_correct": candidate_correct,
                "difference": difference,
            }
        )

    lower, upper = paired_bootstrap_interval(
        differences, samples=bootstrap_samples, seed=bootstrap_seed
    )
    return (
        {
            "examples": len(differences),
            "candidate_minus_reference_accuracy": statistics.fmean(differences),
            "candidate_minus_reference_percentage_points": 100
            * statistics.fmean(differences),
            "candidate_wins": sum(value == 1 for value in differences),
            "candidate_losses": sum(value == -1 for value in differences),
            "ties": sum(value == 0 for value in differences),
            "paired_bootstrap_confidence": 0.95,
            "paired_bootstrap_samples": bootstrap_samples,
            "paired_bootstrap_seed": bootstrap_seed,
            "paired_bootstrap_interval": [lower, upper],
            "uncertainty_scope": (
                "fixed-question resampling only; does not estimate training-seed variability"
            ),
        },
        paired_rows,
    )
