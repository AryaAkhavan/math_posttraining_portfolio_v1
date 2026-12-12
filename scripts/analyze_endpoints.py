#!/usr/bin/env python3
"""Build paired endpoint evidence from saved deterministic predictions."""

from __future__ import annotations

import argparse
from pathlib import Path

from math_posttraining.io import read_json, read_jsonl, write_json
from math_posttraining.reporting import endpoint_summary, paired_endpoint_summary


def parse_named_path(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("expected NAME=PATH")
    name, raw_path = value.split("=", 1)
    if not name or not raw_path:
        raise argparse.ArgumentTypeError("expected nonempty NAME=PATH")
    return name, Path(raw_path)


def parse_named_integer(value: str) -> tuple[str, int]:
    name, path = parse_named_path(value)
    try:
        number = int(str(path))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected NAME=INTEGER") from exc
    if number < 0:
        raise argparse.ArgumentTypeError("allocated seconds must be nonnegative")
    return name, number


def parse_contrast(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("expected CANDIDATE=REFERENCE")
    candidate, reference = value.split("=", 1)
    if not candidate or not reference:
        raise argparse.ArgumentTypeError("expected nonempty CANDIDATE=REFERENCE")
    return candidate, reference


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", action="append", type=parse_named_path, required=True)
    parser.add_argument("--allocated-seconds", action="append", type=parse_named_integer, default=[])
    parser.add_argument("--validation-ids", required=True)
    parser.add_argument("--contrast", action="append", type=parse_contrast, required=True)
    parser.add_argument("--primary-contrast", type=parse_contrast, required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    endpoint_paths = dict(args.endpoint)
    allocated_seconds = dict(args.allocated_seconds)
    if len(endpoint_paths) != len(args.endpoint):
        raise ValueError("endpoint names must be unique")
    contrasts = list(args.contrast)
    if args.primary_contrast not in contrasts:
        raise ValueError("primary contrast must also be listed with --contrast")
    contrast_names = [f"{candidate}_minus_{reference}" for candidate, reference in contrasts]
    if len(contrast_names) != len(set(contrast_names)):
        raise ValueError("contrast names must be unique")
    for candidate, reference in contrasts:
        if candidate not in endpoint_paths or reference not in endpoint_paths:
            raise ValueError(f"contrast endpoint is missing: {candidate}={reference}")
    unknown_allocations = set(allocated_seconds) - set(endpoint_paths)
    if unknown_allocations:
        raise ValueError(f"allocation supplied for unknown endpoints: {unknown_allocations}")

    expected_ids = read_json(args.validation_ids)
    rows = {name: read_jsonl(path) for name, path in endpoint_paths.items()}
    summaries = {}
    for name, endpoint_rows in rows.items():
        summary = endpoint_summary(endpoint_rows, expected_ids)
        summary["predictions_path"] = str(endpoint_paths[name])
        summary["allocated_gpu_seconds"] = allocated_seconds.get(name)
        summary_path = endpoint_paths[name].with_name("summary.json")
        if summary_path.exists():
            generated_summary = read_json(summary_path)
            summary["generation_elapsed_seconds"] = generated_summary.get(
                "generation_elapsed_seconds"
            )
            summary["peak_allocated_gpu_bytes"] = generated_summary.get(
                "peak_allocated_gpu_bytes"
            )
        summaries[name] = summary

    pairwise = {}
    paired_outcomes = {}
    for candidate, reference in contrasts:
        comparison, outcomes = paired_endpoint_summary(
            rows[reference], rows[candidate]
        )
        name = f"{candidate}_minus_{reference}"
        pairwise[name] = comparison
        paired_outcomes[f"{candidate}_vs_{reference}"] = outcomes

    write_json(
        args.output,
        {
            "validation_ids_path": args.validation_ids,
            "validation_examples": len(expected_ids),
            "primary_contrast": (
                f"{args.primary_contrast[0]}_minus_{args.primary_contrast[1]}"
            ),
            "endpoints": summaries,
            "pairwise": pairwise,
            "paired_outcomes": paired_outcomes,
        },
    )


if __name__ == "__main__":
    main()
