#!/usr/bin/env python3
"""Apply a corrected parser to preserved generations without regenerating."""

from __future__ import annotations

import argparse
from pathlib import Path

from math_posttraining.answers import score_completion
from math_posttraining.io import read_json, read_jsonl, write_json, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--original-summary", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    rows = read_jsonl(args.predictions)
    rescored = []
    for row in rows:
        updated = dict(row)
        if row.get("technical_failure") is None:
            updated.update(score_completion(row["completion"], row["reference_answer"]))
        rescored.append(updated)

    successful = [row for row in rescored if row.get("technical_failure") is None]
    original = read_json(args.original_summary)
    summary = dict(original)
    summary.update(
        {
            "rescored_from": args.predictions,
            "parser_correction": "Added strict support for exactly one model-native numeric LaTeX box",
            "final_answer_correct": sum(bool(row["correct"]) for row in successful),
            "final_answer_correctness_rate": sum(bool(row["correct"]) for row in successful)
            / len(successful),
            "format_valid": sum(bool(row["format_valid"]) for row in successful),
            "format_validity_rate": sum(bool(row["format_valid"]) for row in successful)
            / len(successful),
        }
    )
    output_dir = Path(args.output_dir)
    write_jsonl(output_dir / "predictions.jsonl", rescored)
    write_json(output_dir / "summary.json", summary)


if __name__ == "__main__":
    main()

