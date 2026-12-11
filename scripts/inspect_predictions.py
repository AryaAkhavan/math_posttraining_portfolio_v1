#!/usr/bin/env python3
"""Create a small deterministic error sample without changing evaluation scores."""

from __future__ import annotations

import argparse

from math_posttraining.io import read_jsonl, write_json


def error_category(row: dict) -> str:
    if row.get("technical_failure") is not None:
        return "technical_failure"
    if row.get("truncated"):
        return "truncated_output"
    if not row.get("format_valid"):
        return "format_or_parser_failure"
    if not row.get("correct"):
        return "incorrect_final_value_review_reasoning_manually"
    raise ValueError("row is not an error")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--data", default="data/validation.jsonl")
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, default=8)
    args = parser.parse_args()

    examples = {row["id"]: row for row in read_jsonl(args.data)}
    errors = []
    for prediction in read_jsonl(args.predictions):
        if prediction.get("correct") is True and prediction.get("technical_failure") is None:
            continue
        source = examples.get(prediction["id"], {})
        errors.append(
            {
                "id": prediction["id"],
                "category": error_category(prediction),
                "question": source.get("question"),
                "reference_answer": prediction.get("reference_answer"),
                "parsed_answer": prediction.get("parsed_answer"),
                "parse_status": prediction.get("parse_status"),
                "truncated": prediction.get("truncated"),
                "technical_failure": prediction.get("technical_failure"),
                "completion": prediction.get("completion"),
            }
        )
        if len(errors) == args.limit:
            break
    write_json(args.output, {"selection": "first errors in fixed ID order", "errors": errors})


if __name__ == "__main__":
    main()

