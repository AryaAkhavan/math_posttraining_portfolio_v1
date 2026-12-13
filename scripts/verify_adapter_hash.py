#!/usr/bin/env python3
"""Verify one saved PEFT adapter before it enters endpoint evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path

from math_posttraining.integrity import sha256_file
from math_posttraining.io import write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--output")
    args = parser.parse_args()

    adapter_file = Path(args.adapter) / "adapter_model.safetensors"
    if not adapter_file.is_file():
        raise FileNotFoundError(f"adapter weights are missing: {adapter_file}")
    actual_sha256 = sha256_file(adapter_file)
    if actual_sha256 != args.expected_sha256:
        raise ValueError(
            "adapter hash mismatch: "
            f"expected {args.expected_sha256}, got {actual_sha256}"
        )
    result = {
        "adapter": args.adapter,
        "adapter_model_sha256": actual_sha256,
        "status": "VERIFIED",
    }
    if args.output:
        write_json(args.output, result)
    print(f"adapter_sha256={actual_sha256}")
    print("adapter_integrity=VERIFIED")


if __name__ == "__main__":
    main()
