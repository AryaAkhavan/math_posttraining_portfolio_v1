#!/usr/bin/env python3
"""Verify frozen data bytes immediately before a comparison phase."""

from __future__ import annotations

import argparse

from math_posttraining.integrity import verify_phase_inputs
from math_posttraining.io import read_json, write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/main_comparison.json")
    parser.add_argument("--phase", required=True)
    parser.add_argument("--output")
    args = parser.parse_args()

    verified = verify_phase_inputs(read_json(args.config), args.phase)
    result = {"phase": args.phase, "verified": verified}
    if args.output:
        write_json(args.output, result)
    for record in verified:
        print(f"verified {record['path']} {record['sha256']}")


if __name__ == "__main__":
    main()
