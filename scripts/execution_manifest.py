#!/usr/bin/env python3
"""Create or verify a byte-level manifest for an execution commit."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import subprocess

from math_posttraining.io import read_json, write_json


def git_output(*args: str, binary: bool = False):
    return subprocess.check_output(["git", *args], text=not binary)


def create_manifest(commit: str) -> dict:
    resolved = git_output("rev-parse", commit).strip()
    paths = [
        line
        for line in git_output("ls-tree", "-r", "--name-only", resolved).splitlines()
        if line
    ]
    hashes = {}
    for path in paths:
        content = git_output("show", f"{resolved}:{path}", binary=True)
        hashes[path] = hashlib.sha256(content).hexdigest()
    return {"execution_commit": resolved, "tracked_file_sha256": hashes}


def verify_manifest(manifest: dict) -> None:
    mismatches = []
    for raw_path, expected in manifest["tracked_file_sha256"].items():
        path = Path(raw_path)
        if not path.is_file():
            mismatches.append(f"missing:{path}")
            continue
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            mismatches.append(f"changed:{path}")
    if mismatches:
        raise ValueError(
            "working files do not match execution commit: " + ", ".join(mismatches[:10])
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["create", "verify"])
    parser.add_argument("--commit", default="HEAD")
    parser.add_argument("--manifest", required=True)
    args = parser.parse_args()

    if args.command == "create":
        manifest = create_manifest(args.commit)
        write_json(args.manifest, manifest)
        print(f"execution_commit={manifest['execution_commit']}")
        print(f"tracked_files={len(manifest['tracked_file_sha256'])}")
    else:
        manifest = read_json(args.manifest)
        verify_manifest(manifest)
        print(f"execution_commit={manifest['execution_commit']}")
        print("source_manifest=verified")


if __name__ == "__main__":
    main()
