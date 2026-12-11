#!/usr/bin/env python3
"""Record exact package and immutable Hugging Face revisions."""

from __future__ import annotations

import argparse
import importlib.metadata
import platform
import subprocess

from math_posttraining.io import read_json, write_json


PACKAGES = [
    "accelerate",
    "datasets",
    "huggingface-hub",
    "peft",
    "safetensors",
    "torch",
    "transformers",
    "trl",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/stage1.json")
    parser.add_argument("--output", default="artifacts/environment.json")
    args = parser.parse_args()

    from huggingface_hub import HfApi

    config = read_json(args.config)
    api = HfApi()
    model_info = api.model_info(config["model"]["id"], revision=config["model"]["revision"])
    dataset_info = api.dataset_info(
        config["dataset"]["id"], revision=config["dataset"]["revision"]
    )
    try:
        nvidia_smi = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            text=True,
        ).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        nvidia_smi = None
    write_json(
        args.output,
        {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": {name: importlib.metadata.version(name) for name in PACKAGES},
            "model_id": config["model"]["id"],
            "model_requested_revision": config["model"]["revision"],
            "model_resolved_revision": model_info.sha,
            "tokenizer_requested_revision": config["model"]["tokenizer_revision"],
            "tokenizer_resolved_revision": model_info.sha,
            "dataset_id": config["dataset"]["id"],
            "dataset_requested_revision": config["dataset"]["revision"],
            "dataset_resolved_revision": dataset_info.sha,
            "gpu": nvidia_smi,
        },
    )


if __name__ == "__main__":
    main()
