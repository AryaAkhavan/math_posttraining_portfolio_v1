#!/usr/bin/env python3
"""Download only GSM8K train and freeze deterministic train/validation files."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import random

from math_posttraining.answers import extract_gsm8k_gold, fraction_to_string
from math_posttraining.data import deterministic_group_split, normalized_overlap, stable_example_id
from math_posttraining.io import read_json, read_jsonl, write_json, write_jsonl
from math_posttraining.prompts import prompt_messages, sft_completion


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def uniformly_selected_ids(
    rows: list[dict[str, object]], *, count: int, seed: int
) -> list[str]:
    """Select fixed IDs uniformly without replacement, preserving draw order."""

    if count < 0 or count > len(rows):
        raise ValueError(f"cannot select {count} IDs from {len(rows)} rows")
    indices = random.Random(seed).sample(range(len(rows)), count)
    return [str(rows[index]["id"]) for index in indices]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/stage1.json")
    parser.add_argument("--output-dir", default="data")
    args = parser.parse_args()

    from datasets import load_dataset
    from huggingface_hub import HfApi, hf_hub_download

    config = read_json(args.config)
    dataset_config = config["dataset"]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Resolve a mutable requested revision to an immutable commit before loading.
    info = HfApi().dataset_info(
        repo_id=dataset_config["id"], revision=dataset_config["revision"]
    )
    resolved_revision = info.sha
    # Download the immutable official train parquet directly. Loading the
    # repository's dataset builder can materialize every split even when the
    # caller requests split="train"; this path never opens the test parquet.
    train_parquet = hf_hub_download(
        repo_id=dataset_config["id"],
        filename=dataset_config["train_file"],
        repo_type="dataset",
        revision=resolved_revision,
    )
    source = load_dataset(
        "parquet", data_files={"train": train_parquet}, split="train"
    )
    records = [dict(row) for row in source]
    train_indices, validation_indices = deterministic_group_split(
        records,
        validation_size=dataset_config["validation_size"],
        seed=dataset_config["split_seed"],
    )

    def materialize(indices: list[int]) -> list[dict[str, object]]:
        materialized = []
        for source_index in indices:
            row = records[source_index]
            materialized.append(
                {
                    "id": stable_example_id(source_index, row["question"]),
                    "source_index": source_index,
                    "question": row["question"],
                    "answer": row["answer"],
                    "gold_answer": fraction_to_string(extract_gsm8k_gold(row["answer"])),
                }
            )
        return materialized

    train = materialize(train_indices)
    validation = materialize(validation_indices)
    overlap = normalized_overlap(train, validation)
    if overlap:
        raise AssertionError(f"split contains {len(overlap)} normalized-question overlaps")

    write_jsonl(output_dir / "train.jsonl", train)
    write_jsonl(output_dir / "validation.jsonl", validation)
    write_jsonl(
        output_dir / "sft_train.jsonl",
        (
            {
                "id": row["id"],
                "prompt": prompt_messages(str(row["question"])),
                "completion": [
                    {"role": "assistant", "content": sft_completion(str(row["answer"]))}
                ],
            }
            for row in train
        ),
    )
    write_jsonl(
        output_dir / "grpo_train.jsonl",
        (
            {
                "example_id": row["id"],
                "prompt": prompt_messages(str(row["question"])),
                "answer": row["gold_answer"],
            }
            for row in train
        ),
    )
    write_json(
        output_dir / "baseline_validation_ids.json",
        [row["id"] for row in validation[: config["evaluation"]["baseline_examples"]]],
    )
    write_json(
        output_dir / "reward_signal_train_ids.json",
        [row["id"] for row in train[: config["evaluation"]["signal_examples"]]],
    )

    # These selections are frozen before any follow-up outcomes are observed.
    # They use TRAIN only for learning-signal checks and the development
    # validation reserve only for deterministic endpoint evaluation.
    followup_config_path = Path("configs/followup.json")
    followup_files: list[Path] = []
    if followup_config_path.exists():
        selections = read_json(followup_config_path)["fixed_selections"]
        main_validation_ids = output_dir / "main_validation_ids.json"
        post_sft_signal_ids = output_dir / "post_sft_signal_train_ids.json"
        grpo_live_check_ids = output_dir / "grpo_live_check_train_ids.json"
        grpo_live_check_data = output_dir / "grpo_live_check_train.jsonl"
        write_json(
            main_validation_ids,
            [row["id"] for row in validation[: selections["main_validation_examples"]]],
        )
        write_json(
            post_sft_signal_ids,
            uniformly_selected_ids(
                train,
                count=selections["post_sft_signal_examples"],
                seed=selections["post_sft_signal_seed"],
            ),
        )
        fixed_grpo_ids = uniformly_selected_ids(
            train,
            count=selections["grpo_live_check_examples"],
            seed=selections["grpo_live_check_seed"],
        )
        write_json(grpo_live_check_ids, fixed_grpo_ids)
        grpo_by_id = {
            row["example_id"]: row for row in read_jsonl(output_dir / "grpo_train.jsonl")
        }
        write_jsonl(
            grpo_live_check_data,
            (grpo_by_id[example_id] for example_id in fixed_grpo_ids),
        )
        followup_files = [
            main_validation_ids,
            post_sft_signal_ids,
            grpo_live_check_ids,
            grpo_live_check_data,
        ]

    files = [
        output_dir / "train.jsonl",
        output_dir / "validation.jsonl",
        output_dir / "sft_train.jsonl",
        output_dir / "grpo_train.jsonl",
        output_dir / "baseline_validation_ids.json",
        output_dir / "reward_signal_train_ids.json",
        *followup_files,
    ]
    write_json(
        output_dir / "split_metadata.json",
        {
            "dataset_id": dataset_config["id"],
            "dataset_config": dataset_config["config"],
            "requested_revision": dataset_config["revision"],
            "resolved_revision": resolved_revision,
            "license": dataset_config["license"],
            "source_split_loaded": "train",
            "source_train_file": dataset_config["train_file"],
            "official_test_split_loaded": False,
            "source_train_examples": len(records),
            "training_examples": len(train),
            "validation_examples": len(validation),
            "split_seed": dataset_config["split_seed"],
            "normalized_question_overlap_count": 0,
            "stable_id_scheme": "source-index plus first 12 hex chars of SHA-256(normalized question)",
            "files_sha256": {path.name: sha256_file(path) for path in files},
            "datasets_fingerprint": source._fingerprint,
        },
    )


if __name__ == "__main__":
    main()

