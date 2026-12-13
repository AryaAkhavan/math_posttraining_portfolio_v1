#!/usr/bin/env python3
"""Audit the completed comparison using saved CPU-side artifacts only."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from math_posttraining.diagnosis import (
    common_prefix_length,
    reconcile_examples_consumed,
    summarize_integer_values,
)
from math_posttraining.io import read_json, read_jsonl, write_json
from math_posttraining.prompts import prompt_messages, sft_completion


def rows_by_id(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Index unique saved rows by stable example ID."""

    indexed = {str(row["id"]): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("saved rows contain duplicate example IDs")
    return indexed


def endpoint_outcome(row: dict[str, Any]) -> dict[str, Any]:
    """Retain the scored fields needed to compare preserved endpoint outputs."""

    return {
        "parsed_answer": row["parsed_answer"],
        "correct": bool(row["correct"]),
        "format_valid": bool(row["format_valid"]),
        "truncated": bool(row["truncated"]),
        "technical_failure": bool(row["technical_failure"]),
    }


def compare_endpoint_outcomes(
    example_ids: list[str],
    *,
    original_by_id: dict[str, dict[str, Any]],
    shared_by_id: dict[str, dict[str, Any]],
    grpo_by_id: dict[str, dict[str, Any]],
    continued_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Align saved scored answers from all four endpoints by stable ID."""

    return [
        {
            "id": example_id,
            "original": endpoint_outcome(original_by_id[example_id]),
            "shared_sft": endpoint_outcome(shared_by_id[example_id]),
            "main_grpo": endpoint_outcome(grpo_by_id[example_id]),
            "continued_sft": endpoint_outcome(continued_by_id[example_id]),
        }
        for example_id in example_ids
    ]


def endpoint_transition_audit(
    original: list[dict[str, Any]],
    shared_sft: list[dict[str, Any]],
    grpo: list[dict[str, Any]],
    continued_sft: list[dict[str, Any]],
) -> dict[str, Any]:
    """Identify the two requested error sets without rescoring generations."""

    original_by_id = rows_by_id(original)
    shared_by_id = rows_by_id(shared_sft)
    grpo_by_id = rows_by_id(grpo)
    continued_by_id = rows_by_id(continued_sft)
    id_sets = [
        set(rows)
        for rows in (original_by_id, shared_by_id, grpo_by_id, continued_by_id)
    ]
    if any(ids != id_sets[0] for ids in id_sets[1:]):
        raise ValueError("endpoint IDs do not match")

    original_correct_shared_wrong = [
        example_id
        for example_id in original_by_id
        if original_by_id[example_id]["correct"] and not shared_by_id[example_id]["correct"]
    ]
    disagreements = [
        example_id
        for example_id in grpo_by_id
        if bool(grpo_by_id[example_id]["correct"])
        != bool(continued_by_id[example_id]["correct"])
    ]
    grpo_wins = [example_id for example_id in disagreements if grpo_by_id[example_id]["correct"]]
    continued_wins = [
        example_id for example_id in disagreements if continued_by_id[example_id]["correct"]
    ]

    return {
        "original_correct_shared_sft_wrong": {
            "count": len(original_correct_shared_wrong),
            "ids": original_correct_shared_wrong,
            "four_endpoint_outcomes": compare_endpoint_outcomes(
                original_correct_shared_wrong,
                original_by_id=original_by_id,
                shared_by_id=shared_by_id,
                grpo_by_id=grpo_by_id,
                continued_by_id=continued_by_id,
            ),
        },
        "continuation_disagreements": {
            "count": len(disagreements),
            "ids": disagreements,
            "four_endpoint_outcomes": compare_endpoint_outcomes(
                disagreements,
                original_by_id=original_by_id,
                shared_by_id=shared_by_id,
                grpo_by_id=grpo_by_id,
                continued_by_id=continued_by_id,
            ),
            "grpo_wins": len(grpo_wins),
            "grpo_win_ids": grpo_wins,
            "continued_sft_wins": len(continued_wins),
            "continued_sft_win_ids": continued_wins,
            "grpo_repairs_shared_sft_errors": sum(
                not shared_by_id[example_id]["correct"] for example_id in grpo_wins
            ),
            "grpo_preserves_shared_sft_correct": sum(
                shared_by_id[example_id]["correct"] for example_id in grpo_wins
            ),
            "continued_sft_repairs_shared_sft_errors": sum(
                not shared_by_id[example_id]["correct"] for example_id in continued_wins
            ),
            "continued_sft_preserves_shared_sft_correct": sum(
                shared_by_id[example_id]["correct"] for example_id in continued_wins
            ),
        },
    }


def style_summary(texts: list[str], token_lengths: list[int]) -> dict[str, Any]:
    """Summarize observable response style without assigning causality."""

    return {
        "examples": len(texts),
        "token_lengths": summarize_integer_values(token_lengths),
        "character_lengths": summarize_integer_values([len(text) for text in texts]),
        "line_counts": summarize_integer_values([len(text.splitlines()) for text in texts]),
        "contains_code_fence": sum("```" in text for text in texts),
        "contains_boxed_answer": sum("\\boxed{" in text for text in texts),
        "contains_equals_sign": sum("=" in text for text in texts),
    }


def audit_training_rows(
    *,
    tokenizer: Any,
    train_rows: list[dict[str, Any]],
    canonical_sft_rows: list[dict[str, Any]],
    ordered_sft_rows: list[dict[str, Any]],
    ordered_ids: list[str],
    max_length: int,
) -> dict[str, Any]:
    """Validate target construction and reproduce TRL's prompt/completion mask."""

    train_by_id = rows_by_id(train_rows)
    canonical_by_id = rows_by_id(canonical_sft_rows)
    ordered_by_id = rows_by_id(ordered_sft_rows)
    actual_order = [str(row["id"]) for row in ordered_sft_rows]
    if actual_order != ordered_ids:
        raise ValueError("continued-SFT rows do not match the frozen ID order")
    if set(actual_order) != set(canonical_by_id) or len(actual_order) != len(set(actual_order)):
        raise ValueError("continued-SFT order is not a permutation of canonical SFT rows")

    prompt_mismatches = 0
    target_mismatches = 0
    order_payload_mismatches = 0
    prompt_prefix_mismatches = 0
    prompt_tokens_dropped_at_boundary: list[int] = []
    full_lengths: list[int] = []
    completion_lengths: list[int] = []
    content_token_lengths: list[int] = []
    truncated_sequences = 0
    truncated_completion_targets = 0
    fully_masked_after_truncation = 0
    completion_eos_missing = 0
    completion_eos_removed_by_truncation = 0
    tokens_after_last_completion_eos: list[int] = []
    target_texts: list[str] = []

    eos_token_id = tokenizer.eos_token_id
    for row in canonical_sft_rows:
        example_id = str(row["id"])
        source = train_by_id[example_id]
        expected_prompt = prompt_messages(str(source["question"]))
        expected_completion = [
            {"role": "assistant", "content": sft_completion(str(source["answer"]))}
        ]
        prompt_mismatches += row["prompt"] != expected_prompt
        target_mismatches += row["completion"] != expected_completion
        order_payload_mismatches += ordered_by_id[example_id] != row

        prompt_ids = tokenizer.apply_chat_template(
            row["prompt"], tokenize=True, add_generation_prompt=True
        )["input_ids"]
        prompt_completion_ids = tokenizer.apply_chat_template(
            row["prompt"] + row["completion"], tokenize=True
        )["input_ids"]
        prompt_length = common_prefix_length(prompt_ids, prompt_completion_ids)
        dropped_prompt_tokens = len(prompt_ids) - prompt_length
        prompt_tokens_dropped_at_boundary.append(dropped_prompt_tokens)
        prompt_prefix_mismatches += dropped_prompt_tokens > 0

        completion_ids = prompt_completion_ids[prompt_length:]
        full_lengths.append(len(prompt_completion_ids))
        completion_lengths.append(len(completion_ids))
        target_text = str(row["completion"][0]["content"])
        target_texts.append(target_text)
        content_token_lengths.append(
            len(tokenizer(target_text, add_special_tokens=False)["input_ids"])
        )

        if len(prompt_completion_ids) > max_length:
            truncated_sequences += 1
            if prompt_length < len(prompt_completion_ids):
                truncated_completion_targets += 1
        supervised_tokens_kept = max(0, min(len(prompt_completion_ids), max_length) - prompt_length)
        fully_masked_after_truncation += supervised_tokens_kept == 0

        eos_positions = [
            index for index, token_id in enumerate(completion_ids) if token_id == eos_token_id
        ]
        if not eos_positions:
            completion_eos_missing += 1
        else:
            last_eos = eos_positions[-1]
            tokens_after_last_completion_eos.append(len(completion_ids) - last_eos - 1)
            eos_full_position = prompt_length + last_eos
            completion_eos_removed_by_truncation += eos_full_position >= max_length

    first_2048_completion_lengths = completion_lengths[:2048]
    return {
        "dataset_examples": len(canonical_sft_rows),
        "ordered_rows_are_exact_permutation": True,
        "prompt_construction_mismatches": prompt_mismatches,
        "target_construction_mismatches": target_mismatches,
        "ordered_payload_mismatches": order_payload_mismatches,
        "chat_template": {
            "prompt_prefix_mismatch_examples": prompt_prefix_mismatches,
            "prompt_tokens_dropped_at_boundary": summarize_integer_values(
                prompt_tokens_dropped_at_boundary
            ),
            "tokenizer_eos_token": tokenizer.eos_token,
            "tokenizer_eos_token_id": eos_token_id,
            "tokenizer_pad_token": tokenizer.pad_token,
            "tokenizer_pad_token_id": tokenizer.pad_token_id,
            "padding_and_eos_ids_are_distinct": (
                tokenizer.pad_token_id != tokenizer.eos_token_id
            ),
        },
        "completion_only_targets": {
            "full_sequence_token_lengths": summarize_integer_values(full_lengths),
            "supervised_completion_token_lengths": summarize_integer_values(
                completion_lengths
            ),
            "assistant_content_token_lengths": summarize_integer_values(
                content_token_lengths
            ),
            "main_sft_first_2048_supervised_completion_token_lengths": summarize_integer_values(
                first_2048_completion_lengths
            ),
            "max_length": max_length,
            "sequences_exceeding_max_length": truncated_sequences,
            "completion_targets_truncated": truncated_completion_targets,
            "fully_masked_examples_after_truncation": fully_masked_after_truncation,
            "completion_eos_missing": completion_eos_missing,
            "completion_eos_removed_by_truncation": completion_eos_removed_by_truncation,
            "tokens_after_last_completion_eos": summarize_integer_values(
                tokens_after_last_completion_eos
            ),
        },
        "target_style": style_summary(target_texts, content_token_lengths),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/main_comparison.json")
    parser.add_argument("--output", default="reports/evidence/comparison_cpu_diagnosis.json")
    parser.add_argument(
        "--tokenizer-path",
        help="optional local saved-tokenizer directory; never loads model weights",
    )
    args = parser.parse_args()

    from transformers import AutoTokenizer

    config = read_json(args.config)
    tokenizer_source = args.tokenizer_path or config["model"]["id"]
    tokenizer_kwargs: dict[str, Any] = {
        "use_fast": True,
        "local_files_only": True,
    }
    if args.tokenizer_path is None:
        tokenizer_kwargs["revision"] = config["model"]["tokenizer_revision"]
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, **tokenizer_kwargs)
    train_rows = read_jsonl("data/train.jsonl")
    canonical_sft_rows = read_jsonl("data/sft_train.jsonl")
    ordered_sft_rows = read_jsonl("data/main_continued_sft_train.jsonl")
    ordered_ids = [str(value) for value in read_json("data/main_continued_sft_train_ids.json")]

    original = read_jsonl("results/main_original/predictions.jsonl")
    shared_sft = read_jsonl("results/main_sft/predictions.jsonl")
    grpo = read_jsonl("results/main_grpo/predictions.jsonl")
    continued_sft = read_jsonl("results/main_continued_sft/predictions.jsonl")
    summary = read_json("checkpoints/main_continued_sft_retry/summary.json")
    example_reconciliation = reconcile_examples_consumed(
        dataset_examples=int(summary["training_examples_available"]),
        gradient_accumulation_steps=int(summary["gradient_accumulation_steps"]),
        optimizer_updates=int(summary["global_step"]),
    )
    example_reconciliation.update(
        {
            "historical_summary_field": int(summary["training_examples_consumed"]),
            "trainer_recorded_epoch": float(summary["metrics"]["epoch"]),
            "recorded_epoch_minus_reconciled_epoch": float(summary["metrics"]["epoch"])
            - float(example_reconciliation["reconciled_epoch"]),
            "repeated_examples_in_second_epoch": int(
                example_reconciliation["examples_in_partial_epoch"]
            ),
        }
    )

    target_audit = audit_training_rows(
        tokenizer=tokenizer,
        train_rows=train_rows,
        canonical_sft_rows=canonical_sft_rows,
        ordered_sft_rows=ordered_sft_rows,
        ordered_ids=ordered_ids,
        max_length=int(config["sft"]["max_length"]),
    )
    endpoint_style = {
        "original": style_summary(
            [str(row["completion"]) for row in original],
            [int(row["generated_tokens"]) for row in original],
        ),
        "shared_sft": style_summary(
            [str(row["completion"]) for row in shared_sft],
            [int(row["generated_tokens"]) for row in shared_sft],
        ),
        "main_grpo": style_summary(
            [str(row["completion"]) for row in grpo],
            [int(row["generated_tokens"]) for row in grpo],
        ),
        "continued_sft": style_summary(
            [str(row["completion"]) for row in continued_sft],
            [int(row["generated_tokens"]) for row in continued_sft],
        ),
    }

    output = {
        "status": "CPU_ONLY_POST_HOC_DIAGNOSIS",
        "generation_or_training_performed": False,
        "official_test_split_accessed": False,
        "frozen_comparison_config_changed": False,
        "tokenizer_source": tokenizer_source,
        "endpoint_transitions": endpoint_transition_audit(
            original, shared_sft, grpo, continued_sft
        ),
        "sft_target_audit": target_audit,
        "endpoint_style": endpoint_style,
        "continued_sft_example_reconciliation": example_reconciliation,
    }
    write_json(Path(args.output), output)
    print(f"wrote={args.output}")


if __name__ == "__main__":
    main()
