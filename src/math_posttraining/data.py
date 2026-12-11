"""Deterministic GSM8K split construction with stable IDs."""

from __future__ import annotations

from collections import defaultdict
import hashlib
import random
import re
import unicodedata
from typing import Iterable, Mapping, Sequence


def normalize_question(question: str) -> str:
    normalized = unicodedata.normalize("NFKC", question).strip().lower()
    return re.sub(r"\s+", " ", normalized)


def stable_example_id(source_index: int, question: str) -> str:
    digest = hashlib.sha256(normalize_question(question).encode("utf-8")).hexdigest()[:12]
    return f"gsm8k-main-train-{source_index:05d}-{digest}"


def deterministic_group_split(
    records: Sequence[Mapping[str, str]], validation_size: int = 256, seed: int = 42
) -> tuple[list[int], list[int]]:
    """Select exactly validation_size records without question overlap.

    Equal normalized questions are indivisible groups. A deterministic bounded
    subset-sum chooses whole groups, so duplicates can never straddle splits.
    """

    if not 0 < validation_size < len(records):
        raise ValueError("validation_size must be between zero and dataset size")

    groups: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        groups[normalize_question(record["question"])].append(index)

    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    reachable: dict[int, tuple[str, ...]] = {0: ()}
    for key in keys:
        size = len(groups[key])
        updates: dict[int, tuple[str, ...]] = {}
        for subtotal, chosen in sorted(reachable.items(), reverse=True):
            new_total = subtotal + size
            if new_total <= validation_size and new_total not in reachable and new_total not in updates:
                updates[new_total] = chosen + (key,)
        reachable.update(updates)
        if validation_size in reachable:
            break

    if validation_size not in reachable:
        raise ValueError("cannot create exact validation size without splitting duplicate questions")

    selected_keys = set(reachable[validation_size])
    validation_indices = [index for key in keys if key in selected_keys for index in groups[key]]
    selected_indices = set(validation_indices)
    train_indices = [index for index in range(len(records)) if index not in selected_indices]

    train_questions = {normalize_question(records[index]["question"]) for index in train_indices}
    validation_questions = {
        normalize_question(records[index]["question"]) for index in validation_indices
    }
    overlap = train_questions & validation_questions
    if overlap:
        raise AssertionError(f"normalized-question split overlap: {len(overlap)}")
    if len(validation_indices) != validation_size:
        raise AssertionError("validation split has the wrong size")
    return train_indices, validation_indices


def normalized_overlap(
    left: Iterable[Mapping[str, str]], right: Iterable[Mapping[str, str]]
) -> set[str]:
    left_questions = {normalize_question(row["question"]) for row in left}
    right_questions = {normalize_question(row["question"]) for row in right}
    return left_questions & right_questions

