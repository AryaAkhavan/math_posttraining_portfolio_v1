"""TRL-compatible binary GSM8K reward."""

from __future__ import annotations

from typing import Any

from .answers import score_completion


def completion_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict) and isinstance(last.get("content"), str):
            return last["content"]
    raise TypeError(f"unsupported completion shape: {type(completion).__name__}")


def exact_answer_reward(
    completions: list[Any], answer: list[str], **_: Any
) -> list[float]:
    if len(completions) != len(answer):
        raise ValueError("reward references are not aligned with completions")
    return [
        float(score_completion(completion_text(completion), reference)["reward"])
        for completion, reference in zip(completions, answer, strict=True)
    ]

