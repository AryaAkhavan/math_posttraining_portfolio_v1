"""One prompt and target format shared by evaluation, SFT, and GRPO."""

from __future__ import annotations

import re
from typing import Sequence

from .answers import extract_gsm8k_gold, fraction_to_string


SYSTEM_PROMPT = (
    "You are a careful mathematical problem solver. Work through the problem "
    "clearly, then put only the final numeric value inside exactly one LaTeX "
    "box in this format: \\boxed{<number>}. Use a plain signed integer, decimal, "
    "thousands-separated number, or fraction such as \\boxed{-3/4}."
)


def user_prompt(question: str) -> str:
    return f"Solve this problem:\n\n{question.strip()}"


def prompt_messages(question: str) -> list[dict[str, str]]:
    # The function accepts only a question, making it impossible for a caller
    # to accidentally interpolate the solution or gold answer.
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt(question)},
    ]


def sft_completion(gsm8k_answer: str) -> str:
    gold = extract_gsm8k_gold(gsm8k_answer)
    explanation = gsm8k_answer.rsplit("####", 1)[0].strip()
    # Calculator annotations expose redundant expression results and are not
    # part of the requested answer protocol.
    explanation = re.sub(r"<<[^<>]*>>", "", explanation).strip()
    return f"{explanation}\n\\boxed{{{fraction_to_string(gold)}}}"


def completion_only_labels(
    input_ids: Sequence[int], prompt_length: int, pad_token_id: int
) -> list[int]:
    """Educational mirror of completion-only causal-LM masking.

    Production SFT uses TRL's prompt-completion collator. This small function
    makes the intended invariant directly testable without model downloads.
    """

    if not 0 <= prompt_length <= len(input_ids):
        raise ValueError("prompt_length is outside input_ids")
    return [
        token if index >= prompt_length and token != pad_token_id else -100
        for index, token in enumerate(input_ids)
    ]

