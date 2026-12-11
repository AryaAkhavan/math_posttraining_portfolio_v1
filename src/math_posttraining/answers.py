"""Strict, deterministic parsing and scoring of final numeric answers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import re
from typing import Any


_INTEGER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)"
_DECIMAL = rf"[+-]?(?:(?:\d{{1,3}}(?:,\d{{3}})+|\d+)\.\d+|\.\d+)"
_NUMBER = rf"(?:{_DECIMAL}|{_INTEGER})"
_FRACTION = rf"(?:{_INTEGER})\s*/\s*(?:{_INTEGER})"
_VALUE = rf"(?:{_FRACTION}|{_NUMBER})"
_FINAL_PREFIX = re.compile(r"^\s*final\s+answer\s*:", re.IGNORECASE)
_FINAL_LINE = re.compile(
    rf"^\s*final\s+answer\s*:\s*(?P<value>{_VALUE})\s*$", re.IGNORECASE
)
_BOX_PREFIX = re.compile(r"\\boxed\s*\{")
_BOXED_VALUE = re.compile(rf"\\boxed\s*\{{\s*(?P<value>{_VALUE})\s*\}}")
_GSM8K_GOLD = re.compile(rf"####\s*(?P<value>{_VALUE})\s*$")


@dataclass(frozen=True)
class ParseResult:
    status: str
    value: Fraction | None
    raw_candidates: tuple[str, ...]

    @property
    def format_valid(self) -> bool:
        return self.status == "valid"

    def serializable(self) -> dict[str, Any]:
        result = asdict(self)
        result["value"] = fraction_to_string(self.value) if self.value is not None else None
        result["raw_candidates"] = list(self.raw_candidates)
        return result


def parse_numeric(text: str) -> Fraction:
    """Parse a documented integer, decimal, or integer fraction exactly.

    Thousands separators must be correctly grouped. No expressions, units, or
    calls are accepted, and ``eval`` is deliberately not used.
    """

    stripped = text.strip()
    if not re.fullmatch(_VALUE, stripped):
        raise ValueError(f"unsupported numeric format: {text!r}")

    if "/" in stripped:
        numerator_text, denominator_text = stripped.split("/", 1)
        numerator = int(numerator_text.replace(",", "").strip())
        denominator = int(denominator_text.replace(",", "").strip())
        if denominator == 0:
            raise ValueError("zero denominator")
        return Fraction(numerator, denominator)

    try:
        return Fraction(Decimal(stripped.replace(",", "")))
    except InvalidOperation as exc:
        raise ValueError(f"invalid decimal: {text!r}") from exc


def parse_final_answer(completion: str) -> ParseResult:
    """Parse exactly one documented explicit final-answer marker.

    The preferred model-native form is ``\\boxed{<number>}``; the earlier
    ``Final answer: <number>`` line remains supported for compatibility.
    Numbers appearing elsewhere in reasoning text are ignored. Multiple
    markers are rejected even if they agree because the output is ambiguous.
    """

    final_lines = [line for line in completion.splitlines() if _FINAL_PREFIX.match(line)]
    boxed_matches = list(_BOXED_VALUE.finditer(completion))
    box_prefix_count = len(_BOX_PREFIX.findall(completion))
    raw = tuple(
        [line.strip() for line in final_lines]
        + [match.group(0) for match in boxed_matches]
    )
    if not final_lines and box_prefix_count == 0:
        return ParseResult("missing_final_answer", None, raw)
    if box_prefix_count != len(boxed_matches):
        return ParseResult("malformed_final_answer", None, raw)

    parsed: list[Fraction] = []
    for line in final_lines:
        match = _FINAL_LINE.fullmatch(line)
        if match is None:
            return ParseResult("malformed_final_answer", None, raw)
        try:
            parsed.append(parse_numeric(match.group("value")))
        except ValueError:
            return ParseResult("malformed_final_answer", None, raw)
    for match in boxed_matches:
        try:
            parsed.append(parse_numeric(match.group("value")))
        except ValueError:
            return ParseResult("malformed_final_answer", None, raw)

    if len(parsed) > 1:
        status = "ambiguous_final_answers" if len(set(parsed)) == 1 else "conflicting_final_answers"
        return ParseResult(status, None, raw)
    return ParseResult("valid", parsed[0], raw)


def extract_gsm8k_gold(answer: str) -> Fraction:
    """Extract the official GSM8K final answer after its terminal #### marker."""

    match = _GSM8K_GOLD.search(answer)
    if match is None:
        raise ValueError("GSM8K answer lacks a supported terminal #### numeric answer")
    return parse_numeric(match.group("value"))


def fraction_to_string(value: Fraction | None) -> str | None:
    if value is None:
        return None
    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator}/{value.denominator}"


def score_completion(completion: str, reference: str | Fraction) -> dict[str, Any]:
    gold = parse_numeric(reference) if isinstance(reference, str) else reference
    parsed = parse_final_answer(completion)
    correct = parsed.format_valid and parsed.value == gold
    return {
        "reward": int(correct),
        "correct": bool(correct),
        "format_valid": parsed.format_valid,
        "parse_status": parsed.status,
        "parsed_answer": fraction_to_string(parsed.value),
        "reference_answer": fraction_to_string(gold),
    }

