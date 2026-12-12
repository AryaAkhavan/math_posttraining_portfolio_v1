#!/usr/bin/env python3
"""Run deterministic baseline evaluation or sampled reward-signal analysis."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import time
from typing import Any

from math_posttraining.answers import score_completion
from math_posttraining.io import read_json, read_jsonl, write_json, write_jsonl
from math_posttraining.prompts import prompt_messages
from math_posttraining.reporting import prediction_by_id
from math_posttraining.runtime import should_stop_before_next_unit


def synchronize(torch) -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def completion_token_span(token_ids: list[int], eos_token_id: int | None) -> tuple[int, bool]:
    """Return the unpadded response length and whether generation reached EOS.

    ``generate`` right-pads multiple returned sequences to one tensor width.
    With Qwen the pad and EOS IDs are equal, so the first EOS is the actual
    sequence boundary and any later copies are padding.
    """

    if eos_token_id is not None:
        try:
            return token_ids.index(eos_token_id) + 1, True
        except ValueError:
            pass
    return len(token_ids), False


def summarize(rows: list[dict[str, Any]], mode: str, elapsed: float) -> dict[str, Any]:
    completions = [row for row in rows if row.get("technical_failure") is None]
    failures = [row for row in rows if row.get("technical_failure") is not None]
    total = len(rows)
    generated_tokens = sum(int(row.get("generated_tokens", 0)) for row in completions)
    summary: dict[str, Any] = {
        "mode": mode,
        "completion_records": total,
        "successful_completion_records": len(completions),
        "technical_failure_records": len(failures),
        "technical_failure_rate": len(failures) / total if total else None,
        "final_answer_correct": sum(bool(row["correct"]) for row in completions),
        "final_answer_correctness_rate": (
            sum(bool(row["correct"]) for row in completions) / len(completions)
            if completions
            else None
        ),
        "format_valid": sum(bool(row["format_valid"]) for row in completions),
        "format_validity_rate": (
            sum(bool(row["format_valid"]) for row in completions) / len(completions)
            if completions
            else None
        ),
        "truncated": sum(bool(row["truncated"]) for row in completions),
        "truncation_rate": (
            sum(bool(row["truncated"]) for row in completions) / len(completions)
            if completions
            else None
        ),
        "generated_tokens": generated_tokens,
        "generation_elapsed_seconds": elapsed,
        "generated_tokens_per_second": generated_tokens / elapsed if elapsed else None,
    }
    if mode == "signal":
        groups: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            groups.setdefault(row["id"], []).append(row)
        all_correct = all_incorrect = mixed = technical = 0
        for group in groups.values():
            if any(row.get("technical_failure") is not None for row in group):
                technical += 1
                continue
            rewards = {int(row["reward"]) for row in group}
            if rewards == {1}:
                all_correct += 1
            elif rewards == {0}:
                all_incorrect += 1
            else:
                mixed += 1
        valid_groups = len(groups) - technical
        summary.update(
            {
                "prompt_groups": len(groups),
                "technical_failure_groups": technical,
                "mixed_reward_groups": mixed,
                "all_correct_groups": all_correct,
                "all_incorrect_groups": all_incorrect,
                "mixed_reward_group_fraction": mixed / valid_groups if valid_groups else None,
                "all_correct_group_fraction": all_correct / valid_groups if valid_groups else None,
                "all_incorrect_group_fraction": all_incorrect / valid_groups if valid_groups else None,
            }
        )
    return summary


def write_incomplete_evaluation(
    *,
    output_dir: Path,
    rows: list[dict[str, Any]],
    fixed_ids: list[str],
    reason: str,
) -> None:
    """Preserve partial predictions without creating a complete summary."""

    write_jsonl(output_dir / "predictions.jsonl", rows)
    completed_ids = {
        str(row["id"])
        for row in rows
        if row.get("technical_failure") is None and row.get("completion_index") == 0
    }
    write_json(
        output_dir / "INCOMPLETE.json",
        {
            "status": "INCOMPLETE",
            "reason": reason,
            "expected_examples": len(fixed_ids),
            "completed_example_ids": len(completed_ids),
            "prediction_records": len(rows),
            "missing_ids": [
                example_id for example_id in fixed_ids if example_id not in completed_ids
            ],
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["baseline", "signal"], required=True)
    parser.add_argument("--config", default="configs/stage1.json")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--allocation-end-epoch", type=float)
    parser.add_argument(
        "--ids-file",
        help="Fixed IDs to evaluate; defaults to the Stage 1 ID file for the mode",
    )
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    config = read_json(args.config)
    eval_config = config["evaluation"]
    model_config = config["model"]
    if args.mode == "baseline":
        source_path = Path(args.data_dir) / "validation.jsonl"
        id_path = Path(args.ids_file) if args.ids_file else Path(args.data_dir) / "baseline_validation_ids.json"
        num_completions = 1
        seed = eval_config["baseline_seed"]
        generation_settings = {
            "do_sample": False,
            "max_new_tokens": eval_config["completion_max_tokens"],
        }
    else:
        source_path = Path(args.data_dir) / "train.jsonl"
        id_path = Path(args.ids_file) if args.ids_file else Path(args.data_dir) / "reward_signal_train_ids.json"
        num_completions = eval_config["signal_num_completions"]
        seed = eval_config["signal_seed"]
        generation_settings = {
            "do_sample": True,
            "temperature": eval_config["signal_temperature"],
            "top_p": eval_config["signal_top_p"],
            "max_new_tokens": eval_config["completion_max_tokens"],
        }

    fixed_ids = read_json(id_path)
    by_id = {row["id"]: row for row in read_jsonl(source_path)}
    if set(fixed_ids) - set(by_id):
        raise ValueError("fixed ID file references missing examples")
    examples = [by_id[example_id] for example_id in fixed_ids]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stale = [
        path.name
        for path in [
            output_dir / "summary.json",
            output_dir / "INCOMPLETE.json",
            output_dir / "predictions.jsonl",
        ]
        if path.exists()
    ]
    if stale:
        raise FileExistsError(
            f"evaluation output already exists in {output_dir}: {stale}"
        )

    if not torch.cuda.is_available():
        raise RuntimeError("evaluation is GPU-only; submit through Slurm")
    set_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model_load_started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(
        model_config["id"], revision=model_config["tokenizer_revision"], use_fast=True
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_config["id"],
        revision=model_config["revision"],
        dtype=dtype,
        attn_implementation="sdpa",
    ).cuda()
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False)
    synchronize(torch)
    model_load_elapsed = time.perf_counter() - model_load_started
    model.eval()

    rows: list[dict[str, Any]] = []
    generation_elapsed = 0.0
    example_durations: list[float] = []
    with torch.inference_mode():
        for example in examples:
            if args.allocation_end_epoch is not None and should_stop_before_next_unit(
                now_epoch=time.time(),
                deadline_epoch=args.allocation_end_epoch,
                save_reserve_seconds=float(eval_config["save_reserve_seconds"]),
                fallback_next_unit_seconds=float(
                    eval_config["deadline_next_example_seconds"]
                ),
                observed_unit_seconds=example_durations,
            ):
                reason = "scheduler deadline guard stopped before all fixed IDs"
                write_incomplete_evaluation(
                    output_dir=output_dir,
                    rows=rows,
                    fixed_ids=fixed_ids,
                    reason=reason,
                )
                raise RuntimeError(reason)
            prompt = tokenizer.apply_chat_template(
                prompt_messages(example["question"]),
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            prompt_tokens = inputs["input_ids"].shape[1]
            try:
                synchronize(torch)
                started = time.perf_counter()
                outputs = model.generate(
                    **inputs,
                    **generation_settings,
                    num_return_sequences=num_completions,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
                synchronize(torch)
                duration = time.perf_counter() - started
                example_durations.append(duration)
                generation_elapsed += duration
                for completion_index, output in enumerate(outputs):
                    padded_generated = output[prompt_tokens:]
                    generated_tokens, ended_with_eos = completion_token_span(
                        padded_generated.tolist(), tokenizer.eos_token_id
                    )
                    generated = padded_generated[:generated_tokens]
                    text = tokenizer.decode(generated, skip_special_tokens=True)
                    scored = score_completion(text, example["gold_answer"])
                    rows.append(
                        {
                            "id": example["id"],
                            "source_index": example["source_index"],
                            "completion_index": completion_index,
                            "prompt_tokens": prompt_tokens,
                            "generated_tokens": generated_tokens,
                            "generation_seconds": duration / num_completions,
                            "truncated": generated_tokens >= generation_settings["max_new_tokens"]
                            and not ended_with_eos,
                            "finish_reason": "eos" if ended_with_eos else "length_or_other",
                            "completion": text,
                            "technical_failure": None,
                            **scored,
                        }
                    )
            except Exception as exc:  # Preserve model failures distinctly and then fail the job.
                rows.append(
                    {
                        "id": example["id"],
                        "source_index": example["source_index"],
                        "completion_index": None,
                        "technical_failure": f"{type(exc).__name__}: {exc}",
                    }
                )
                write_incomplete_evaluation(
                    output_dir=output_dir,
                    rows=rows,
                    fixed_ids=fixed_ids,
                    reason=f"technical failure: {type(exc).__name__}: {exc}",
                )
                raise
            write_jsonl(output_dir / "predictions.jsonl", rows)

    summary = summarize(rows, args.mode, generation_elapsed)
    if args.mode == "baseline":
        prediction_by_id(rows, fixed_ids)
    summary.update(
        {
            "status": "COMPLETE",
            "example_count": len(examples),
            "seed": seed,
            "generation_settings": generation_settings,
            "model_id": model_config["id"],
            "requested_model_revision": model_config["revision"],
            "resolved_model_revision": getattr(model.config, "_commit_hash", None),
            "requested_tokenizer_revision": model_config["tokenizer_revision"],
            "resolved_tokenizer_revision": tokenizer.init_kwargs.get("_commit_hash"),
            "adapter": args.adapter,
            "allocation_end_epoch": args.allocation_end_epoch,
            "dtype": str(dtype),
            "model_and_adapter_load_seconds": model_load_elapsed,
            "peak_allocated_gpu_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_gpu_bytes": torch.cuda.max_memory_reserved(),
        }
    )
    for value in summary.values():
        if isinstance(value, float) and not math.isfinite(value):
            raise FloatingPointError("summary contains a non-finite value")
    write_json(output_dir / "summary.json", summary)


if __name__ == "__main__":
    main()
