#!/usr/bin/env python3
"""Run the bounded TRL GRPO smoke test from the saved SFT smoke adapter."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import time
from typing import Any

from math_posttraining.grpo_reference import assert_reference_matches_trainer_config
from math_posttraining.io import read_json, read_jsonl, write_json, write_jsonl
from math_posttraining.rewards import completion_text, exact_answer_reward
from math_posttraining.runtime import effective_deadline_epoch, training_completion_status
from math_posttraining.training_audit import (
    FiniteTrainingCallback,
    adapter_digest,
    assert_adapter_digest,
    frozen_parameter_probe,
    stop_before_deadline_callback,
    summarize_update_timings,
    trainable_parameter_summary,
)


def order_smoke_rows_by_reward_variation(
    rows: list[dict[str, Any]],
    signal_records: list[dict[str, Any]],
    group_size: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Put observed mixed-reward TRAIN prompts first for the smoke test only.

    The Stage 1 GRPO run must exercise a non-zero policy gradient. The separate
    fixed reward-signal evaluation provides training-prompt evidence for that
    gate. This ordering is recorded and is never used by the main comparison,
    which retains its fixed prompt order.
    """

    grouped: dict[str, list[int]] = {}
    signal_id_order: list[str] = []
    for record in signal_records:
        example_id = str(record["id"])
        if example_id not in grouped:
            grouped[example_id] = []
            signal_id_order.append(example_id)
        grouped[example_id].append(int(record["reward"]))
    incomplete = {
        example_id: len(rewards)
        for example_id, rewards in grouped.items()
        if len(rewards) != group_size
    }
    if incomplete:
        raise ValueError(f"reward-signal groups have unexpected sizes: {incomplete}")

    mixed_ids = [example_id for example_id in signal_id_order if len(set(grouped[example_id])) > 1]
    if not mixed_ids:
        raise ValueError("reward-signal evaluation found no mixed training-prompt groups")
    row_by_id = {str(row["example_id"]): row for row in rows}
    missing = [example_id for example_id in signal_id_order if example_id not in row_by_id]
    if missing:
        raise ValueError(f"reward-signal IDs are absent from GRPO data: {missing}")

    mixed_id_set = set(mixed_ids)
    preferred_ids = mixed_ids + [
        example_id for example_id in signal_id_order if example_id not in mixed_id_set
    ]
    preferred_set = set(preferred_ids)
    ordered = [row_by_id[example_id] for example_id in preferred_ids]
    ordered.extend(row for row in rows if str(row["example_id"]) not in preferred_set)
    return ordered, {
        "policy": "observed mixed-reward training prompts first; Stage 1 smoke test only",
        "signal_prompt_groups": len(grouped),
        "observed_mixed_group_ids": mixed_ids,
        "first_training_ids": [str(row["example_id"]) for row in ordered[: len(mixed_ids)]],
    }


def validate_prompt_lengths(rows, tokenizer, maximum_prompt_length: int) -> dict[str, int]:
    """Check every training prompt before TRL starts generating.

    TRL 1.20 has no ``max_prompt_length`` argument. We therefore reject an
    overlong Stage 1 prompt explicitly instead of silently truncating it.
    """

    lengths = []
    for row in rows:
        tokenized = tokenizer.apply_chat_template(
            row["prompt"],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
        )
        if "input_ids" not in tokenized:
            raise ValueError("chat template tokenization did not return input IDs")
        token_ids = tokenized["input_ids"]
        lengths.append(len(token_ids))
    if max(lengths) > maximum_prompt_length:
        raise ValueError(
            f"longest prompt has {max(lengths)} tokens, above cap {maximum_prompt_length}"
        )
    return {"minimum": min(lengths), "maximum": max(lengths), "total": sum(lengths)}


def build_audited_reward(output_path: Path, group_size: int):
    """Wrap the production binary reward and preserve alignment evidence."""

    records: list[dict[str, Any]] = []

    def audited_exact_answer_reward(
        completions, answer, example_id, **kwargs
    ) -> list[float]:
        if not (len(completions) == len(answer) == len(example_id)):
            raise ValueError("completions, references, and example IDs are misaligned")
        if len(completions) % group_size:
            raise ValueError("reward batch does not contain whole completion groups")
        for group_start in range(0, len(completions), group_size):
            group_ids = example_id[group_start : group_start + group_size]
            if len(set(group_ids)) != 1:
                raise ValueError(f"completion group crosses prompts: {group_ids}")

        rewards = exact_answer_reward(completions, answer)
        call_index = len({record["call_index"] for record in records})
        for index, (completion, reference, current_id, reward) in enumerate(
            zip(completions, answer, example_id, rewards, strict=True)
        ):
            records.append(
                {
                    "call_index": call_index,
                    "position_in_call": index,
                    "example_id": current_id,
                    "completion": completion_text(completion),
                    "reference_answer": reference,
                    "reward": reward,
                }
            )
        write_jsonl(output_path, records)
        return rewards

    audited_exact_answer_reward.__name__ = "exact_answer_reward"
    return audited_exact_answer_reward, records


def audit_production_tensors(inputs: dict[str, Any]) -> dict[str, Any]:
    """Validate tensors handed to TRL's production loss.

    ``completion_mask`` has shape ``(B, T)`` and is one only for real response
    tokens. ``advantages`` has shape ``(B,)`` and is broadcast over those
    response tokens by TRL. This function observes without changing either.
    """

    import torch

    required = ["completion_ids", "completion_mask", "advantages", "num_items_in_batch"]
    missing = [key for key in required if key not in inputs]
    if missing:
        raise AssertionError(f"TRL production loss input is missing {missing}")
    completion_ids = inputs["completion_ids"]
    completion_mask = inputs["completion_mask"]
    advantages = inputs["advantages"]
    if completion_ids.ndim != 2 or completion_mask.shape != completion_ids.shape:
        raise AssertionError("completion IDs and mask must both have shape (B, T)")
    if advantages.shape != (completion_ids.shape[0],):
        raise AssertionError("advantages must have shape (B,)")
    if not torch.all((completion_mask == 0) | (completion_mask == 1)):
        raise AssertionError("completion mask must be binary")
    if not torch.isfinite(advantages).all():
        raise FloatingPointError("TRL produced non-finite advantages")
    active_tokens = int(completion_mask.sum().item())
    if active_tokens == 0:
        raise AssertionError("production batch has no active completion tokens")
    num_items = float(inputs["num_items_in_batch"].item())
    if not math.isfinite(num_items) or num_items <= 0:
        raise FloatingPointError("TRL produced an invalid DAPO token normalizer")
    return {
        "batch_size": completion_ids.shape[0],
        "padded_completion_length": completion_ids.shape[1],
        "active_completion_tokens": active_tokens,
        "num_items_in_batch": num_items,
        "advantages_finite": True,
        "advantage_min": float(advantages.min().item()),
        "advantage_max": float(advantages.max().item()),
        "old_log_probabilities_materialized": "old_per_token_logps" in inputs,
    }


def reward_group_summary(records: list[dict[str, Any]], group_size: int) -> dict[str, Any]:
    groups = []
    for start in range(0, len(records), group_size):
        group = records[start : start + group_size]
        if len(group) != group_size:
            raise AssertionError("partial reward group in audit")
        rewards = [int(record["reward"]) for record in group]
        groups.append(rewards)
    mixed = sum(len(set(group)) > 1 for group in groups)
    all_correct = sum(set(group) == {1} for group in groups)
    all_incorrect = sum(set(group) == {0} for group in groups)
    return {
        "groups": len(groups),
        "mixed_reward_groups": mixed,
        "all_correct_groups": all_correct,
        "all_incorrect_groups": all_incorrect,
        "mixed_reward_group_fraction": mixed / len(groups) if groups else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/stage1.json")
    parser.add_argument("--data", default="data/grpo_train.jsonl")
    parser.add_argument("--sft-adapter", required=True)
    parser.add_argument("--output-dir", default="checkpoints/grpo_smoke")
    parser.add_argument("--signal-predictions")
    parser.add_argument("--allocation-start-epoch", type=float)
    parser.add_argument("--allocation-end-epoch", type=float)
    args = parser.parse_args()

    if (args.allocation_start_epoch is None) != (args.allocation_end_epoch is None):
        raise ValueError("allocation start and end must be supplied together")

    import torch
    from datasets import Dataset
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from trl import GRPOConfig, GRPOTrainer

    if not torch.cuda.is_available():
        raise RuntimeError("GRPO smoke training is GPU-only; submit through Slurm")
    config = read_json(args.config)
    grpo = config["grpo"]
    model_config = config["model"]
    assert_reference_matches_trainer_config(grpo)
    set_seed(grpo["seed"])
    torch.cuda.reset_peak_memory_stats()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    rows = read_jsonl(args.data)
    smoke_selection = {"policy": "fixed dataset order", "observed_mixed_group_ids": []}
    if args.signal_predictions:
        rows, smoke_selection = order_smoke_rows_by_reward_variation(
            rows,
            read_jsonl(args.signal_predictions),
            grpo["num_generations"],
        )
    rows = rows[: grpo["train_examples"]]
    smoke_selection["selected_training_ids"] = [str(row["example_id"]) for row in rows]
    model_load_started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(
        model_config["id"], revision=model_config["tokenizer_revision"], use_fast=True
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    prompt_lengths = validate_prompt_lengths(rows, tokenizer, grpo["max_prompt_length"])
    dataset = Dataset.from_list(rows)

    base_model = AutoModelForCausalLM.from_pretrained(
        model_config["id"],
        revision=model_config["revision"],
        dtype=dtype,
        attn_implementation="sdpa",
    )
    base_model.config.use_cache = False
    model = PeftModel.from_pretrained(
        base_model, args.sft_adapter, is_trainable=True, autocast_adapter_dtype=True
    )
    torch.cuda.synchronize()
    model_load_elapsed = time.perf_counter() - model_load_started
    source_adapter_digest = adapter_digest(model)
    expected_source_digest = config.get("shared_sft_adapter", {}).get(
        "expected_digest"
    )
    assert_adapter_digest(
        actual_digest=source_adapter_digest,
        expected_digest=expected_source_digest,
        artifact_name="GRPO source adapter",
    )
    if any(parameter.requires_grad for name, parameter in model.named_parameters() if "lora_" not in name):
        raise AssertionError("a frozen base parameter became trainable")
    parameter_summary = trainable_parameter_summary(model)
    if not parameter_summary["trainable_parameters"]:
        raise AssertionError("the loaded SFT adapter is not trainable")
    frozen_name, frozen_before = frozen_parameter_probe(model)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    reward_function, reward_records = build_audited_reward(
        output_dir / "reward_alignment.jsonl", grpo["num_generations"]
    )
    finite_callback = FiniteTrainingCallback.build(output_dir / "finite_training_audit.json")
    deadline_callback = None
    effective_deadline = None
    callbacks = [finite_callback]
    if args.allocation_start_epoch is not None:
        effective_deadline = effective_deadline_epoch(
            allocation_start_epoch=args.allocation_start_epoch,
            allocation_end_epoch=args.allocation_end_epoch,
        )
        deadline_callback = stop_before_deadline_callback(
            deadline_epoch=effective_deadline,
            save_reserve_seconds=float(grpo["save_reserve_seconds"]),
            fallback_next_update_seconds=float(
                grpo["deadline_next_update_seconds"]
            ),
        )
        callbacks.append(deadline_callback)
    production_tensor_audits: list[dict[str, Any]] = []

    # A narrow subclass is used only to observe the exact tensors handed to
    # TRL 1.20's production loss. The loss itself remains entirely TRL's.
    class AuditedGRPOTrainer(GRPOTrainer):
        def _compute_loss(self, current_model, inputs):
            production_tensor_audits.append(audit_production_tensors(inputs))
            write_json(output_dir / "production_tensor_audit.json", production_tensor_audits)
            return super()._compute_loss(current_model, inputs)

    training_args = GRPOConfig(
        output_dir=str(output_dir),
        max_steps=grpo["max_steps"],
        per_device_train_batch_size=grpo["per_device_train_batch_size"],
        gradient_accumulation_steps=grpo["gradient_accumulation_steps"],
        learning_rate=grpo["learning_rate"],
        num_generations=grpo["num_generations"],
        max_completion_length=grpo["max_completion_length"],
        temperature=grpo["temperature"],
        top_p=grpo["top_p"],
        beta=grpo["beta"],
        num_iterations=grpo["num_iterations"],
        epsilon=grpo["epsilon"],
        importance_sampling_level=grpo["importance_sampling_level"],
        scale_rewards=grpo["scale_rewards"],
        multi_objective_aggregation=grpo["multi_objective_aggregation"],
        loss_type=grpo["loss_type"],
        mask_truncated_completions=grpo["mask_truncated_completions"],
        use_vllm=False,
        bf16=dtype == torch.bfloat16,
        fp16=dtype == torch.float16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=1,
        logging_first_step=True,
        log_completions=True,
        save_strategy="steps",
        save_steps=grpo.get("checkpoint_steps", grpo["max_steps"]),
        save_total_limit=4,
        report_to="none",
        seed=grpo["seed"],
        data_seed=grpo["seed"],
        shuffle_dataset=False,
        optim="adamw_torch",
    )
    trainer = AuditedGRPOTrainer(
        model=model,
        reward_funcs=reward_function,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        callbacks=callbacks,
    )

    started = time.perf_counter()
    train_output = trainer.train()
    elapsed = time.perf_counter() - started
    completion_status = training_completion_status(
        completed_updates=trainer.state.global_step,
        configured_updates=grpo["max_steps"],
        deadline_triggered=(
            deadline_callback.deadline_triggered if deadline_callback else False
        ),
    )
    complete = completion_status == "COMPLETE"
    if not production_tensor_audits:
        raise AssertionError("production loss tensor audit never ran")

    group_summary = reward_group_summary(reward_records, grpo["num_generations"])
    begin_events = [event for event in finite_callback.events if event["event"] == "train_begin"]
    end_events = [event for event in finite_callback.events if event["event"] == "train_end"]
    adapter_changed = begin_events[0]["adapter_digest"] != end_events[0]["adapter_digest"]
    if group_summary["mixed_reward_groups"] and not adapter_changed:
        raise AssertionError("mixed rewards produced no adapter parameter update")

    frozen_after = dict(model.named_parameters())[frozen_name].detach().reshape(-1)[: frozen_before.numel()].float().cpu()
    if not torch.equal(frozen_before, frozen_after):
        raise AssertionError(f"frozen base probe changed: {frozen_name}")
    artifact_path = (
        output_dir / "final_adapter"
        if complete
        else output_dir / f"incomplete_adapter_step_{trainer.state.global_step}"
    )
    trainer.save_model(str(artifact_path))
    trainer.save_state()
    recovery_checkpoint = output_dir / f"checkpoint-{trainer.state.global_step}"
    recovery_state_files = [
        "optimizer.pt",
        "scheduler.pt",
        "trainer_state.json",
        "rng_state.pth",
    ]
    recovery_state_complete = all(
        (recovery_checkpoint / name).is_file() for name in recovery_state_files
    )

    metrics = dict(train_output.metrics)
    if any(isinstance(value, float) and not math.isfinite(value) for value in metrics.values()):
        raise FloatingPointError("GRPO training returned a non-finite metric")
    summary = {
            "status": completion_status,
            "artifact_label": grpo.get("artifact_label", "GRPO_SMOKE_TEST_ONLY"),
            "source_sft_adapter": args.sft_adapter,
            "source_sft_adapter_digest": source_adapter_digest,
            "sft_adapter_loaded_once_and_trainable": True,
            "global_step": trainer.state.global_step,
            "parameter_summary": parameter_summary,
            "adapter_changed": adapter_changed,
            "frozen_base_probe_name": frozen_name,
            "frozen_base_probe_unchanged": True,
            "prompt_token_lengths": prompt_lengths,
            "smoke_prompt_selection": smoke_selection,
            "reward_groups": group_summary,
            "production_tensor_audits": production_tensor_audits,
            "objective": {
                "loss_type": grpo["loss_type"],
                "loss_aggregation": "sum active token losses / active tokens in generation batch",
                "scale_rewards": grpo["scale_rewards"],
                "importance_sampling_level": grpo["importance_sampling_level"],
                "num_iterations": grpo["num_iterations"],
                "epsilon": grpo["epsilon"],
                "beta": grpo["beta"],
                "kl_penalty": "none; beta is zero and no reference policy is loaded",
            },
            "generation": {
                "num_generations": grpo["num_generations"],
                "max_completion_length": grpo["max_completion_length"],
                "temperature": grpo["temperature"],
                "top_p": grpo["top_p"],
            },
            "training_elapsed_seconds": elapsed,
            "allocation_start_epoch": args.allocation_start_epoch,
            "allocation_end_epoch": args.allocation_end_epoch,
            "effective_deadline_epoch": effective_deadline,
            "deadline_triggered": (
                deadline_callback.deadline_triggered if deadline_callback else False
            ),
            "checkpoint_steps": grpo.get("checkpoint_steps", grpo["max_steps"]),
            "save_reserve_seconds": grpo.get("save_reserve_seconds"),
            "fallback_next_update_seconds": grpo.get(
                "deadline_next_update_seconds"
            ),
            "recovery_checkpoint": str(recovery_checkpoint),
            "recovery_state_complete": recovery_state_complete,
            "model_and_adapter_load_seconds": model_load_elapsed,
            "optimizer_update_timings": summarize_update_timings(finite_callback.events),
            "metrics": metrics,
            "peak_allocated_gpu_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_gpu_bytes": torch.cuda.max_memory_reserved(),
            "adapter_artifact": str(artifact_path),
        }
    write_json(output_dir / "summary.json", summary)
    if not complete:
        write_json(
            output_dir / "INCOMPLETE.json",
            {
                "reason": "scheduler deadline guard stopped before 256 updates",
                "completed_updates": trainer.state.global_step,
                "configured_updates": grpo["max_steps"],
                "adapter_artifact": str(artifact_path),
                "recovery_checkpoint": str(recovery_checkpoint),
                "recovery_state_complete": recovery_state_complete,
            },
        )
        if not recovery_state_complete:
            raise RuntimeError(
                "GRPO is incomplete and its recoverable Trainer checkpoint is missing state"
            )
        raise RuntimeError(
            f"GRPO incomplete: {trainer.state.global_step}/{grpo['max_steps']} updates"
        )


if __name__ == "__main__":
    main()
