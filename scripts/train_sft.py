#!/usr/bin/env python3
"""Run a bounded completion-only LoRA SFT branch."""

from __future__ import annotations

import argparse
import gc
import math
from pathlib import Path
import time

from math_posttraining.diagnosis import reconcile_examples_consumed
from math_posttraining.io import read_json, read_jsonl, write_json
from math_posttraining.runtime import effective_deadline_epoch
from math_posttraining.training_audit import (
    FiniteTrainingCallback,
    adapter_digest,
    assert_adapter_digest,
    audit_completion_only_sequence,
    frozen_parameter_probe,
    stop_before_deadline_callback,
    stop_after_step_callback,
    summarize_update_timings,
    trainable_parameter_summary,
)


def sft_completion_status(
    *,
    final_step: int,
    configured_max_steps: int,
    time_limited: bool,
    deadline_triggered: bool,
    stopped_for_resume_test: bool,
) -> str:
    """Distinguish a compute-matched stop from an exhausted step ceiling."""

    if time_limited:
        return "COMPLETE" if deadline_triggered else "INCOMPLETE"
    if stopped_for_resume_test:
        return "INTERRUPTED_FOR_RESUME_TEST"
    return "COMPLETE" if final_step == configured_max_steps else "INCOMPLETE"


def main() -> None:
    script_started = time.perf_counter()
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/stage1.json")
    parser.add_argument("--data", default="data/sft_train.jsonl")
    parser.add_argument("--output-dir", default="checkpoints/sft_smoke")
    parser.add_argument("--resume-from-checkpoint")
    parser.add_argument("--stop-after-step", type=int)
    parser.add_argument("--source-adapter")
    parser.add_argument("--allocation-start-epoch", type=float)
    parser.add_argument("--allocation-end-epoch", type=float)
    parser.add_argument("--target-allocation-seconds", type=float)
    parser.add_argument("--save-reserve-seconds", type=float)
    parser.add_argument("--verify-reload", action="store_true")
    args = parser.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from trl import SFTConfig, SFTTrainer

    if not torch.cuda.is_available():
        raise RuntimeError("SFT training is GPU-only; submit through Slurm")
    config = read_json(args.config)
    sft = config["sft"]
    lr_scheduler_type = sft.get("lr_scheduler_type", "linear")
    warmup_steps = int(sft.get("warmup_steps", 0))
    lora = config["lora"]
    model_config = config["model"]
    set_seed(sft["seed"])
    torch.cuda.reset_peak_memory_stats()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    raw_rows = read_jsonl(args.data)[: sft["train_examples"]]
    examples_per_update = (
        sft["per_device_train_batch_size"] * sft["gradient_accumulation_steps"]
    )
    planned_examples_consumed = examples_per_update * sft["max_steps"]
    if sft.get("require_exact_one_epoch") and planned_examples_consumed != len(raw_rows):
        raise ValueError(
            "exact-one-epoch SFT requires train rows == batch size * "
            f"accumulation * updates, got {len(raw_rows)} != {planned_examples_consumed}"
        )
    dataset = Dataset.from_list(raw_rows)
    synchronize_started = time.perf_counter()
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
    )
    model.config.use_cache = False
    if args.source_adapter:
        model = PeftModel.from_pretrained(
            model, args.source_adapter, is_trainable=True, autocast_adapter_dtype=True
        )
    else:
        model = get_peft_model(
            model,
            LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=lora["rank"],
                lora_alpha=lora["alpha"],
                lora_dropout=lora["dropout"],
                target_modules=lora["target_modules"],
                bias="none",
            ),
        )
    torch.cuda.synchronize()
    model_load_elapsed = time.perf_counter() - synchronize_started
    if any(
        parameter.requires_grad
        for name, parameter in model.named_parameters()
        if "lora_" not in name
    ):
        raise AssertionError("a non-adapter base parameter is trainable")
    parameter_summary = trainable_parameter_summary(model)
    if not parameter_summary["trainable_parameters"]:
        raise AssertionError("LoRA has no trainable parameters")
    frozen_name, frozen_before = frozen_parameter_probe(model)
    source_adapter_digest = adapter_digest(model)
    expected_source_digest = sft.get("expected_source_adapter_digest")
    assert_adapter_digest(
        actual_digest=source_adapter_digest,
        expected_digest=expected_source_digest,
        artifact_name="continued-SFT source adapter",
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    finite_callback = FiniteTrainingCallback.build(output_dir / "finite_training_audit.json")
    callbacks = [finite_callback]
    deadline_callback = None
    if args.stop_after_step is not None:
        if not 0 < args.stop_after_step < sft["max_steps"]:
            raise ValueError("stop-after-step must be inside the configured training run")
        callbacks.append(stop_after_step_callback(args.stop_after_step))
    deadline_values = [
        args.allocation_start_epoch,
        args.allocation_end_epoch,
        args.target_allocation_seconds,
    ]
    if any(value is not None for value in deadline_values) and not all(
        value is not None for value in deadline_values
    ):
        raise ValueError(
            "allocation start, allocation end, and target seconds must be supplied together"
        )
    effective_deadline = None
    if args.allocation_start_epoch is not None:
        reserve = (
            args.save_reserve_seconds
            if args.save_reserve_seconds is not None
            else float(sft["save_reserve_seconds"])
        )
        effective_deadline = effective_deadline_epoch(
            allocation_start_epoch=args.allocation_start_epoch,
            allocation_end_epoch=args.allocation_end_epoch,
            target_allocation_seconds=args.target_allocation_seconds,
        )
        deadline_callback = stop_before_deadline_callback(
            deadline_epoch=effective_deadline,
            save_reserve_seconds=reserve,
            fallback_next_update_seconds=float(
                sft["deadline_next_update_seconds"]
            ),
        )
        callbacks.append(deadline_callback)

    training_args = SFTConfig(
        output_dir=str(output_dir),
        max_steps=sft["max_steps"],
        per_device_train_batch_size=sft["per_device_train_batch_size"],
        gradient_accumulation_steps=sft["gradient_accumulation_steps"],
        learning_rate=sft["learning_rate"],
        lr_scheduler_type=lr_scheduler_type,
        warmup_steps=warmup_steps,
        max_length=sft["max_length"],
        completion_only_loss=True,
        bf16=dtype == torch.bfloat16,
        fp16=dtype == torch.float16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=1,
        logging_first_step=True,
        save_strategy="steps",
        save_steps=sft.get(
            "save_steps", sft.get("resume_checkpoint_step", sft["max_steps"])
        ),
        save_total_limit=4,
        report_to="none",
        seed=sft["seed"],
        data_seed=sft["seed"],
        shuffle_dataset=False,
        include_num_input_tokens_seen=True,
        optim="adamw_torch",
    )
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        callbacks=callbacks,
    )

    # Inspect the production TRL-prepared sample and collator, not just the
    # educational masking helper.
    prepared_examples = [trainer.train_dataset[0]]
    first_length = len(prepared_examples[0]["input_ids"])
    second = next(
        example
        for example in trainer.train_dataset
        if len(example["input_ids"]) != first_length
    )
    prepared_examples.append(second)
    prepared = prepared_examples[0]
    if "labels" not in prepared:
        raise AssertionError("TRL did not retain completion-only labels")
    mask_audit = audit_completion_only_sequence(
        torch.as_tensor(prepared["input_ids"]),
        torch.as_tensor(prepared["labels"]),
    )

    # Collate unequal lengths so this is a real padding check. The attention
    # mask, rather than any assumption about special-token IDs, identifies
    # padding positions whose labels must be ignored.
    collated = trainer.data_collator(prepared_examples)
    if "attention_mask" not in collated:
        raise AssertionError("TRL's SFT collator did not return an attention mask")
    padding = collated["attention_mask"] == 0
    if not torch.any(padding):
        raise AssertionError("unequal examples did not produce collator padding")
    if torch.any(collated["labels"][padding] != -100):
        raise AssertionError("padding tokens are not masked from SFT loss")
    for row_index, example in enumerate(prepared_examples):
        active = collated["attention_mask"][row_index].bool()
        expected_labels = torch.as_tensor(
            example["labels"], device=collated["labels"].device
        )
        if not torch.equal(collated["labels"][row_index][active], expected_labels):
            raise AssertionError("collation changed a non-padding SFT label")
    mask_audit["collated_padding_tokens"] = int(padding.sum().item())

    resume_audit = None
    if args.resume_from_checkpoint:
        checkpoint = Path(args.resume_from_checkpoint)
        required = ["optimizer.pt", "scheduler.pt", "trainer_state.json"]
        missing = [name for name in required if not (checkpoint / name).exists()]
        if missing:
            raise FileNotFoundError(f"resume checkpoint misses state: {missing}")
        checkpoint_state = read_json(checkpoint / "trainer_state.json")
        resume_audit = {
            "path": str(checkpoint),
            "checkpoint_global_step": checkpoint_state["global_step"],
            "optimizer_state_present": True,
            "scheduler_state_present": True,
        }

    started = time.perf_counter()
    train_output = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    elapsed = time.perf_counter() - started
    final_step = trainer.state.global_step
    time_limited = deadline_callback is not None
    if time_limited:
        if not 0 < final_step <= sft["max_steps"]:
            raise AssertionError("wall-clock-limited SFT completed no valid optimizer updates")
    else:
        expected_step = args.stop_after_step or sft["max_steps"]
        if final_step != expected_step:
            raise AssertionError(f"expected global step {expected_step}, got {final_step}")
    if resume_audit and final_step <= resume_audit["checkpoint_global_step"]:
        raise AssertionError("resumed run did not advance past checkpoint global step")
    completion_status = sft_completion_status(
        final_step=final_step,
        configured_max_steps=sft["max_steps"],
        time_limited=time_limited,
        deadline_triggered=(
            deadline_callback.deadline_triggered if deadline_callback else False
        ),
        stopped_for_resume_test=args.stop_after_step is not None,
    )

    begin_events = [event for event in finite_callback.events if event["event"] == "train_begin"]
    end_events = [event for event in finite_callback.events if event["event"] == "train_end"]
    if len(begin_events) != 1 or len(end_events) != 1:
        raise AssertionError("training callback did not observe one begin/end pair")
    if begin_events[0]["adapter_digest"] == end_events[0]["adapter_digest"]:
        raise AssertionError("adapter parameters did not change")

    frozen_after = (
        dict(model.named_parameters())[frozen_name]
        .detach()
        .reshape(-1)[: frozen_before.numel()]
        .float()
        .cpu()
    )
    if not torch.equal(frozen_before, frozen_after):
        raise AssertionError(f"frozen base probe changed: {frozen_name}")

    artifact_name = (
        "final_adapter"
        if completion_status == "COMPLETE"
        else f"adapter_step_{final_step}"
    )
    adapter_path = output_dir / artifact_name
    trainer.save_model(str(adapter_path))
    reload_audit = None
    if args.verify_reload:
        expected_adapter_digest = adapter_digest(model)
        fixed_prompt = tokenizer.apply_chat_template(
            raw_rows[0]["prompt"], tokenize=False, add_generation_prompt=True
        )
        fixed_inputs = tokenizer(fixed_prompt, return_tensors="pt").to(model.device)
        model.eval()
        with torch.inference_mode():
            expected_logits = model(**fixed_inputs).logits[:, -1, :].float().cpu()
        del trainer, model
        gc.collect()
        torch.cuda.empty_cache()
        reloaded_base = AutoModelForCausalLM.from_pretrained(
            model_config["id"],
            revision=model_config["revision"],
            dtype=dtype,
            attn_implementation="sdpa",
        ).cuda()
        reloaded = PeftModel.from_pretrained(
            reloaded_base, adapter_path, is_trainable=False
        )
        reloaded_adapter_digest = adapter_digest(reloaded)
        if reloaded_adapter_digest != expected_adapter_digest:
            raise AssertionError("reloaded adapter parameters differ from the saved in-memory adapter")
        reloaded.eval()
        with torch.inference_mode():
            actual_logits = reloaded(**fixed_inputs).logits[:, -1, :].float().cpu()
        max_difference = (expected_logits - actual_logits).abs().max().item()
        mean_difference = (expected_logits - actual_logits).abs().mean().item()
        # BF16 fused/unfused inference paths can differ by roughly one ULP at
        # ordinary logit magnitudes. Exact adapter equality is checked above;
        # this tolerance checks functional consistency without claiming FP32
        # bit identity.
        close = torch.allclose(expected_logits, actual_logits, rtol=2e-2, atol=2.5e-1)
        if not close:
            raise AssertionError(f"reloaded adapter logits differ; max abs diff={max_difference}")
        reload_audit = {
            "allclose": close,
            "rtol": 0.02,
            "atol": 0.25,
            "max_abs_diff": max_difference,
            "mean_abs_diff": mean_difference,
            "adapter_digest_exact": True,
        }

    metrics = dict(train_output.metrics)
    if any(isinstance(value, float) and not math.isfinite(value) for value in metrics.values()):
        raise FloatingPointError("training returned a non-finite metric")
    example_consumption = reconcile_examples_consumed(
        dataset_examples=len(dataset),
        per_device_train_batch_size=sft["per_device_train_batch_size"],
        gradient_accumulation_steps=sft["gradient_accumulation_steps"],
        optimizer_updates=final_step,
    )
    summary = {
        "status": completion_status,
        "artifact_label": sft.get("artifact_label", "SFT_SMOKE_TEST_ONLY"),
        "global_step": final_step,
        "configured_max_steps": sft["max_steps"],
        "stopped_early_for_resume_test": args.stop_after_step is not None,
        "source_adapter": args.source_adapter,
        "source_adapter_digest": source_adapter_digest,
        "allocation_start_epoch": args.allocation_start_epoch,
        "allocation_end_epoch": args.allocation_end_epoch,
        "target_allocation_seconds": args.target_allocation_seconds,
        "effective_deadline_epoch": effective_deadline,
        "deadline_triggered": (
            deadline_callback.deadline_triggered if deadline_callback else False
        ),
        "save_reserve_seconds": (
            reserve if deadline_callback is not None else None
        ),
        "fallback_next_update_seconds": (
            sft.get("deadline_next_update_seconds") if deadline_callback else None
        ),
        "script_elapsed_seconds": time.perf_counter() - script_started,
        "resume": resume_audit,
        "parameter_summary": parameter_summary,
        "adapter_digest_at_train_begin": begin_events[0]["adapter_digest"],
        "adapter_digest_at_train_end": end_events[0]["adapter_digest"],
        "frozen_base_probe_name": frozen_name,
        "frozen_base_probe_unchanged": True,
        "mask_audit": mask_audit,
        "gradient_accumulation_steps": sft["gradient_accumulation_steps"],
        "learning_rate": sft["learning_rate"],
        "lr_scheduler_type": lr_scheduler_type,
        "warmup_steps": warmup_steps,
        "training_examples_available": len(dataset),
        "training_examples_consumed": example_consumption[
            "actual_examples_consumed"
        ],
        "training_examples_consumed_naive_upper_bound": (
            final_step * examples_per_update
        ),
        "example_consumption_reconciliation": example_consumption,
        "exact_one_epoch": (
            example_consumption["actual_examples_consumed"] == len(dataset)
        ),
        "training_elapsed_seconds": elapsed,
        "model_and_adapter_load_seconds": model_load_elapsed,
        "optimizer_update_timings": summarize_update_timings(finite_callback.events),
        "metrics": metrics,
        "adapter_path": str(adapter_path),
        "reload_logits": reload_audit,
        "peak_allocated_gpu_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_gpu_bytes": torch.cuda.max_memory_reserved(),
        "final_adapter_digest": (
            adapter_digest(reloaded) if args.verify_reload else adapter_digest(model)
        ),
    }
    write_json(output_dir / f"sft_step_{final_step}_summary.json", summary)
    write_json(output_dir / "summary.json", summary)
    if completion_status == "INCOMPLETE":
        reason = (
            "configured SFT max_steps was reached before the compute target"
            if time_limited and final_step == sft["max_steps"]
            else "SFT stopped before its configured completion boundary"
        )
        write_json(
            output_dir / "INCOMPLETE.json",
            {
                "status": "INCOMPLETE",
                "reason": reason,
                "global_step": final_step,
                "configured_max_steps": sft["max_steps"],
                "target_allocation_seconds": args.target_allocation_seconds,
                "deadline_triggered": (
                    deadline_callback.deadline_triggered
                    if deadline_callback
                    else False
                ),
                "adapter_artifact": str(adapter_path),
            },
        )
        raise RuntimeError(reason)


if __name__ == "__main__":
    main()
