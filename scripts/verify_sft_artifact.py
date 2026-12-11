#!/usr/bin/env python3
"""Verify the completed SFT checkpoint/resume/save path without retraining."""

from __future__ import annotations

import argparse
import gc
import hashlib
from pathlib import Path
import time

from math_posttraining.io import read_json, read_jsonl, write_json
from math_posttraining.training_audit import adapter_digest


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/stage1.json")
    parser.add_argument("--data", default="data/sft_train.jsonl")
    parser.add_argument("--sft-dir", default="checkpoints/sft_smoke")
    args = parser.parse_args()

    import torch
    import torch.nn.functional as functional
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("SFT artifact verification is GPU-only; submit through Slurm")
    config = read_json(args.config)
    model_config = config["model"]
    sft_dir = Path(args.sft_dir)
    checkpoint_5 = sft_dir / "checkpoint-5"
    checkpoint_15 = sft_dir / "checkpoint-15"
    final_adapter = sft_dir / "final_adapter"
    for directory in [checkpoint_5, checkpoint_15, final_adapter]:
        if not directory.is_dir():
            raise FileNotFoundError(directory)

    state_5 = read_json(checkpoint_5 / "trainer_state.json")
    state_15 = read_json(checkpoint_15 / "trainer_state.json")
    if state_5["global_step"] != 5 or state_15["global_step"] != 15:
        raise AssertionError("checkpoint global steps do not prove the configured resume path")
    for checkpoint in [checkpoint_5, checkpoint_15]:
        for state_file in ["optimizer.pt", "scheduler.pt", "trainer_state.json"]:
            if not (checkpoint / state_file).is_file():
                raise FileNotFoundError(checkpoint / state_file)
    logged_steps = [int(record["step"]) for record in state_15["log_history"] if "step" in record]
    if logged_steps != list(range(1, 16)):
        raise AssertionError(f"checkpoint-15 has incomplete step history: {logged_steps}")

    audit = read_json(sft_dir / "finite_training_audit.json")
    train_end = [event for event in audit["events"] if event["event"] == "train_end"]
    if len(train_end) != 1 or train_end[0]["global_step"] != 15:
        raise AssertionError("final training audit lacks one step-15 train_end event")
    expected_digest = train_end[0]["adapter_digest"]

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(
        model_config["id"], revision=model_config["tokenizer_revision"], use_fast=True
    )
    fixed_row = read_jsonl(args.data)[0]
    fixed_prompt = tokenizer.apply_chat_template(
        fixed_row["prompt"], tokenize=False, add_generation_prompt=True
    )
    fixed_inputs = tokenizer(fixed_prompt, return_tensors="pt").to("cuda")

    def load_logits(adapter_path: Path) -> tuple[torch.Tensor, str, float, int, int]:
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        base = AutoModelForCausalLM.from_pretrained(
            model_config["id"],
            revision=model_config["revision"],
            dtype=dtype,
            attn_implementation="sdpa",
        ).cuda()
        base.config.use_cache = False
        model = PeftModel.from_pretrained(base, adapter_path, is_trainable=False)
        model.eval()
        torch.cuda.synchronize()
        load_seconds = time.perf_counter() - started
        digest = adapter_digest(model)
        with torch.inference_mode():
            logits = model(**fixed_inputs).logits[:, -1, :].float().cpu()
        allocated = torch.cuda.max_memory_allocated()
        reserved = torch.cuda.max_memory_reserved()
        del model, base
        gc.collect()
        torch.cuda.empty_cache()
        return logits, digest, load_seconds, allocated, reserved

    final_logits, final_digest, final_load, final_allocated, final_reserved = load_logits(
        final_adapter
    )
    checkpoint_logits, checkpoint_digest, checkpoint_load, checkpoint_allocated, checkpoint_reserved = (
        load_logits(checkpoint_15)
    )
    if final_digest != expected_digest or checkpoint_digest != expected_digest:
        raise AssertionError("a reloaded adapter digest differs from the pre-save train-end digest")

    checkpoint_hash = sha256_file(checkpoint_15 / "adapter_model.safetensors")
    final_hash = sha256_file(final_adapter / "adapter_model.safetensors")
    if checkpoint_hash != final_hash:
        raise AssertionError("checkpoint-15 and final adapter files differ")
    difference = (checkpoint_logits - final_logits).abs()
    cosine = functional.cosine_similarity(checkpoint_logits, final_logits).item()
    top_token_matches = bool(checkpoint_logits.argmax(-1).item() == final_logits.argmax(-1).item())
    close = torch.allclose(checkpoint_logits, final_logits, rtol=2e-2, atol=2.5e-1)
    if not close or not top_token_matches or cosine < 0.9999:
        raise AssertionError("fresh checkpoint/final adapter loads are not functionally consistent")

    write_json(
        sft_dir / "artifact_verification.json",
        {
            "artifact_label": "SFT_SMOKE_TEST_ONLY",
            "resume": {
                "checkpoint_5_global_step": state_5["global_step"],
                "checkpoint_15_global_step": state_15["global_step"],
                "optimizer_state_present": True,
                "scheduler_state_present": True,
                "logged_steps": logged_steps,
            },
            "adapter": {
                "pre_save_digest": expected_digest,
                "final_reload_digest": final_digest,
                "checkpoint_15_reload_digest": checkpoint_digest,
                "digest_exact": True,
                "checkpoint_and_final_sha256": final_hash,
                "file_hash_exact": True,
            },
            "logits": {
                "allclose": close,
                "rtol": 0.02,
                "atol": 0.25,
                "max_abs_diff": difference.max().item(),
                "mean_abs_diff": difference.mean().item(),
                "cosine_similarity": cosine,
                "top_token_matches": top_token_matches,
            },
            "loads": {
                "final_adapter_seconds": final_load,
                "checkpoint_15_seconds": checkpoint_load,
            },
            "peak_allocated_gpu_bytes": max(final_allocated, checkpoint_allocated),
            "peak_reserved_gpu_bytes": max(final_reserved, checkpoint_reserved),
        },
    )


if __name__ == "__main__":
    main()
