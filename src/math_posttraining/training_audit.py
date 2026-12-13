"""Auditing helpers shared by the bounded SFT and GRPO smoke runs."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
import statistics
import time
from typing import Any, Iterable

import torch

from .io import write_json
from .runtime import should_stop_before_next_unit


def parameter_digest(parameters: Iterable[tuple[str, torch.nn.Parameter]]) -> str:
    digest = hashlib.sha256()
    found = False
    for name, parameter in parameters:
        found = True
        digest.update(name.encode("utf-8"))
        digest.update(parameter.detach().float().cpu().contiguous().numpy().tobytes())
    if not found:
        raise ValueError("no parameters selected for digest")
    return digest.hexdigest()


def adapter_digest(model: torch.nn.Module) -> str:
    return parameter_digest(
        (name, parameter)
        for name, parameter in model.named_parameters()
        if "lora_" in name
    )


def assert_adapter_digest(
    *, actual_digest: str, expected_digest: str | None, artifact_name: str
) -> None:
    """Reject a continuation branch that loaded the wrong source adapter."""

    if expected_digest is not None and actual_digest != expected_digest:
        raise AssertionError(f"{artifact_name} digest does not match the frozen source")


def frozen_parameter_probe(model: torch.nn.Module, sample_size: int = 2048) -> tuple[str, torch.Tensor]:
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad and parameter.numel():
            probe = parameter.detach().reshape(-1)[:sample_size].float().cpu().clone()
            return name, probe
    raise ValueError("model has no frozen parameter to probe")


def trainable_parameter_summary(model: torch.nn.Module) -> dict[str, int | float]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return {
        "total_parameters": total,
        "trainable_parameters": trainable,
        "trainable_fraction": trainable / total,
    }


def audit_completion_only_sequence(
    input_ids: torch.Tensor, labels: torch.Tensor
) -> dict[str, int]:
    """Validate one unpadded sequence after TRL builds completion-only labels.

    TRL 1.20 constructs a temporary completion mask, writes ``-100`` into
    prompt labels, and then removes that mask column. The retained ``labels``
    tensor is therefore the production source of truth for the loss mask.
    """

    if input_ids.ndim != 1 or labels.shape != input_ids.shape:
        raise ValueError("input IDs and labels must have the same one-dimensional shape")
    supervised = labels != -100
    if not torch.any(supervised):
        raise AssertionError("completion contains no supervised tokens")
    first_supervised = int(torch.nonzero(supervised, as_tuple=False)[0].item())
    if first_supervised == 0:
        raise AssertionError("prompt tokens are not masked from SFT loss")
    if torch.any(labels[:first_supervised] != -100):
        raise AssertionError("a prompt label is supervised")
    if torch.any(labels[first_supervised:] == -100):
        raise AssertionError("the unpadded completion mask is not contiguous")
    if not torch.equal(labels[supervised], input_ids[supervised]):
        raise AssertionError("supervised labels do not match their input token IDs")
    return {
        "sequence_tokens": int(labels.numel()),
        "prompt_masked_tokens": first_supervised,
        "completion_tokens": int(supervised.sum().item()),
        "completion_supervised_tokens": int(supervised.sum().item()),
    }


def summarize_update_timings(events: list[dict[str, Any]]) -> dict[str, float | int | None]:
    """Separate the first measured optimizer update from later updates."""

    durations = [
        float(event["duration_seconds"])
        for event in events
        if event.get("event") == "optimizer_update_timing"
    ]
    steady = durations[1:]
    return {
        "measured_updates": len(durations),
        "warmup_update_seconds": durations[0] if durations else None,
        "steady_state_updates": len(steady),
        "steady_state_mean_seconds": statistics.fmean(steady) if steady else None,
        "steady_state_min_seconds": min(steady) if steady else None,
        "steady_state_max_seconds": max(steady) if steady else None,
    }


class FiniteTrainingCallback:
    """Build a Transformers callback lazily so CPU-only tests need no dependency."""

    @staticmethod
    def build(
        path: str | Path,
        *,
        expected_train_begin_adapter_digest: str | None = None,
        expected_train_begin_global_step: int | None = None,
    ):
        """Persist finite-training evidence and optionally assert resume state.

        Transformers restores model and Trainer state before ``on_train_begin``.
        The optional assertions therefore check the actual state entering the
        resumed optimizer loop, rather than only inspecting checkpoint files.
        """

        from transformers import TrainerCallback

        destination = Path(path)

        class _FiniteTrainingCallback(TrainerCallback):
            def __init__(self) -> None:
                self.events: list[dict[str, Any]] = []
                self._update_started_at: float | None = None

            def _save(self) -> None:
                write_json(destination, {"events": self.events})

            def on_log(self, args, state, control, logs=None, **kwargs):
                clean_logs: dict[str, float | int] = {}
                for key, value in (logs or {}).items():
                    if isinstance(value, (int, float)):
                        if not math.isfinite(float(value)):
                            raise FloatingPointError(f"non-finite logged metric {key}={value}")
                        clean_logs[key] = value
                self.events.append(
                    {"event": "log", "global_step": state.global_step, "metrics": clean_logs}
                )
                self._save()

            def on_train_begin(self, args, state, control, model=None, **kwargs):
                current_digest = adapter_digest(model)
                if (
                    expected_train_begin_adapter_digest is not None
                    and current_digest != expected_train_begin_adapter_digest
                ):
                    raise AssertionError(
                        "training began from an unexpected adapter digest"
                    )
                if (
                    expected_train_begin_global_step is not None
                    and state.global_step != expected_train_begin_global_step
                ):
                    raise AssertionError(
                        "training began from an unexpected global step"
                    )
                self.events.append(
                    {
                        "event": "train_begin",
                        "global_step": state.global_step,
                        "adapter_digest": current_digest,
                    }
                )
                self._save()

            def on_train_end(self, args, state, control, model=None, **kwargs):
                self.events.append(
                    {
                        "event": "train_end",
                        "global_step": state.global_step,
                        "adapter_digest": adapter_digest(model),
                    }
                )
                self._save()

            def on_step_begin(self, args, state, control, **kwargs):
                self._update_started_at = time.perf_counter()

            def on_step_end(self, args, state, control, **kwargs):
                if self._update_started_at is None:
                    raise AssertionError("optimizer update ended without a start timestamp")
                duration = time.perf_counter() - self._update_started_at
                self.events.append(
                    {
                        "event": "optimizer_update_timing",
                        "global_step": state.global_step,
                        "duration_seconds": duration,
                    }
                )
                self._update_started_at = None
                self._save()

            def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
                squared_norm = 0.0
                tensors = 0
                for name, parameter in model.named_parameters():
                    if parameter.grad is None:
                        continue
                    if not torch.isfinite(parameter.grad).all():
                        raise FloatingPointError(f"non-finite gradient in {name}")
                    squared_norm += parameter.grad.detach().float().pow(2).sum().item()
                    tensors += 1
                if tensors == 0:
                    raise AssertionError("optimizer step has no gradients")
                self.events.append(
                    {
                        "event": "pre_optimizer_step",
                        "global_step": state.global_step,
                        "gradient_l2_norm": squared_norm**0.5,
                        "gradient_tensor_count": tensors,
                    }
                )
                self._save()

        return _FiniteTrainingCallback()


def stop_after_step_callback(step: int):
    from transformers import TrainerCallback

    class _StopAfterStepCallback(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step >= step:
                control.should_save = True
                control.should_training_stop = True
            return control

    return _StopAfterStepCallback()


def stop_before_deadline_callback(
    *,
    deadline_epoch: float,
    save_reserve_seconds: float,
    fallback_next_update_seconds: float,
):
    """Stop after an optimizer update when another update may not fit.

    The deadline comes from the scheduler's allocation start/end rather than
    Python startup. At each completed update we reserve both final-save time
    and the larger of a conservative fallback or any observed update duration.
    """

    from transformers import TrainerCallback

    class _StopBeforeDeadlineCallback(TrainerCallback):
        def __init__(self) -> None:
            self.deadline_triggered = False
            self.observed_update_seconds: list[float] = []
            self._update_started_at: float | None = None

        def on_step_begin(self, args, state, control, **kwargs):
            self._update_started_at = time.time()

        def on_step_end(self, args, state, control, **kwargs):
            if self._update_started_at is None:
                raise AssertionError("deadline callback missed optimizer-step start")
            duration = time.time() - self._update_started_at
            if duration <= 0:
                raise AssertionError("optimizer update duration is not positive")
            self.observed_update_seconds.append(duration)
            self._update_started_at = None
            if should_stop_before_next_unit(
                now_epoch=time.time(),
                deadline_epoch=deadline_epoch,
                save_reserve_seconds=save_reserve_seconds,
                fallback_next_unit_seconds=fallback_next_update_seconds,
                observed_unit_seconds=self.observed_update_seconds,
            ):
                self.deadline_triggered = True
                control.should_save = True
                control.should_training_stop = True
            return control

    return _StopBeforeDeadlineCallback()

