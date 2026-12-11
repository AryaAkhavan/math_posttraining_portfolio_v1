"""Readable PyTorch equations for the exact Stage 1 GRPO objective.

TRL remains the production implementation. These functions expose the two
central mathematical operations in a form that can be inspected and tested.
They intentionally support only the objective selected in ``stage1.json``:

* group-standardized advantages (``scale_rewards="group"``),
* DAPO active-token normalization (``loss_type="dapo"``),
* one on-policy iteration (``num_iterations=1``), and
* no reference-policy KL term (``beta=0``).
"""

from __future__ import annotations

from typing import Any, Mapping

import torch


def assert_reference_matches_trainer_config(grpo_config: Mapping[str, Any]) -> None:
    """Fail if the production objective has changed beyond this reference."""

    expected = {
        "loss_type": "dapo",
        "scale_rewards": "group",
        "beta": 0.0,
        "num_iterations": 1,
        "gradient_accumulation_steps": 1,
    }
    mismatches = {
        key: (grpo_config.get(key), expected_value)
        for key, expected_value in expected.items()
        if grpo_config.get(key) != expected_value
    }
    if mismatches:
        raise ValueError(f"educational GRPO reference does not match trainer config: {mismatches}")


def compute_group_relative_advantages(
    rewards: torch.Tensor, group_size: int, epsilon: float = 1e-4
) -> torch.Tensor:
    """Return group-standardized advantages with the same reduction as TRL.

    Args:
        rewards: Float tensor with shape ``(num_prompts * group_size,)``.
            Completions for one prompt must occupy one consecutive group.
        group_size: Number of sampled completions per prompt.
        epsilon: Denominator stabilizer used by TRL.

    Returns:
        A tensor with the same shape as ``rewards``. Every completion token in
        a sequence later receives its sequence's scalar advantage.

    PyTorch's default sample standard deviation (``correction=1``) is used on
    purpose because that is the current TRL ``scale_rewards="group"``
    calculation. An all-equal group has a zero numerator and therefore zero
    advantage after adding ``epsilon`` to the zero standard deviation.
    """

    if rewards.ndim != 1:
        raise ValueError(f"rewards must have shape (num_completions,), got {rewards.shape}")
    if group_size <= 1 or rewards.numel() % group_size:
        raise ValueError("group_size must exceed one and evenly divide rewards")
    grouped_rewards = rewards.reshape(-1, group_size)
    group_means = grouped_rewards.mean(dim=1, keepdim=True)
    group_standard_deviations = grouped_rewards.std(dim=1, keepdim=True)
    advantages = (grouped_rewards - group_means) / (group_standard_deviations + epsilon)
    return advantages.reshape_as(rewards)


def compute_on_policy_dapo_loss(
    policy_log_probabilities: torch.Tensor,
    advantages: torch.Tensor,
    completion_mask: torch.Tensor,
    *,
    num_items_in_batch: int | float | torch.Tensor | None = None,
    current_gradient_accumulation_steps: int = 1,
    steps_per_generation: int = 1,
) -> torch.Tensor:
    """Compute the configured beta-zero, one-iteration DAPO policy loss.

    Shapes:
        ``policy_log_probabilities``: ``(num_completions, sequence_length)``.
        ``advantages``: ``(num_completions,)``; one scalar per completion.
        ``completion_mask``: ``(num_completions, sequence_length)``; one for a
        real completion token and zero for right-padding or non-response tokens.

    The on-policy importance ratio is ``exp(log_pi - stop_gradient(log_pi))``.
    Its value is exactly one, but its gradient with respect to ``log_pi`` is
    non-zero. DAPO sums the resulting token objectives and divides once by the
    total number of active completion tokens in this configured single
    microbatch. ``beta=0`` means there is no reference-policy KL term.

    ``num_items_in_batch`` is the active-token count in TRL's whole generation
    batch, which can span multiple microbatches. The final scale matches TRL's
    DAPO accumulation rule exactly:

    ``normalizer = num_items * accumulation_steps / steps_per_generation``.
    """

    if policy_log_probabilities.ndim != 2:
        raise ValueError("policy_log_probabilities must have shape (batch, sequence)")
    if completion_mask.shape != policy_log_probabilities.shape:
        raise ValueError("completion_mask must match policy_log_probabilities")
    if advantages.shape != (policy_log_probabilities.shape[0],):
        raise ValueError("advantages must have shape (batch,)")
    if not torch.isfinite(policy_log_probabilities).all() or not torch.isfinite(advantages).all():
        raise FloatingPointError("policy log probabilities and advantages must be finite")

    active_tokens = completion_mask.to(dtype=policy_log_probabilities.dtype)
    active_token_count = active_tokens.sum()
    if active_token_count.item() == 0:
        raise ValueError("completion_mask contains no active completion tokens")
    if current_gradient_accumulation_steps <= 0 or steps_per_generation <= 0:
        raise ValueError("gradient accumulation values must be positive")
    if num_items_in_batch is None:
        num_items = active_token_count
    else:
        num_items = torch.as_tensor(
            num_items_in_batch,
            dtype=policy_log_probabilities.dtype,
            device=policy_log_probabilities.device,
        ).clamp(min=1.0)
    normalizer = (
        num_items * current_gradient_accumulation_steps / steps_per_generation
    )

    # Neutralize padding before exponentiation. Applying the mask afterwards is
    # unsafe because exp(large padding garbage) * 0 can produce inf * 0 = NaN.
    on_policy_log_ratio = torch.where(
        completion_mask.bool(),
        policy_log_probabilities - policy_log_probabilities.detach(),
        torch.zeros_like(policy_log_probabilities),
    )
    importance_ratio = torch.exp(on_policy_log_ratio)
    per_token_objective = importance_ratio * advantages[:, None]
    return -(per_token_objective * active_tokens).sum() / normalizer

