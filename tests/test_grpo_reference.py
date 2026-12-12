import json
from pathlib import Path
import unittest

import torch

from math_posttraining.grpo_reference import (
    assert_reference_matches_trainer_config,
    compute_group_relative_advantages,
    compute_on_policy_dapo_loss,
)
from math_posttraining.rewards import exact_answer_reward


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


class GrpoReferenceTests(unittest.TestCase):
    def test_reference_is_pinned_to_the_production_trainer_objective(self):
        configs = ["stage1.json", "followup.json", "main_comparison.json"]
        for filename in configs:
            with (REPOSITORY_ROOT / "configs" / filename).open(encoding="utf-8") as handle:
                grpo_config = json.load(handle)["grpo"]
            assert_reference_matches_trainer_config(grpo_config)
        changed = dict(grpo_config, loss_type="dr_grpo")
        with self.assertRaises(ValueError):
            assert_reference_matches_trainer_config(changed)

    def test_group_advantages_use_sample_standard_deviation(self):
        rewards = torch.tensor([0.0, 1.0, 0.0, 1.0])
        advantages = compute_group_relative_advantages(rewards, group_size=4, epsilon=0.0)
        expected = torch.tensor([-0.8660254, 0.8660254, -0.8660254, 0.8660254])
        torch.testing.assert_close(advantages, expected)

    def test_zero_variance_group_has_zero_advantage(self):
        rewards = torch.ones(4)
        advantages = compute_group_relative_advantages(rewards, group_size=4)
        torch.testing.assert_close(advantages, torch.zeros(4))

    def test_dapo_reduction_and_gradient_flow(self):
        # Shape: (2 completions, 3 token positions). There are three active
        # tokens, so DAPO divides the summed token objectives by 3 exactly once.
        log_probabilities = torch.tensor(
            [[-0.1, -0.2, 99.0], [-0.3, -99.0, 77.0]], requires_grad=True
        )
        advantages = torch.tensor([1.0, -1.0])
        completion_mask = torch.tensor([[1, 1, 0], [1, 0, 0]], dtype=torch.bool)

        loss = compute_on_policy_dapo_loss(log_probabilities, advantages, completion_mask)
        self.assertAlmostEqual(loss.item(), -1.0 / 3.0, places=6)
        loss.backward()
        expected_gradient = torch.tensor(
            [[-1.0 / 3.0, -1.0 / 3.0, 0.0], [1.0 / 3.0, 0.0, 0.0]]
        )
        torch.testing.assert_close(log_probabilities.grad, expected_gradient)

    def test_dapo_loss_is_padding_invariant(self):
        base_log_probs = torch.tensor([[0.0, -0.1], [-0.2, -0.3]])
        advantages = torch.tensor([1.0, -1.0])
        base_mask = torch.ones_like(base_log_probs, dtype=torch.bool)
        base_loss = compute_on_policy_dapo_loss(base_log_probs, advantages, base_mask)

        padded_log_probs = torch.nn.functional.pad(base_log_probs, (0, 2), value=99.0)
        padded_mask = torch.nn.functional.pad(base_mask, (0, 2), value=False)
        padded_loss = compute_on_policy_dapo_loss(padded_log_probs, advantages, padded_mask)
        torch.testing.assert_close(base_loss, padded_loss)

    def test_gradient_accumulation_uses_generation_batch_token_count(self):
        first_log_probs = torch.tensor([[-0.1, -0.2, 10.0]], requires_grad=True)
        second_log_probs = torch.tensor([[-0.3, -10.0, 20.0]], requires_grad=True)
        first_mask = torch.tensor([[1, 1, 0]], dtype=torch.bool)
        second_mask = torch.tensor([[1, 0, 0]], dtype=torch.bool)
        total_active_tokens = 3

        losses = []
        for log_probs, mask, advantage in [
            (first_log_probs, first_mask, torch.tensor([1.0])),
            (second_log_probs, second_mask, torch.tensor([-1.0])),
        ]:
            losses.append(
                compute_on_policy_dapo_loss(
                    log_probs,
                    advantage,
                    mask,
                    num_items_in_batch=total_active_tokens,
                    current_gradient_accumulation_steps=2,
                    steps_per_generation=2,
                )
            )
        accumulated_loss = sum(losses)
        self.assertAlmostEqual(accumulated_loss.item(), -1.0 / 3.0, places=6)
        accumulated_loss.backward()
        torch.testing.assert_close(
            first_log_probs.grad, torch.tensor([[-1.0 / 3.0, -1.0 / 3.0, 0.0]])
        )
        torch.testing.assert_close(
            second_log_probs.grad, torch.tensor([[1.0 / 3.0, 0.0, 0.0]])
        )

    def test_reward_group_order_and_strict_final_answer(self):
        completions = [
            "Final answer: 2",
            "Final answer: 3",
            "The value 2 appears but no final line",
            "Final answer: 2",
        ]
        rewards = exact_answer_reward(completions, ["2"] * 4)
        self.assertEqual(rewards, [1.0, 0.0, 0.0, 1.0])
        with self.assertRaises(ValueError):
            exact_answer_reward(["Final answer: 2"], ["2", "3"])


if __name__ == "__main__":
    unittest.main()
