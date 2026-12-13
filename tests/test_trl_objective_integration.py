"""Compatibility check against the exact installed TRL production loss path."""

from collections import defaultdict
import importlib.metadata
import importlib.util
import tempfile
from types import MethodType, SimpleNamespace
import unittest

import torch

from math_posttraining.grpo_reference import (
    compute_group_relative_advantages,
    compute_on_policy_dapo_loss,
)


TRL_AVAILABLE = importlib.util.find_spec("trl") is not None


class _SingleProcessAccelerator:
    """Only the reductions used by GRPOTrainer._compute_loss in this test."""

    num_processes = 1

    @staticmethod
    def gather(tensor):
        return tensor

    @staticmethod
    def reduce(tensor, reduction="sum"):
        del reduction
        return tensor


@unittest.skipUnless(TRL_AVAILABLE, "requires the pinned TRL environment")
class InstalledTrlObjectiveTests(unittest.TestCase):
    def setUp(self):
        self.assertEqual(importlib.metadata.version("trl"), "1.20.0")

    def _trl_loss(
        self,
        log_probabilities,
        advantages,
        completion_mask,
        *,
        num_items_in_batch,
        accumulation_steps=1,
        steps_per_generation=1,
    ):
        """Call installed TRL's real private loss with a stubbed model forward.

        Stubbing isolates the loss equation: TRL still performs its production
        ratio, clipping, masking, and DAPO reduction on the supplied leaf tensor.
        """

        from trl import GRPOTrainer

        trainer = object.__new__(GRPOTrainer)
        trainer.top_entropy_quantile = 1.0
        trainer.aux_loss_enabled = False
        trainer.use_vllm = False
        trainer.vllm_importance_sampling_correction = False
        trainer.off_policy_mask_threshold = None
        trainer.importance_sampling_level = "token"
        trainer.loss_type = "dapo"
        trainer.epsilon_low = 0.2
        trainer.epsilon_high = 0.2
        trainer.beta = 0.0
        trainer._entropy_bonus_enabled = False
        trainer.current_gradient_accumulation_steps = accumulation_steps
        trainer.args = SimpleNamespace(delta=None, steps_per_generation=steps_per_generation)
        trainer.accelerator = _SingleProcessAccelerator()
        trainer._metrics = {
            "train": defaultdict(list),
            "eval": defaultdict(list),
        }
        trainer.model = torch.nn.Linear(1, 1)
        trainer.model.train()

        def fixed_log_probabilities(self, *args, **kwargs):
            del self, args, kwargs
            entropy = torch.zeros_like(log_probabilities)
            return log_probabilities, entropy, None

        trainer._get_per_token_logps_and_entropies = MethodType(
            fixed_log_probabilities, trainer
        )
        batch_size, completion_length = completion_mask.shape
        inputs = {
            "prompt_ids": torch.zeros((batch_size, 1), dtype=torch.long),
            "prompt_mask": torch.ones((batch_size, 1), dtype=torch.long),
            "completion_ids": torch.zeros(
                (batch_size, completion_length), dtype=torch.long
            ),
            "completion_mask": completion_mask.long(),
            "advantages": advantages,
            "num_items_in_batch": torch.tensor(float(num_items_in_batch)),
        }
        return trainer._compute_loss(trainer.model, inputs)

    def _assert_loss_and_gradient_match(
        self,
        values,
        advantages,
        mask,
        *,
        num_items,
        accumulation_steps=1,
        steps_per_generation=1,
    ):
        reference_log_probs = values.clone().requires_grad_(True)
        trl_log_probs = values.clone().requires_grad_(True)
        reference_loss = compute_on_policy_dapo_loss(
            reference_log_probs,
            advantages,
            mask,
            num_items_in_batch=num_items,
            current_gradient_accumulation_steps=accumulation_steps,
            steps_per_generation=steps_per_generation,
        )
        trl_loss = self._trl_loss(
            trl_log_probs,
            advantages,
            mask,
            num_items_in_batch=num_items,
            accumulation_steps=accumulation_steps,
            steps_per_generation=steps_per_generation,
        )
        reference_loss.backward()
        trl_loss.backward()
        torch.testing.assert_close(reference_loss, trl_loss, rtol=0, atol=1e-7)
        torch.testing.assert_close(
            reference_log_probs.grad, trl_log_probs.grad, rtol=0, atol=1e-7
        )

    def test_unequal_lengths_and_padding_match_installed_trl(self):
        values = torch.tensor(
            [[-0.1, -0.2, -0.3, 99.0], [-0.4, 77.0, 88.0, 66.0]]
        )
        mask = torch.tensor([[1, 1, 1, 0], [1, 0, 0, 0]], dtype=torch.bool)
        self._assert_loss_and_gradient_match(
            values, torch.tensor([0.75, -0.25]), mask, num_items=4
        )

    def test_zero_variance_reward_group_matches_installed_trl(self):
        from trl.trainer.utils import nanstd

        rewards = torch.ones(4)
        reference_advantages = compute_group_relative_advantages(rewards, group_size=4)
        grouped = rewards.reshape(-1, 4)
        trl_advantages = (
            grouped - torch.nanmean(grouped, dim=1, keepdim=True)
        ) / (nanstd(grouped, dim=1, keepdim=True) + 1e-4)
        torch.testing.assert_close(reference_advantages, trl_advantages.reshape(-1))
        values = torch.tensor([[-0.1, -0.2], [-0.3, -0.4], [-0.5, -0.6], [-0.7, -0.8]])
        mask = torch.tensor([[1, 1], [1, 0], [1, 1], [1, 0]], dtype=torch.bool)
        self._assert_loss_and_gradient_match(
            values, reference_advantages, mask, num_items=6
        )

    def test_two_microbatch_accumulation_matches_installed_trl(self):
        microbatches = [
            (
                torch.tensor([[-0.1, -0.2, 10.0]]),
                torch.tensor([1.0]),
                torch.tensor([[1, 1, 0]], dtype=torch.bool),
            ),
            (
                torch.tensor([[-0.3, -10.0, 20.0]]),
                torch.tensor([-1.0]),
                torch.tensor([[1, 0, 0]], dtype=torch.bool),
            ),
        ]
        for values, advantages, mask in microbatches:
            self._assert_loss_and_gradient_match(
                values,
                advantages,
                mask,
                num_items=3,
                accumulation_steps=2,
                steps_per_generation=2,
            )

    def test_pinned_sft_config_accepts_frozen_schedule_fields(self):
        from trl import SFTConfig

        with tempfile.TemporaryDirectory() as output_dir:
            config = SFTConfig(
                output_dir=output_dir,
                max_steps=704,
                learning_rate=1e-4,
                lr_scheduler_type="linear",
                warmup_steps=0,
                use_cpu=True,
                report_to="none",
            )

        self.assertEqual(config.max_steps, 704)
        self.assertEqual(config.lr_scheduler_type.value, "linear")
        self.assertEqual(config.warmup_steps, 0)


if __name__ == "__main__":
    unittest.main()

