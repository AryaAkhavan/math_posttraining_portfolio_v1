import unittest

import torch

from math_posttraining.training_audit import (
    assert_adapter_digest,
    audit_completion_only_sequence,
    should_stop_for_wall_clock,
    summarize_update_timings,
)


class CompletionOnlySequenceAuditTest(unittest.TestCase):
    def test_prompt_is_masked_and_completion_is_supervised(self):
        audit = audit_completion_only_sequence(
            torch.tensor([10, 11, 12, 13]),
            torch.tensor([-100, -100, 12, 13]),
        )

        self.assertEqual(audit["prompt_masked_tokens"], 2)
        self.assertEqual(audit["completion_supervised_tokens"], 2)

    def test_rejects_unmasked_prompt_and_noncontiguous_completion(self):
        with self.assertRaisesRegex(AssertionError, "prompt"):
            audit_completion_only_sequence(
                torch.tensor([10, 11]), torch.tensor([10, 11])
            )
        with self.assertRaisesRegex(AssertionError, "not contiguous"):
            audit_completion_only_sequence(
                torch.tensor([10, 11, 12]), torch.tensor([-100, 11, -100])
            )


class UpdateTimingSummaryTest(unittest.TestCase):
    def test_separates_warmup_from_steady_state_updates(self):
        events = [
            {"event": "train_begin"},
            {"event": "optimizer_update_timing", "duration_seconds": 3.0},
            {"event": "optimizer_update_timing", "duration_seconds": 1.0},
            {"event": "optimizer_update_timing", "duration_seconds": 2.0},
        ]

        summary = summarize_update_timings(events)

        self.assertEqual(summary["measured_updates"], 3)
        self.assertEqual(summary["warmup_update_seconds"], 3.0)
        self.assertEqual(summary["steady_state_updates"], 2)
        self.assertEqual(summary["steady_state_mean_seconds"], 1.5)
        self.assertEqual(summary["steady_state_min_seconds"], 1.0)
        self.assertEqual(summary["steady_state_max_seconds"], 2.0)

    def test_empty_events_have_no_fabricated_measurement(self):
        summary = summarize_update_timings([])

        self.assertEqual(summary["measured_updates"], 0)
        self.assertIsNone(summary["warmup_update_seconds"])
        self.assertIsNone(summary["steady_state_mean_seconds"])


class WallClockStopTest(unittest.TestCase):
    def test_reserves_saving_time_at_an_optimizer_boundary(self):
        self.assertFalse(
            should_stop_for_wall_clock(
                elapsed_seconds=54, budget_seconds=100, save_reserve_seconds=45
            )
        )
        self.assertTrue(
            should_stop_for_wall_clock(
                elapsed_seconds=55, budget_seconds=100, save_reserve_seconds=45
            )
        )

    def test_rejects_invalid_budget(self):
        with self.assertRaisesRegex(ValueError, "below the budget"):
            should_stop_for_wall_clock(
                elapsed_seconds=0, budget_seconds=30, save_reserve_seconds=30
            )


class AdapterDigestTest(unittest.TestCase):
    def test_accepts_matching_or_unconstrained_digest(self):
        assert_adapter_digest(
            actual_digest="abc", expected_digest="abc", artifact_name="source"
        )
        assert_adapter_digest(
            actual_digest="abc", expected_digest=None, artifact_name="source"
        )

    def test_rejects_wrong_source_adapter(self):
        with self.assertRaisesRegex(AssertionError, "frozen source"):
            assert_adapter_digest(
                actual_digest="abc", expected_digest="def", artifact_name="source"
            )


if __name__ == "__main__":
    unittest.main()
