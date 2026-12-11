import unittest

import torch

from math_posttraining.training_audit import (
    audit_completion_only_sequence,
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


if __name__ == "__main__":
    unittest.main()
