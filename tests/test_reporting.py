import unittest

from math_posttraining.reporting import (
    endpoint_summary,
    paired_bootstrap_interval,
    paired_endpoint_summary,
)


def prediction(example_id, correct, tokens=10):
    return {
        "id": example_id,
        "completion_index": 0,
        "correct": correct,
        "format_valid": True,
        "truncated": False,
        "technical_failure": None,
        "generated_tokens": tokens,
    }


class EndpointReportingTest(unittest.TestCase):
    def test_endpoint_summary_retains_every_fixed_question(self):
        summary = endpoint_summary(
            [prediction("a", True, 8), prediction("b", False, 12)]
        )

        self.assertEqual(summary["examples"], 2)
        self.assertEqual(summary["correct"], 1)
        self.assertEqual(summary["accuracy"], 0.5)
        self.assertEqual(summary["mean_generated_tokens"], 10)

    def test_paired_summary_counts_wins_losses_and_ties(self):
        reference = [
            prediction("a", True),
            prediction("b", False),
            prediction("c", True),
        ]
        candidate = [
            prediction("a", False),
            prediction("b", True),
            prediction("c", True),
        ]

        summary, rows = paired_endpoint_summary(
            reference, candidate, bootstrap_samples=100, bootstrap_seed=7
        )

        self.assertEqual(summary["candidate_wins"], 1)
        self.assertEqual(summary["candidate_losses"], 1)
        self.assertEqual(summary["ties"], 1)
        self.assertEqual(summary["candidate_minus_reference_accuracy"], 0)
        self.assertEqual(summary["candidate_minus_reference_percentage_points"], 0)
        self.assertEqual(len(rows), 3)

    def test_bootstrap_is_deterministic_and_rejects_misalignment(self):
        first = paired_bootstrap_interval([1, 0, -1], samples=100, seed=11)
        second = paired_bootstrap_interval([1, 0, -1], samples=100, seed=11)
        self.assertEqual(first, second)

        with self.assertRaisesRegex(ValueError, "ID sets differ"):
            paired_endpoint_summary(
                [prediction("a", True)],
                [prediction("b", True)],
                bootstrap_samples=10,
            )

    def test_complete_endpoint_requires_exact_frozen_ids(self):
        rows = [prediction("a", True), prediction("b", False)]
        self.assertEqual(endpoint_summary(rows, ["a", "b"])["examples"], 2)
        with self.assertRaisesRegex(ValueError, "missing=.*c"):
            endpoint_summary(rows, ["a", "b", "c"])
        with self.assertRaisesRegex(ValueError, "extra=.*b"):
            endpoint_summary(rows, ["a"])
        with self.assertRaisesRegex(ValueError, "multiple"):
            endpoint_summary([rows[0], rows[0]], ["a"])

    def test_format_failure_and_truncation_remain_scored(self):
        row = prediction("a", False, 1024)
        row["format_valid"] = False
        row["truncated"] = True
        summary = endpoint_summary([row], ["a"])
        self.assertEqual(summary["correct"], 0)
        self.assertEqual(summary["format_valid"], 0)
        self.assertEqual(summary["truncated"], 1)

    def test_technical_failure_is_rejected(self):
        row = prediction("a", False)
        row["technical_failure"] = "CUDA error"
        with self.assertRaisesRegex(ValueError, "technical failure"):
            endpoint_summary([row], ["a"])


if __name__ == "__main__":
    unittest.main()
