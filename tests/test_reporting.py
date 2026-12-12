import unittest

from math_posttraining.reporting import (
    endpoint_summary,
    paired_bootstrap_interval,
    paired_endpoint_summary,
)


def prediction(example_id, correct, tokens=10):
    return {
        "id": example_id,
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


if __name__ == "__main__":
    unittest.main()
