import unittest

from math_posttraining.diagnosis import (
    common_prefix_length,
    reconcile_examples_consumed,
    summarize_integer_values,
)


class DiagnosisTest(unittest.TestCase):
    def test_reconciles_partial_accumulation_at_epoch_boundary(self):
        audit = reconcile_examples_consumed(
            dataset_examples=7217,
            gradient_accumulation_steps=16,
            optimizer_updates=526,
        )
        self.assertEqual(audit["optimizer_updates_per_complete_epoch"], 452)
        self.assertEqual(audit["examples_in_final_update_of_complete_epoch"], 1)
        self.assertEqual(audit["actual_examples_consumed"], 8401)
        self.assertEqual(audit["naive_overcount"], 15)
        self.assertAlmostEqual(audit["reconciled_epoch"], 1.1640570874324512)

    def test_full_accumulation_epoch_has_no_overcount(self):
        audit = reconcile_examples_consumed(
            dataset_examples=32,
            gradient_accumulation_steps=16,
            optimizer_updates=2,
        )
        self.assertEqual(audit["actual_examples_consumed"], 32)
        self.assertEqual(audit["naive_overcount"], 0)

    def test_reconciles_nonunit_microbatch(self):
        audit = reconcile_examples_consumed(
            dataset_examples=18,
            per_device_train_batch_size=4,
            gradient_accumulation_steps=2,
            optimizer_updates=4,
        )
        self.assertEqual(audit["optimizer_updates_per_complete_epoch"], 3)
        self.assertEqual(audit["examples_in_final_update_of_complete_epoch"], 2)
        self.assertEqual(audit["actual_examples_consumed"], 26)
        self.assertEqual(audit["naive_overcount"], 6)

    def test_length_summary_uses_linear_percentiles(self):
        summary = summarize_integer_values([1, 2, 3, 4])
        self.assertEqual(summary["count"], 4)
        self.assertEqual(summary["median"], 2.5)
        self.assertEqual(summary["p25"], 1.75)

    def test_common_prefix_stops_at_first_difference(self):
        self.assertEqual(common_prefix_length([1, 2, 3], [1, 2, 4, 5]), 2)


if __name__ == "__main__":
    unittest.main()
