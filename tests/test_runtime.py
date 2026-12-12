import unittest

from math_posttraining.runtime import (
    effective_deadline_epoch,
    parse_slurm_timestamp,
    should_stop_before_next_unit,
    training_completion_status,
)


class RuntimeDeadlineTest(unittest.TestCase):
    def test_deadline_includes_setup_and_is_bounded_by_slurm(self):
        self.assertEqual(
            effective_deadline_epoch(
                allocation_start_epoch=1_000,
                allocation_end_epoch=2_500,
                target_allocation_seconds=1_400,
            ),
            2_400,
        )
        self.assertEqual(
            effective_deadline_epoch(
                allocation_start_epoch=1_000,
                allocation_end_epoch=2_300,
                target_allocation_seconds=1_400,
            ),
            2_300,
        )

    def test_next_update_and_saving_must_fit(self):
        self.assertFalse(
            should_stop_before_next_unit(
                now_epoch=100,
                deadline_epoch=200,
                save_reserve_seconds=45,
                fallback_next_unit_seconds=10,
                observed_unit_seconds=[12],
            )
        )
        self.assertTrue(
            should_stop_before_next_unit(
                now_epoch=143,
                deadline_epoch=200,
                save_reserve_seconds=45,
                fallback_next_unit_seconds=10,
                observed_unit_seconds=[12],
            )
        )

    def test_slurm_timestamp_parser_rejects_unknown(self):
        self.assertIsInstance(parse_slurm_timestamp("2026-12-12T10:00:00"), float)
        with self.assertRaises(ValueError):
            parse_slurm_timestamp("Unknown")

    def test_partial_training_is_explicitly_incomplete(self):
        self.assertEqual(
            training_completion_status(
                completed_updates=250,
                configured_updates=256,
                deadline_triggered=True,
            ),
            "INCOMPLETE",
        )
        self.assertEqual(
            training_completion_status(
                completed_updates=256,
                configured_updates=256,
                deadline_triggered=False,
            ),
            "COMPLETE",
        )
        with self.assertRaisesRegex(ValueError, "stopped early"):
            training_completion_status(
                completed_updates=250,
                configured_updates=256,
                deadline_triggered=False,
            )
