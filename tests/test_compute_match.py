import unittest

from scripts.summarize_compute_match import (
    build_compute_match_summary,
    grpo_allocation_records,
)


class ComputeMatchAccountingTest(unittest.TestCase):
    def test_every_failed_and_resumed_grpo_allocation_is_included(self):
        ledger = {
            "records": [
                {
                    "phase": "main_grpo",
                    "job_id": "1",
                    "state": "FAILED",
                    "allocated_gpu_seconds": 1400,
                },
                {
                    "phase": "main_grpo_resume",
                    "job_id": "2",
                    "state": "FAILED",
                    "allocated_gpu_seconds": 813,
                },
                {
                    "phase": "main_grpo_resume_246",
                    "job_id": "3",
                    "state": "COMPLETED",
                    "allocated_gpu_seconds": 300,
                },
            ]
        }

        records = grpo_allocation_records(
            ledger,
            ["main_grpo", "main_grpo_resume", "main_grpo_resume_246"],
        )

        self.assertEqual([record["job_id"] for record in records], ["1", "2", "3"])
        self.assertEqual(
            sum(record["allocated_gpu_seconds"] for record in records), 2513
        )

    def test_final_recovery_must_complete(self):
        ledger = {
            "records": [
                {"phase": "first", "state": "FAILED"},
                {"phase": "last", "state": "FAILED"},
            ]
        }
        with self.assertRaisesRegex(ValueError, "did not complete"):
            grpo_allocation_records(ledger, ["first", "last"])

    def test_summary_uses_retry_and_retains_failed_sft_cost(self):
        config = {
            "compute_accounting": {
                "grpo_allocation_phases": ["grpo_a", "grpo_b"],
                "successful_sft_phase": "sft_retry",
                "sft_allocation_phases": ["sft_failed", "sft_retry"],
            }
        }
        ledger = {
            "records": [
                {
                    "phase": "grpo_a",
                    "state": "FAILED",
                    "allocated_gpu_seconds": 2000,
                },
                {
                    "phase": "grpo_b",
                    "state": "COMPLETED",
                    "allocated_gpu_seconds": 344,
                },
                {
                    "phase": "sft_failed",
                    "state": "FAILED",
                    "allocated_gpu_seconds": 25,
                },
                {
                    "phase": "sft_retry",
                    "state": "COMPLETED",
                    "allocated_gpu_seconds": 2320,
                },
            ]
        }

        summary = build_compute_match_summary(
            config=config,
            ledger=ledger,
            grpo_training={"status": "COMPLETE"},
            sft_training={"status": "COMPLETE"},
        )

        self.assertEqual(summary["successful_sft_phase"], "sft_retry")
        self.assertEqual(summary["successful_sft_allocated_gpu_seconds"], 2320)
        self.assertEqual(summary["successful_sft_minus_grpo_gpu_seconds"], -24)
        self.assertEqual(
            summary["total_sft_allocated_gpu_seconds_including_failures"], 2345
        )
        self.assertEqual(summary["total_sft_minus_grpo_gpu_seconds"], 1)


if __name__ == "__main__":
    unittest.main()
