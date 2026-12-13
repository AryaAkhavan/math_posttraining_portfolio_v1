import unittest

from scripts.summarize_compute_match import grpo_allocation_records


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


if __name__ == "__main__":
    unittest.main()
