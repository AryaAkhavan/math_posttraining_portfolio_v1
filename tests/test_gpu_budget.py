import unittest

from math_posttraining.gpu_budget import (
    admission_report,
    build_record,
    cumulative_gpu_seconds,
    gpu_count_from_alloc_tres,
    persist_terminal_record,
    reserve_job,
    validate_plan,
)


class GpuBudgetTests(unittest.TestCase):
    def test_plan_is_bounded(self):
        plan = {
            "limit_gpu_minutes": 240,
            "one_gpu_only": True,
            "planned": {"baseline": 35, "signal": 55, "sft": 45, "grpo": 90},
            "planned_total_gpu_minutes": 225,
        }
        validate_plan(plan)
        with self.assertRaises(ValueError):
            validate_plan(dict(plan, planned_total_gpu_minutes=241))

    def test_slurm_gpu_count_and_elapsed_accounting(self):
        tres = "billing=8,cpu=8,gres/gpu=1,gres/gpu:l40s=1,mem=64G,node=1"
        # Slurm may include both generic and typed GPU TRES. Use the generic
        # allocation entry as the authoritative total.
        self.assertEqual(gpu_count_from_alloc_tres(tres), 1)
        record = build_record(
            phase="baseline",
            job_id="123",
            state="COMPLETED",
            elapsed_seconds=90,
            alloc_tres=tres,
        )
        self.assertEqual(cumulative_gpu_seconds([record]), 90)

    def test_terminal_overspend_is_persisted_before_violation(self):
        ledger = {
            "limit_gpu_seconds": 5,
            "planned_max_gpu_seconds": 10,
            "planned_phase_minutes": {"bad": 1},
            "records": [],
            "reservations": [{"job_id": "456", "phase": "bad"}],
        }
        record = build_record(
            phase="bad",
            job_id="456",
            state="FAILED",
            elapsed_seconds=10,
            alloc_tres="cpu=4,gres/gpu=2,gres/gpu:l40s=2",
        )

        added, violations = persist_terminal_record(ledger, record)

        self.assertTrue(added)
        self.assertEqual(ledger["records"][0]["allocated_gpu_seconds"], 20)
        self.assertEqual(ledger["reservations"], [])
        self.assertEqual(len(violations), 2)

    def test_recording_is_idempotent_by_job_id(self):
        ledger = {
            "limit_gpu_seconds": 100,
            "records": [],
            "reservations": [],
        }
        record = build_record(
            phase="phase",
            job_id="123",
            state="COMPLETED",
            elapsed_seconds=10,
            alloc_tres="cpu=4,gres/gpu=1,gres/gpu:l40s=1",
        )
        self.assertTrue(persist_terminal_record(ledger, record)[0])
        self.assertFalse(persist_terminal_record(ledger, record)[0])
        self.assertEqual(len(ledger["records"]), 1)

    def test_sequential_admission_counts_actual_and_remaining_ceilings(self):
        ledger = {
            "limit_gpu_seconds": 14_400,
            "planned_max_gpu_seconds": 7_200,
            "planned_phase_minutes": {
                "grpo": 25,
                "sft": 25,
                "grpo_eval": 35,
                "sft_eval": 35,
            },
            "records": [
                {
                    "phase": "historical",
                    "job_id": "1",
                    "state": "COMPLETED",
                    "allocated_gpu_seconds": 6_659,
                }
            ],
            "reservations": [],
        }
        report = admission_report(ledger, "grpo")
        self.assertEqual(report["project_worst_case_gpu_seconds"], 13_859)
        self.assertEqual(report["project_margin_gpu_seconds"], 541)

        reservation = reserve_job(ledger, phase="grpo", job_id="2")
        self.assertEqual(reservation["maximum_gpu_seconds"], 1_500)
        with self.assertRaisesRegex(ValueError, "already reserved"):
            admission_report(ledger, "grpo")

    def test_resume_admission_counts_failed_comparison_allocation(self):
        ledger = {
            "limit_gpu_seconds": 21_600,
            "planned_max_gpu_seconds": 14_400,
            "planned_phase_minutes": {
                "grpo_resume": 15,
                "sft": 45,
                "grpo_eval": 60,
                "sft_eval": 60,
            },
            "comparison_phases": [
                "grpo",
                "grpo_resume",
                "sft",
                "grpo_eval",
                "sft_eval",
            ],
            "records": [
                {
                    "phase": "historical",
                    "job_id": "1",
                    "state": "COMPLETED",
                    "allocated_gpu_seconds": 6_659,
                },
                {
                    "phase": "grpo",
                    "job_id": "2",
                    "state": "FAILED",
                    "allocated_gpu_seconds": 1_400,
                },
            ],
            "reservations": [],
        }

        report = admission_report(ledger, "grpo_resume")

        self.assertEqual(report["project_used_gpu_seconds"], 8_059)
        self.assertEqual(report["comparison_used_gpu_seconds"], 1_400)
        self.assertEqual(report["remaining_max_gpu_seconds"], 10_800)
        self.assertEqual(report["project_worst_case_gpu_seconds"], 18_859)
        self.assertEqual(report["comparison_worst_case_gpu_seconds"], 12_200)

    def test_retry_admission_keeps_failed_phase_only_in_historical_cost(self):
        ledger = {
            "limit_gpu_seconds": 21_600,
            "planned_max_gpu_seconds": 14_400,
            "planned_phase_minutes": {
                "sft_retry": 60,
                "grpo_eval": 60,
                "sft_eval": 60,
            },
            "comparison_phases": [
                "grpo",
                "sft_failed",
                "sft_retry",
                "grpo_eval",
                "sft_eval",
            ],
            "records": [
                {
                    "phase": "historical",
                    "job_id": "1",
                    "state": "COMPLETED",
                    "allocated_gpu_seconds": 6659,
                },
                {
                    "phase": "grpo",
                    "job_id": "2",
                    "state": "COMPLETED",
                    "allocated_gpu_seconds": 2344,
                },
                {
                    "phase": "sft_failed",
                    "job_id": "3",
                    "state": "FAILED",
                    "allocated_gpu_seconds": 25,
                },
            ],
            "reservations": [],
        }

        report = admission_report(ledger, "sft_retry")

        self.assertEqual(report["project_used_gpu_seconds"], 9028)
        self.assertEqual(report["comparison_used_gpu_seconds"], 2369)
        self.assertEqual(report["project_worst_case_gpu_seconds"], 19_828)
        self.assertEqual(report["comparison_worst_case_gpu_seconds"], 13_169)


if __name__ == "__main__":
    unittest.main()

