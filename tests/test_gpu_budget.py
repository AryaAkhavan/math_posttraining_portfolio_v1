import unittest

from math_posttraining.gpu_budget import (
    build_record,
    cumulative_gpu_seconds,
    gpu_count_from_alloc_tres,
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

    def test_multi_gpu_record_is_rejected(self):
        with self.assertRaises(ValueError):
            build_record(
                phase="bad",
                job_id="456",
                state="FAILED",
                elapsed_seconds=10,
                alloc_tres="cpu=4,gres/gpu=2,gres/gpu:l40s=2",
            )


if __name__ == "__main__":
    unittest.main()

