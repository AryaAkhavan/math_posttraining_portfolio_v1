import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


class ContinuedSftRetryWiringTest(unittest.TestCase):
    def test_retry_is_the_only_planned_sft_phase(self):
        config = json.loads((ROOT / "configs/main_comparison.json").read_text())
        planned = config["gpu_budget"]["planned"]
        accounting = config["compute_accounting"]

        self.assertIn("main_continued_sft_retry", planned)
        self.assertNotIn("main_continued_sft", planned)
        self.assertEqual(
            accounting["successful_sft_phase"], "main_continued_sft_retry"
        )
        self.assertEqual(
            accounting["sft_allocation_phases"],
            ["main_continued_sft", "main_continued_sft_retry"],
        )
        self.assertIn(
            "main_continued_sft", config["gpu_budget"]["comparison_phases"]
        )

    def test_scripts_use_fresh_training_output_and_retry_adapter(self):
        training_script = (ROOT / "slurm/main_continued_sft_retry.sbatch").read_text()
        evaluation_script = (ROOT / "slurm/main_continued_sft_eval.sbatch").read_text()

        self.assertIn("--phase main_continued_sft_retry", training_script)
        self.assertIn("--output-dir checkpoints/main_continued_sft_retry", training_script)
        self.assertIn("--source-adapter checkpoints/main_sft/final_adapter", training_script)
        self.assertIn(
            "--adapter checkpoints/main_continued_sft_retry/final_adapter",
            evaluation_script,
        )


if __name__ == "__main__":
    unittest.main()
