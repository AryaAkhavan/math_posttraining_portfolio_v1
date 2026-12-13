import unittest

from scripts.train_sft import sft_completion_status


class SftCompletionStatusTest(unittest.TestCase):
    def test_compute_target_requires_deadline_guard(self):
        self.assertEqual(
            sft_completion_status(
                final_step=450,
                configured_max_steps=450,
                time_limited=True,
                deadline_triggered=False,
                stopped_for_resume_test=False,
            ),
            "INCOMPLETE",
        )
        self.assertEqual(
            sft_completion_status(
                final_step=620,
                configured_max_steps=760,
                time_limited=True,
                deadline_triggered=True,
                stopped_for_resume_test=False,
            ),
            "COMPLETE",
        )

    def test_fixed_step_and_resume_test_boundaries(self):
        self.assertEqual(
            sft_completion_status(
                final_step=128,
                configured_max_steps=128,
                time_limited=False,
                deadline_triggered=False,
                stopped_for_resume_test=False,
            ),
            "COMPLETE",
        )
        self.assertEqual(
            sft_completion_status(
                final_step=2,
                configured_max_steps=4,
                time_limited=False,
                deadline_triggered=False,
                stopped_for_resume_test=True,
            ),
            "INTERRUPTED_FOR_RESUME_TEST",
        )


if __name__ == "__main__":
    unittest.main()
