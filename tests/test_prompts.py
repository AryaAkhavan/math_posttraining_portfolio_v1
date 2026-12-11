import unittest

from math_posttraining.prompts import (
    completion_only_labels,
    prompt_messages,
    sft_completion,
)


class PromptTests(unittest.TestCase):
    def test_prompt_does_not_accept_or_leak_gold_solution(self):
        question = "QUESTION_SENTINEL"
        solution = "SECRET_SOLUTION #### 918273645"
        rendered = str(prompt_messages(question))
        self.assertIn(question, rendered)
        self.assertNotIn(solution, rendered)
        self.assertNotIn("918273645", rendered)

    def test_sft_target_has_matching_protocol(self):
        target = sft_completion("Compute 1+1 = <<1+1=2>>2. #### 2")
        self.assertNotIn("<<", target)
        self.assertTrue(target.endswith("\\boxed{2}"))

    def test_prompt_padding_and_prompt_tokens_are_masked(self):
        labels = completion_only_labels([10, 11, 12, 13, 0, 0], prompt_length=2, pad_token_id=0)
        self.assertEqual(labels, [-100, -100, 12, 13, -100, -100])


if __name__ == "__main__":
    unittest.main()

