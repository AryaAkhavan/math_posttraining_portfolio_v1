import unittest

from scripts.train_grpo import order_smoke_rows_by_reward_variation, validate_prompt_lengths


class _DictionaryTokenizer:
    def apply_chat_template(self, prompt, **kwargs):
        del kwargs
        return {"input_ids": list(range(prompt[0]["length"]))}


class GrpoPromptLengthTest(unittest.TestCase):
    def test_counts_input_ids_not_tokenizer_dictionary_keys(self):
        rows = [
            {"prompt": [{"length": 11}]},
            {"prompt": [{"length": 17}]},
        ]

        lengths = validate_prompt_lengths(rows, _DictionaryTokenizer(), 20)

        self.assertEqual(lengths, {"minimum": 11, "maximum": 17, "total": 28})

    def test_rejects_prompt_above_cap(self):
        with self.assertRaisesRegex(ValueError, "above cap"):
            validate_prompt_lengths(
                [{"prompt": [{"length": 21}]}], _DictionaryTokenizer(), 20
            )


class GrpoSmokeSelectionTest(unittest.TestCase):
    def test_mixed_reward_training_prompts_are_ordered_first(self):
        rows = [{"example_id": name} for name in ["a", "b", "c", "d"]]
        signal = [
            {"id": "a", "reward": reward} for reward in [1, 1, 1, 1]
        ] + [
            {"id": "b", "reward": reward} for reward in [1, 0, 1, 0]
        ]

        ordered, audit = order_smoke_rows_by_reward_variation(rows, signal, group_size=4)

        self.assertEqual([row["example_id"] for row in ordered], ["b", "a", "c", "d"])
        self.assertEqual(audit["observed_mixed_group_ids"], ["b"])
        self.assertIn("smoke test only", audit["policy"])

    def test_rejects_missing_variation_and_partial_groups(self):
        rows = [{"example_id": "a"}]
        with self.assertRaisesRegex(ValueError, "no mixed"):
            order_smoke_rows_by_reward_variation(
                rows, [{"id": "a", "reward": 1}] * 4, group_size=4
            )
        with self.assertRaisesRegex(ValueError, "unexpected sizes"):
            order_smoke_rows_by_reward_variation(
                rows, [{"id": "a", "reward": 1}] * 3, group_size=4
            )


if __name__ == "__main__":
    unittest.main()
