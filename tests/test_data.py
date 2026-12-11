import unittest

from math_posttraining.data import (
    deterministic_group_split,
    normalize_question,
    normalized_overlap,
    stable_example_id,
)


class DataSplitTests(unittest.TestCase):
    def test_normalization_and_stable_id(self):
        self.assertEqual(normalize_question("  How\nMUCH?  "), "how much?")
        self.assertEqual(stable_example_id(3, "x"), stable_example_id(3, "x"))

    def test_split_is_deterministic_exact_and_duplicate_safe(self):
        rows = [{"question": f"Question {index}"} for index in range(20)]
        rows.extend([{"question": " DUPLICATE "}, {"question": "duplicate"}])
        first = deterministic_group_split(rows, validation_size=7, seed=42)
        second = deterministic_group_split(rows, validation_size=7, seed=42)
        self.assertEqual(first, second)
        train_indices, validation_indices = first
        self.assertEqual(len(validation_indices), 7)
        train = [rows[index] for index in train_indices]
        validation = [rows[index] for index in validation_indices]
        self.assertEqual(normalized_overlap(train, validation), set())


if __name__ == "__main__":
    unittest.main()

