import unittest

from scripts.prepare_data import uniformly_selected_ids


class UniformSelectionTest(unittest.TestCase):
    def setUp(self):
        self.rows = [{"id": f"train-{index}"} for index in range(100)]

    def test_is_seeded_unique_and_outcome_independent(self):
        first = uniformly_selected_ids(self.rows, count=20, seed=17)
        second = uniformly_selected_ids(self.rows, count=20, seed=17)

        self.assertEqual(first, second)
        self.assertEqual(len(first), 20)
        self.assertEqual(len(set(first)), 20)

    def test_different_seed_changes_selection(self):
        self.assertNotEqual(
            uniformly_selected_ids(self.rows, count=20, seed=17),
            uniformly_selected_ids(self.rows, count=20, seed=18),
        )

    def test_rejects_impossible_count(self):
        with self.assertRaisesRegex(ValueError, "cannot select"):
            uniformly_selected_ids(self.rows, count=101, seed=17)


if __name__ == "__main__":
    unittest.main()
