import unittest

from scripts.evaluate import completion_token_span


class CompletionTokenSpanTest(unittest.TestCase):
    def test_stops_at_first_eos_before_batch_padding(self):
        length, ended_with_eos = completion_token_span([10, 11, 2, 2, 2], eos_token_id=2)

        self.assertEqual(length, 3)
        self.assertTrue(ended_with_eos)

    def test_full_length_without_eos_is_truncated_candidate(self):
        length, ended_with_eos = completion_token_span([10, 11, 12], eos_token_id=2)

        self.assertEqual(length, 3)
        self.assertFalse(ended_with_eos)


if __name__ == "__main__":
    unittest.main()
