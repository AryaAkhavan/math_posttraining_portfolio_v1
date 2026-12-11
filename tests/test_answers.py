import unittest
from fractions import Fraction

from math_posttraining.answers import parse_final_answer, parse_numeric, score_completion


class NumericParsingTests(unittest.TestCase):
    def test_supported_exact_numbers(self):
        cases = {
            "1,234": Fraction(1234),
            "-0.125": Fraction(-1, 8),
            "+.5": Fraction(1, 2),
            "-3/4": Fraction(-3, 4),
            "6/8": Fraction(3, 4),
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(parse_numeric(text), expected)

    def test_rejects_expressions_bad_grouping_and_zero_denominator(self):
        for text in ["1+2", "12,34", "3/0", "NaN", "inf", "$4", "4 apples"]:
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    parse_numeric(text)


class FinalAnswerTests(unittest.TestCase):
    def test_correct_answer_and_numerical_equivalence(self):
        result = score_completion("Reasoning says 0.4.\nFinal answer: 1/2", "0.50")
        self.assertEqual(result["reward"], 1)
        self.assertTrue(result["format_valid"])

    def test_model_native_boxed_answer(self):
        result = score_completion("The result is \\(\\boxed{1,250}\\).", "1250")
        self.assertEqual(result["reward"], 1)
        self.assertTrue(result["format_valid"])

    def test_incorrect_sign(self):
        self.assertEqual(score_completion("Final answer: -42", "42")["reward"], 0)

    def test_number_in_explanation_is_never_rewarded(self):
        result = score_completion("The reference might be 42, but I am unsure.", "42")
        self.assertEqual(result["reward"], 0)
        self.assertEqual(result["parse_status"], "missing_final_answer")

    def test_conflicting_and_repeated_final_lines_are_invalid(self):
        conflict = parse_final_answer("Final answer: 3\nFinal answer: 4")
        repeated = parse_final_answer("Final answer: 3\nFinal answer: 3")
        self.assertEqual(conflict.status, "conflicting_final_answers")
        self.assertEqual(repeated.status, "ambiguous_final_answers")
        self.assertFalse(conflict.format_valid)
        self.assertFalse(repeated.format_valid)

    def test_multiple_or_malformed_boxes_are_invalid(self):
        conflict = parse_final_answer("\\boxed{3} then \\boxed{4}")
        repeated = parse_final_answer("\\boxed{3} then \\boxed{3}")
        malformed = parse_final_answer("\\boxed{1+2}")
        self.assertEqual(conflict.status, "conflicting_final_answers")
        self.assertEqual(repeated.status, "ambiguous_final_answers")
        self.assertEqual(malformed.status, "malformed_final_answer")

    def test_malformed_and_missing(self):
        self.assertEqual(parse_final_answer("Final answer: 1+2").status, "malformed_final_answer")
        self.assertEqual(parse_final_answer("I got three").status, "missing_final_answer")

    def test_truncated_final_line_is_invalid(self):
        result = score_completion("Work...\nFinal answer: 12/", "12")
        self.assertEqual(result["reward"], 0)
        self.assertEqual(result["parse_status"], "malformed_final_answer")


if __name__ == "__main__":
    unittest.main()

