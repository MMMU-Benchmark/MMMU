import unittest

from mmmu.utils.eval_utils import eval_open, parse_open_response


class OpenResponseTest(unittest.TestCase):
    def test_scientific_notation_is_one_answer(self):
        predictions = parse_open_response("The answer is 2.5e+3")
        self.assertTrue(eval_open("2500", predictions))
        self.assertFalse(eval_open("3", predictions))
        self.assertFalse(eval_open("2", predictions))

    def test_thousands_groups_are_not_separate_answers(self):
        predictions = parse_open_response("The answer is 2,000,000")
        self.assertTrue(eval_open("2000000", predictions))
        self.assertFalse(eval_open("0", predictions))

    def test_grouped_decimal_with_units(self):
        predictions = parse_open_response("The answer is 242,110.62 dollars")
        self.assertTrue(eval_open("242110.62", predictions))
        self.assertFalse(eval_open("110.62", predictions))

    def test_grouped_scientific_notation(self):
        predictions = parse_open_response("The answer is -1,250.5e-2 meters")
        self.assertTrue(eval_open("-12.505", predictions))
        self.assertFalse(eval_open("-2", predictions))

    def test_distinct_numbers_are_preserved(self):
        predictions = parse_open_response("The range is -1.2E-3 to .5")
        self.assertTrue(eval_open("-0.0012", predictions))
        self.assertTrue(eval_open("0.5", predictions))
