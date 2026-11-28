import unittest

from data import calculate_accuracy, jyutping_to_phonemes


class MissingReadingsTest(unittest.TestCase):
    def score(self, rows):
        a = jyutping_to_phonemes("gaa1")
        b = jyutping_to_phonemes("gaa2")
        return calculate_accuracy(rows, ["甲", "乙丙"], [0, 1], [{a, b}, {a}])

    def test_missing_tail_rows_and_short_rows_count_as_misses(self):
        for rows in ([["gaa2"]], [["gaa2"], []], [["gaa2"], ["gaa1"]], [["gaa2"], [None, None]]):
            with self.subTest(rows=rows):
                self.assertEqual(self.score(rows), (0.5, 0.5))

    def test_no_output_scores_all_reference_rows(self):
        self.assertEqual(self.score([]), (0.0, 1.0))

    def test_minimum_distance_over_alternative_readings(self):
        self.assertEqual(self.score([["gaa2"], [None, "gaa2"]]), (0.5, 0.125))

    def test_mismatched_or_empty_reference_arrays(self):
        with self.assertRaises(ValueError):
            calculate_accuracy([], ["甲"], [0], [])
        with self.assertRaises(ValueError):
            calculate_accuracy([], ["甲"], [], [{jyutping_to_phonemes("gaa1")}])
