import unittest
from unittest.mock import Mock

from models.CodexJyutpingModel import CodexJyutpingModel


class CodexAdapterTest(unittest.TestCase):
    def model(self, responses):
        model = CodexJyutpingModel.__new__(CodexJyutpingModel)
        model.workers = 1
        model.request = Mock(side_effect=[(lines, []) for lines in responses])
        return model

    def test_retries_only_the_text_with_bad_alignment(self):
        model = self.model([["gaa1 -", "jat1"], ["jat1 ji6"]])
        texts = ["𠮷。", "一二"]
        self.assertEqual(model(texts), [["gaa1", None], ["jat1", "ji6"]])
        self.assertEqual([c.args[0] for c in model.request.call_args_list], [texts, ["一二"]])

    def test_missing_batch_rows_requires_fresh_individual_predictions(self):
        model = self.model([[], ["jat1"], ["ji6"]])
        self.assertEqual(model(["一", "二"]), [["jat1"], ["ji6"]])

    def test_invalid_syllables_keep_their_positions(self):
        model = self.model([["- notasyllable2 gaan1"]])
        self.assertEqual(model(["。字間"]), [[None, None, "gaan1"]])

    def test_stops_after_two_alignment_retries(self):
        model = self.model([[], [], []])
        with self.assertRaises(ValueError):
            model(["字"])
        self.assertEqual(model.request.call_count, 3)

    def test_batch_limits_keep_order(self):
        texts = ["一" * 200, "二" * 121] + ["字"] * 32
        batches = list(CodexJyutpingModel.batches(texts))
        self.assertEqual([text for batch in batches for text in batch], texts)
        self.assertTrue(all(len(batch) <= 28 and sum(map(len, batch)) <= 320 for batch in batches))
