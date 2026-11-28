import unittest
from unittest.mock import Mock

from models.MLXCantoneseJyutpingModel import MLXCantoneseJyutpingModel


class AlignedLocalModelTest(unittest.TestCase):
    def test_restores_positions_after_grouping_sentences(self):
        model = MLXCantoneseJyutpingModel.__new__(MLXCantoneseJyutpingModel)
        model.tokenizer = Mock()
        model.tokenizer.apply_chat_template.return_value = [1, 2]
        model._decode = lambda prompts, lengths: [["gaa1"] * length for length in lengths]
        self.assertEqual(
            model(["𠮷，字!", "ABC. 3", "", "。𠮷"]),
            [["gaa1", None, "gaa1", None], [None] * 6, [], [None, "gaa1"]],
        )
        self.assertEqual(model.tokenizer.apply_chat_template.call_count, 2)
