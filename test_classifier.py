"""Unit tests for classifier.py. Run: python -m unittest test_classifier -v"""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from classifier import (
    LABELS,
    SufficiencyClassifier,
    format_prompt,
    get_default_device,
    parse_label,
)


class TestClassifier(unittest.TestCase):
    def test_parse_label_exact(self):
        self.assertEqual(parse_label("SUFFICIENT"), "SUFFICIENT")
        self.assertEqual(parse_label("NOT SUFFICIENT"), "NOT SUFFICIENT")
        self.assertEqual(parse_label("INCOMPLETE"), "INCOMPLETE")

    def test_parse_label_case_and_formatting(self):
        self.assertEqual(parse_label("sufficient"), "SUFFICIENT")
        self.assertEqual(parse_label("  NOT SUFFICIENT. \n"), "NOT SUFFICIENT")
        self.assertEqual(parse_label("**INCOMPLETE**"), "INCOMPLETE")
        self.assertEqual(parse_label("`SUFFICIENT`"), "SUFFICIENT")
        self.assertEqual(parse_label("Label: NOT SUFFICIENT"), "NOT SUFFICIENT")

    def test_parse_label_variants(self):
        self.assertEqual(parse_label("The context is INSUFFICIENT to answer."), "NOT SUFFICIENT")
        self.assertEqual(parse_label("Evidence is INCOMPLETE for full answer."), "INCOMPLETE")
        # Ensure NOT SUFFICIENT is matched over SUFFICIENT
        self.assertEqual(parse_label("Result is NOT SUFFICIENT"), "NOT SUFFICIENT")

    def test_parse_label_invalid_raises(self):
        with self.assertRaises(RuntimeError):
            parse_label("MAYBE")
        with self.assertRaises(RuntimeError):
            parse_label("")
        with self.assertRaises(RuntimeError):
            parse_label("I am an AI and cannot tell.")

    def test_format_prompt(self):
        contexts = [
            {"content": "Paragraph 1 text", "section": "Intro", "paper_id": "p1"},
            {"content": "Paragraph 2 text", "section": "Methods", "paper_id": "p2"},
        ]
        prompt = format_prompt("What is X?", contexts, target_paper_id="p1")
        self.assertIn("Question: What is X?", prompt)
        self.assertIn("Target paper ID: p1", prompt)
        self.assertIn("Paragraph 1 text", prompt)
        self.assertIn("Paragraph 2 text", prompt)
        self.assertIn("[1] [section: Intro]", prompt)

    def test_get_default_device(self):
        device = get_default_device()
        self.assertIn(device, ("mps", "cuda", "cpu"))

    def test_lazy_loading(self):
        classifier = SufficiencyClassifier(model_name="test-model", device="cpu")
        self.assertIsNone(classifier._model)
        self.assertIsNone(classifier._tokenizer)

    @patch("classifier.SufficiencyClassifier._load_model")
    def test_predict_mocked(self, mock_load):
        classifier = SufficiencyClassifier(model_name="test-model", device="cpu")
        # Mock tokenizer and model
        mock_tokenizer = MagicMock()
        mock_tokenizer.apply_chat_template.return_value = "chat formatted prompt"
        mock_tokenizer.return_value = {
            "input_ids": MagicMock(shape=[1, 10], to=lambda d: MagicMock(shape=[1, 10])),
            "attention_mask": MagicMock(to=lambda d: MagicMock()),
        }
        mock_tokenizer.decode.return_value = "SUFFICIENT"
        mock_tokenizer.pad_token_id = 0
        mock_tokenizer.eos_token_id = 1

        mock_model = MagicMock()
        mock_model.generate.return_value = MagicMock(__getitem__=lambda s, idx: MagicMock(__getitem__=lambda s2, sl: MagicMock()))

        classifier._tokenizer = mock_tokenizer
        classifier._model = mock_model

        result = classifier.predict("Question?", [{"content": "Context"}])
        self.assertEqual(result["label"], "SUFFICIENT")
        self.assertEqual(result["model"], "test-model")

    def test_generator_prompt_and_mock(self):
        from generator import ABSTENTION, QwenAnswerGenerator, build_prompt
        contexts = [{"content": "Lexicon explanation", "section": "Methods"}]
        prompt = build_prompt("What is X?", contexts)
        self.assertIn("Question: What is X?", prompt)
        self.assertIn("Lexicon explanation", prompt)

        gen = QwenAnswerGenerator(model_name="test-model", device="cpu")
        mock_tokenizer = MagicMock()
        mock_tokenizer.apply_chat_template.return_value = "chat formatted prompt"
        mock_tokenizer.return_value = {
            "input_ids": MagicMock(shape=[1, 5], to=lambda d: MagicMock(shape=[1, 5])),
            "attention_mask": MagicMock(to=lambda d: MagicMock()),
        }
        mock_tokenizer.decode.return_value = "This is the generated answer."
        mock_tokenizer.pad_token_id = 0
        mock_tokenizer.eos_token_id = 1

        mock_model = MagicMock()
        mock_model.generate.return_value = MagicMock(__getitem__=lambda s, idx: MagicMock(__getitem__=lambda s2, sl: MagicMock()))

        gen._tokenizer = mock_tokenizer
        gen._model = mock_model

        answer = gen.generate("What is X?", contexts)
        self.assertEqual(answer, "This is the generated answer.")


if __name__ == "__main__":
    unittest.main()
