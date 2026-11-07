"""Fast regression checks without downloading or loading model weights."""
import unittest
from unittest.mock import patch
from classifier import SufficiencyClassifier, LABELS
from generator import QwenAnswerGenerator
import main


class FakeModel:
    def __init__(self):
        self.labels = iter(['INCOMPLETE', 'INCOMPLETE', 'SUFFICIENT'])
        self.calls = []

    def generate(self, prompt, max_new_tokens=512, labels=None):
        self.calls.append((prompt, labels))
        if labels:
            return next(self.labels)
        return 'expanded query' if max_new_tokens == 128 else 'grounded answer'


class PipelineTests(unittest.TestCase):
    def test_shared_model_and_third_round_expansion(self):
        model = FakeModel()
        with patch('sys.argv', ['main.py', '--query', 'question']), \
             patch.object(main, 'LocalQwen', return_value=model) as load, \
             patch.object(main, 'HybridRetriever') as retriever, \
             patch('builtins.print'):
            retriever.return_value.paragraphs = list(range(20))
            retriever.return_value.retrieve.return_value = [{'paper_id': '1', 'content': 'evidence'}]
            with patch.object(main, 'print_results'):
                main.main()
            load.assert_called_once()
            calls = retriever.return_value.retrieve.call_args_list
            self.assertEqual([c.args[0] for c in calls], ['question', 'question', 'expanded query'])
            self.assertEqual([c.kwargs['k'] for c in calls], [5, 10, 15])
            self.assertEqual(len(model.calls), 5)
            self.assertEqual(sum(labels == LABELS for _, labels in model.calls), 3)

    def test_invalid_label_rejected(self):
        model = FakeModel()
        model.labels = iter(['MAYBE'])
        with self.assertRaisesRegex(RuntimeError, 'invalid label'):
            SufficiencyClassifier(client=model).predict('question', [])


if __name__ == '__main__':
    unittest.main()
