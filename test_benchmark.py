import unittest
import numpy as np
from benchmark import load, measure, Index


class RetrievalTests(unittest.TestCase):
    def test_splits(self):
        docs, q = load()
        self.assertEqual(list(map(len, q.values())), [372, 46, 47])
        self.assertFalse(any("Hypothesis:" in v for v in docs.values()))
        self.assertFalse(set(q["train"]) & set(q["test"]))

    def test_ties(self):
        r = measure(["a", "b", "c"], ["a"], np.zeros((1, 3)))
        self.assertEqual(r["mrr"], .5)
        self.assertEqual(r["hit1"], 0)

    def test_cross_language(self):
        idx = Index({"x": "education", "y": "taxation"}, {
            "x": {"en": "education", "hi": "शिक्षा"},
            "y": {"en": "taxation", "hi": "कराधान"}})
        self.assertEqual(idx.cross(["शिक्षा"], .01).argmax(), 0)
