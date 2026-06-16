"""Unit tests for the IR evaluation metrics."""

import unittest

from rag_project.eval.metrics import (
    average_precision,
    hit_rate,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


class MetricsTest(unittest.TestCase):
    def setUp(self):
        self.retrieved = ["a", "b", "c", "d"]
        self.relevant = {"b", "d"}

    def test_recall_and_precision(self):
        self.assertAlmostEqual(recall_at_k(self.retrieved, self.relevant, 4), 1.0)
        self.assertAlmostEqual(recall_at_k(self.retrieved, self.relevant, 2), 0.5)
        self.assertAlmostEqual(precision_at_k(self.retrieved, self.relevant, 4), 0.5)

    def test_bounds(self):
        # never exceeds 1.0 even with duplicates collapsed upstream
        for k in (1, 2, 3, 4):
            self.assertLessEqual(recall_at_k(self.retrieved, self.relevant, k), 1.0)
            self.assertLessEqual(ndcg_at_k(self.retrieved, self.relevant, k), 1.0 + 1e-9)

    def test_mrr_and_hit(self):
        self.assertAlmostEqual(mrr(self.retrieved, self.relevant), 0.5)  # 'b' at rank 2
        self.assertEqual(hit_rate(self.retrieved, self.relevant, 4), 1.0)
        self.assertEqual(hit_rate(self.retrieved, {"z"}, 4), 0.0)

    def test_perfect_ranking_scores_one(self):
        perfect = ["b", "d", "a", "c"]
        self.assertAlmostEqual(ndcg_at_k(perfect, self.relevant, 4), 1.0)
        self.assertAlmostEqual(average_precision(perfect, self.relevant), 1.0)

    def test_empty_relevant(self):
        self.assertEqual(recall_at_k(self.retrieved, set(), 4), 0.0)
        self.assertEqual(average_precision(self.retrieved, set()), 0.0)


if __name__ == "__main__":
    unittest.main()
