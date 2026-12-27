import unittest
from src.evaluation import ranking_metrics


class RankingMetricTests(unittest.TestCase):
    def test_perfect_ranking(self):
        p, r, ndcg = ranking_metrics([1, 2, 3], {1, 2, 3}, k=3)
        self.assertAlmostEqual(p, 1.0)
        self.assertAlmostEqual(r, 1.0)
        self.assertAlmostEqual(ndcg, 1.0)

    def test_empty_relevant_set(self):
        p, r, ndcg = ranking_metrics([1, 2], set(), k=2)
        self.assertEqual(p, 0.0)
        self.assertEqual(r, 0.0)
        self.assertEqual(ndcg, 0.0)


if __name__ == "__main__":
    unittest.main()
