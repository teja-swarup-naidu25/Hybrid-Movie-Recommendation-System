import unittest
import numpy as np
from src.recommender import _rank_dict


class RecommendationHelperTests(unittest.TestCase):
    def test_seen_movies_are_excluded(self):
        ids = np.array([11, 12, 13, 14])
        scores = np.array([.9, .8, .7, .6])
        result = _rank_dict(ids, scores, {11, 13}, n=10)
        self.assertEqual(set(result), {12, 14})

    def test_top_rank_is_highest_score(self):
        ids = np.array([1, 2, 3])
        scores = np.array([.1, .9, .5])
        result = _rank_dict(ids, scores, set(), n=3)
        self.assertEqual(min(result, key=result.get), 2)


if __name__ == "__main__":
    unittest.main()
