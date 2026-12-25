
import math
import unittest

from src.evaluation import RetrievalEvaluator


class TestRetrievalEvaluator(unittest.TestCase):

    def setUp(self):
        self.qrels = {
            "Q1": {
                "D1": 2,
                "D2": 1,
                "D3": 0,
                "D4": 2,
            }
        }

        self.evaluator = RetrievalEvaluator(self.qrels)
        self.retrieved = ["D1", "D3", "D2", "D5"]
        self.relevant = {"D1", "D2", "D4"}

    def test_precision_at_k(self):
        result = self.evaluator.precision_at_k(
            self.retrieved, self.relevant, 3
        )
        self.assertAlmostEqual(result, 2 / 3)

    def test_recall_at_k(self):
        result = self.evaluator.recall_at_k(
            self.retrieved, self.relevant, 3
        )
        self.assertAlmostEqual(result, 2 / 3)

    def test_f1_at_k(self):
        result = self.evaluator.f1_at_k(
            self.retrieved, self.relevant, 3
        )
        self.assertAlmostEqual(result, 2 / 3)

    def test_average_precision(self):
        result = self.evaluator.average_precision(
            self.retrieved, self.relevant
        )
        expected = (1.0 + 2 / 3) / 3
        self.assertAlmostEqual(result, expected)

    def test_reciprocal_rank(self):
        result = self.evaluator.reciprocal_rank(
            self.retrieved, self.relevant
        )
        self.assertAlmostEqual(result, 1.0)

    def test_ndcg_at_k(self):
        result = self.evaluator.ndcg_at_k(
            self.retrieved, "Q1", 3
        )

        expected_dcg = (
            3
            + 0 / math.log2(3)
            + 1 / math.log2(4)
        )

        expected_idcg = (
            3
            + 3 / math.log2(3)
            + 1 / math.log2(4)
        )

        expected = expected_dcg / expected_idcg

        self.assertAlmostEqual(result, expected)
        self.assertGreaterEqual(result, 0)
        self.assertLessEqual(result, 1)

    def test_complete_query_evaluation(self):
        metrics = self.evaluator.evaluate_query(
            "Q1", self.retrieved, k=3
        )

        self.assertEqual(len(metrics), 6)

        self.assertAlmostEqual(
            metrics["Precision@3"], 2 / 3
        )
        self.assertAlmostEqual(
            metrics["Recall@3"], 2 / 3
        )
        self.assertAlmostEqual(
            metrics["F1@3"], 2 / 3
        )
        self.assertIn("AP", metrics)
        self.assertIn("RR", metrics)
        self.assertIn("nDCG@3", metrics)

    def test_empty_retrieval(self):
        result = self.evaluator.precision_at_k(
            [], self.relevant, 3
        )
        self.assertEqual(result, 0.0)


if __name__ == "__main__":
    unittest.main()
