
import math
import unittest

from src.indexing import PositionalInvertedIndex
from src.tfidf import TFIDFRetriever


class TestTFIDFRetriever(unittest.TestCase):

    def setUp(self):
        self.documents = {
            "DOC-1": {
                "tokens": [
                    "breast", "cancer", "treatment", "research"
                ]
            },
            "DOC-2": {
                "tokens": ["breast", "cancer", "treatment"]
            },
            "DOC-3": {
                "tokens": ["diabetes", "insulin", "treatment"]
            },
            "DOC-4": {
                "tokens": ["cancer", "research", "oncology"]
            },
            "DOC-5": {
                "tokens": ["diabetes", "research", "treatment"]
            }
        }

        self.index = PositionalInvertedIndex()
        self.index.build_index(self.documents)

        self.retriever = TFIDFRetriever(self.index)

    def test_term_frequency(self):
        self.assertEqual(
            self.retriever.term_frequency("cancer", "DOC-1"),
            1
        )

    def test_inverse_document_frequency(self):
        idf = self.retriever.inverse_document_frequency("cancer")
        expected = math.log(6 / 4) + 1

        self.assertAlmostEqual(idf, expected)

    def test_idf_for_unknown_term(self):
        idf = self.retriever.inverse_document_frequency("unknown")

        expected = math.log(6 / 1) + 1

        self.assertAlmostEqual(idf, expected)

    def test_tf_idf_weight(self):
        weight = self.retriever.tf_idf("cancer", "DOC-1")
        expected = math.log(6 / 4) + 1

        self.assertAlmostEqual(weight, expected)

    def test_tf_idf_for_missing_term(self):
        self.assertEqual(
            self.retriever.tf_idf("diabetes", "DOC-1"),
            0.0
        )

    def test_ranked_retrieval(self):
        results = self.retriever.search(
            "breast cancer", top_k=5
        )

        self.assertEqual(len(results), 3)

        self.assertEqual(
            [doc_id for doc_id, score in results],
            ["DOC-2", "DOC-1", "DOC-4"]
        )

    def test_scores_are_valid_cosine_similarities(self):
        results = self.retriever.search("breast cancer")

        for doc_id, score in results:
            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 1.0)

    def test_unknown_query_terms(self):
        results = self.retriever.search("unknown medical term")

        self.assertEqual(results, [])

    def test_query_with_only_stopwords(self):
        results = self.retriever.search("the and is")

        self.assertEqual(results, [])

    def test_top_k_limit(self):
        results = self.retriever.search("cancer", top_k=1)

        self.assertEqual(len(results), 1)

    def test_empty_query(self):
        with self.assertRaises(ValueError):
            self.retriever.search("")

    def test_whitespace_only_query(self):
        with self.assertRaises(ValueError):
            self.retriever.search("   ")

    def test_zero_top_k(self):
        with self.assertRaises(ValueError):
            self.retriever.search("cancer", top_k=0)

    def test_negative_top_k(self):
        with self.assertRaises(ValueError):
            self.retriever.search("cancer", top_k=-1)

    def test_non_integer_top_k(self):
        with self.assertRaises(ValueError):
            self.retriever.search("cancer", top_k=2.5)

    def test_boolean_top_k(self):
        with self.assertRaises(ValueError):
            self.retriever.search("cancer", top_k=True)

    def test_empty_index(self):
        empty_index = PositionalInvertedIndex()
        empty_index.build_index({})

        with self.assertRaises(ValueError):
            TFIDFRetriever(empty_index)


if __name__ == "__main__":
    unittest.main()
