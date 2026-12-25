
import math
import unittest

from src.indexing import PositionalInvertedIndex
from src.bm25 import BM25Retriever


class TestBM25Retriever(unittest.TestCase):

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

        self.retriever = BM25Retriever(self.index)

    def test_initialization(self):
        self.assertEqual(self.retriever.total_documents, 5)
        self.assertAlmostEqual(
            self.retriever.average_document_length, 3.2
        )
        self.assertEqual(self.retriever.k1, 1.5)
        self.assertEqual(self.retriever.b, 0.75)

    def test_custom_parameters(self):
        retriever = BM25Retriever(
            self.index,
            k1=2.0,
            b=0.5
        )

        self.assertEqual(retriever.k1, 2.0)
        self.assertEqual(retriever.b, 0.5)

    def test_inverse_document_frequency(self):
        idf = self.retriever.inverse_document_frequency("cancer")

        expected = math.log(
            1 + (5 - 3 + 0.5) / (3 + 0.5)
        )

        self.assertAlmostEqual(idf, expected)

    def test_idf_for_unknown_term(self):
        idf = self.retriever.inverse_document_frequency("unknown")

        expected = math.log(1 + (5 + 0.5) / 0.5)

        self.assertAlmostEqual(idf, expected)

    def test_term_score(self):
        score = self.retriever.term_score("cancer", "DOC-1")

        self.assertGreater(score, 0.0)

    def test_term_score_for_missing_term(self):
        score = self.retriever.term_score(
            "diabetes", "DOC-1"
        )

        self.assertEqual(score, 0.0)

    def test_term_score_with_query_frequency(self):
        single_score = self.retriever.term_score(
            "cancer", "DOC-1"
        )

        repeated_score = self.retriever.term_score(
            "cancer", "DOC-1", query_frequency=2
        )

        self.assertAlmostEqual(
            repeated_score, single_score * 2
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

    def test_scores_are_positive(self):
        results = self.retriever.search("breast cancer")

        for doc_id, score in results:
            self.assertGreater(score, 0.0)

    def test_unknown_query_terms(self):
        results = self.retriever.search(
            "unknown medical term"
        )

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

    def test_invalid_k1(self):
        for value in (0, -1, True, "invalid"):
            with self.subTest(k1=value):
                with self.assertRaises(ValueError):
                    BM25Retriever(self.index, k1=value)

    def test_invalid_b(self):
        for value in (-0.1, 1.1, True, "invalid"):
            with self.subTest(b=value):
                with self.assertRaises(ValueError):
                    BM25Retriever(self.index, b=value)

    def test_boundary_b_values(self):
        for value in (0, 1):
            with self.subTest(b=value):
                retriever = BM25Retriever(
                    self.index, b=value
                )
                self.assertEqual(retriever.b, float(value))

    def test_empty_index(self):
        empty_index = PositionalInvertedIndex()
        empty_index.build_index({})

        with self.assertRaises(ValueError):
            BM25Retriever(empty_index)


if __name__ == "__main__":
    unittest.main()
