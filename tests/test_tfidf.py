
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

    # --------------------------------------------------------
    # TERM FREQUENCY
    # --------------------------------------------------------

    def test_term_frequency(self):
        self.assertEqual(
            self.retriever.term_frequency("cancer", "DOC-1"),
            1
        )

    def test_weighted_term_frequency(self):
        # TF = 1 + log10(1) = 1
        weight = self.retriever.weighted_term_frequency(
            "cancer", "DOC-1"
        )

        self.assertAlmostEqual(weight, 1.0)

    def test_weighted_term_frequency_multiple_occurrences(self):

        documents = {
            "DOC-1": {
                "tokens": ["cancer", "cancer", "cancer"]
            },
            "DOC-2": {
                "tokens": ["diabetes"]
            }
        }

        index = PositionalInvertedIndex()
        index.build_index(documents)

        retriever = TFIDFRetriever(index)

        # TF = 1 + log10(3)
        expected = 1 + math.log10(3)

        self.assertAlmostEqual(
            retriever.weighted_term_frequency(
                "cancer", "DOC-1"
            ),
            expected
        )

    def test_weighted_term_frequency_for_missing_term(self):

        weight = self.retriever.weighted_term_frequency(
            "diabetes", "DOC-1"
        )

        self.assertEqual(weight, 0.0)

    # --------------------------------------------------------
    # INVERSE DOCUMENT FREQUENCY
    # --------------------------------------------------------

    def test_inverse_document_frequency(self):

        # N = 5, DF(cancer) = 3
        expected = math.log10(5 / 3)

        idf = self.retriever.inverse_document_frequency(
            "cancer"
        )

        self.assertAlmostEqual(idf, expected)

    def test_idf_for_unknown_term(self):

        idf = self.retriever.inverse_document_frequency(
            "unknown"
        )

        self.assertEqual(idf, 0.0)

    def test_idf_for_term_in_four_documents(self):

        # treatment occurs in 4 out of 5 documents.
        # IDF = log10(5 / 4).
        expected = math.log10(5 / 4)

        idf = self.retriever.inverse_document_frequency(
            "treatment"
        )

        self.assertAlmostEqual(idf, expected)

    # --------------------------------------------------------
    # TF-IDF WEIGHT
    # --------------------------------------------------------

    def test_tf_idf_weight(self):

        # TF = 1
        # IDF = log10(5 / 3)
        expected = math.log10(5 / 3)

        weight = self.retriever.tf_idf(
            "cancer", "DOC-1"
        )

        self.assertAlmostEqual(weight, expected)

    def test_tf_idf_weight_with_multiple_occurrences(self):

        documents = {
            "DOC-1": {
                "tokens": ["cancer", "cancer", "cancer"]
            },
            "DOC-2": {
                "tokens": ["cancer"]
            },
            "DOC-3": {
                "tokens": ["diabetes"]
            },
            "DOC-4": {
                "tokens": ["diabetes"]
            }
        }

        index = PositionalInvertedIndex()
        index.build_index(documents)

        retriever = TFIDFRetriever(index)

        # TF = 3
        # DF = 2
        # N = 4
        expected = (
            (1 + math.log10(3))
            * math.log10(4 / 2)
        )

        weight = retriever.tf_idf("cancer", "DOC-1")

        self.assertAlmostEqual(weight, expected)

    def test_tf_idf_for_missing_term(self):

        self.assertEqual(
            self.retriever.tf_idf("diabetes", "DOC-1"),
            0.0
        )

    # --------------------------------------------------------
    # RANKED RETRIEVAL
    # --------------------------------------------------------

    def test_ranked_retrieval(self):

        results = self.retriever.search(
            "breast cancer", top_k=5
        )

        self.assertEqual(len(results), 3)

        # DOC-1 and DOC-2 have identical scores.
        # DOC-4 contains only cancer.
        self.assertEqual(
            [doc_id for doc_id, score in results],
            ["DOC-1", "DOC-2", "DOC-4"]
        )

    def test_retrieval_score_matches_lecture_formula(self):

        results = self.retriever.search(
            "breast cancer", top_k=5
        )

        scores = dict(results)

        breast_idf = math.log10(5 / 2)
        cancer_idf = math.log10(5 / 3)

        # Both terms occur once in DOC-1.
        expected_doc1 = breast_idf + cancer_idf

        # Only cancer occurs in DOC-4.
        expected_doc4 = cancer_idf

        self.assertAlmostEqual(
            scores["DOC-1"],
            expected_doc1
        )

        self.assertAlmostEqual(
            scores["DOC-4"],
            expected_doc4
        )

    def test_repeated_query_terms_do_not_change_score(self):

        normal_results = self.retriever.search(
            "breast cancer"
        )

        repeated_results = self.retriever.search(
            "breast breast cancer cancer"
        )

        self.assertEqual(
            [doc_id for doc_id, score in normal_results],
            [doc_id for doc_id, score in repeated_results]
        )

        for normal, repeated in zip(
            normal_results, repeated_results
        ):
            self.assertAlmostEqual(
                normal[1], repeated[1]
            )

    def test_scores_are_non_negative(self):

        results = self.retriever.search("breast cancer")

        for doc_id, score in results:
            self.assertGreaterEqual(score, 0.0)

    def test_scores_are_not_required_to_be_cosine_similarities(self):

        # TF-IDF scores are sums of term weights.
        # They are not cosine similarities and are not
        # constrained to the interval [0, 1].
        results = self.retriever.search("breast cancer")

        self.assertTrue(results)

        for doc_id, score in results:
            self.assertIsInstance(score, float)

    def test_unknown_query_terms(self):

        results = self.retriever.search(
            "unknown medical term"
        )

        self.assertEqual(results, [])

    def test_query_with_only_stopwords(self):

        results = self.retriever.search("the and is")

        self.assertEqual(results, [])

    def test_top_k_limit(self):

        results = self.retriever.search(
            "cancer", top_k=1
        )

        self.assertEqual(len(results), 1)

    # --------------------------------------------------------
    # INPUT VALIDATION
    # --------------------------------------------------------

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
