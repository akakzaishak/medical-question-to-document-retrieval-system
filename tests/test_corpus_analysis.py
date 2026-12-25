
import unittest

from src.corpus_analysis import (
    calculate_term_frequencies,
    zipf_analysis,
    heap_law_analysis,
    extract_leading_digits,
    leading_digit_analysis,
    build_bag_of_words,
    fit_heap_law,
)


def create_sample_documents():
    return {
        "DOC-1": {
            "title": "Medical Research 2024",
            "abstract": "Cancer treatment improves patient health.",
            "tokens": [
                "medic", "research", "cancer",
                "treatment", "patient", "health",
            ],
        },
        "DOC-2": {
            "title": "Cancer Treatment Study",
            "abstract": "Cancer patients receive medical treatment.",
            "tokens": [
                "cancer", "patient", "medic", "treatment",
            ],
        },
        "DOC-3": {
            "title": "Clinical Research",
            "abstract": "Research studies examine patient health.",
            "tokens": [
                "research", "studi", "patient", "health",
            ],
        },
    }


class TestCorpusAnalysis(unittest.TestCase):

    def setUp(self):
        self.documents = create_sample_documents()

    def test_term_frequencies(self):
        frequencies = calculate_term_frequencies(self.documents)

        self.assertEqual(sum(frequencies.values()), 14)
        self.assertEqual(len(frequencies), 7)
        self.assertEqual(frequencies["patient"], 3)
        self.assertEqual(frequencies["cancer"], 2)
        self.assertEqual(frequencies["medic"], 2)

    def test_zipf_analysis(self):
        results = zipf_analysis(self.documents)

        self.assertEqual(results["total_tokens"], 14)
        self.assertEqual(results["vocabulary_size"], 7)

        ranked_terms = results["ranked_terms"]
        self.assertEqual(ranked_terms[0][0], "patient")
        self.assertEqual(ranked_terms[0][1], 3)

    def test_heap_law(self):
        results = heap_law_analysis(
            self.documents,
            sample_points=2,
        )

        self.assertEqual(results["total_tokens"], 14)
        self.assertEqual(results["vocabulary_size"], 7)
        self.assertGreater(results["K"], 0)
        self.assertGreater(results["beta"], 0)
        self.assertLess(results["beta"], 2)
        self.assertGreaterEqual(len(results["sample_points"]), 2)

    def test_heap_law_fitting(self):
        sample_points = [
            (100, 10),
            (400, 20),
            (900, 30),
        ]

        k, beta = fit_heap_law(sample_points)

        self.assertGreater(k, 0)
        self.assertGreater(beta, 0)

    def test_leading_digit_extraction(self):
        counts = extract_leading_digits(self.documents)

        self.assertEqual(counts["2"], 1)
        self.assertEqual(counts["1"], 0)

    def test_leading_digit_analysis(self):
        results = leading_digit_analysis(self.documents)

        self.assertEqual(results["total_numbers"], 1)
        self.assertEqual(results["counts"]["2"], 1)
        self.assertAlmostEqual(
            results["proportions"]["2"],
            1.0,
        )

    def test_bag_of_words(self):
        results = build_bag_of_words(self.documents)

        vocabulary = results["vocabulary"]
        vectors = results["document_vectors"]

        self.assertEqual(results["total_documents"], 3)
        self.assertEqual(results["vocabulary_size"], 7)
        self.assertIn("patient", vocabulary)
        self.assertEqual(vectors["DOC-1"]["patient"], 1)
        self.assertEqual(vectors["DOC-2"]["cancer"], 1)
        self.assertEqual(results["nonzero_entries"], 14)

    def test_bag_of_words_repeated_terms(self):
        documents = {
            "DOC-1": {
                "title": "Cancer",
                "abstract": "Cancer research",
                "tokens": ["cancer", "cancer", "research"],
            }
        }

        results = build_bag_of_words(documents)
        vector = results["document_vectors"]["DOC-1"]

        self.assertEqual(vector["cancer"], 2)
        self.assertEqual(vector["research"], 1)


if __name__ == "__main__":
    unittest.main()
