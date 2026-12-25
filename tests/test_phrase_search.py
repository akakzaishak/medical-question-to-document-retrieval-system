
import unittest

from src.indexing import PositionalInvertedIndex
from src.phrase_search import PhraseSearcher


class TestPhraseSearcher(unittest.TestCase):

    def setUp(self):
        self.documents = {
            "DOC-1": {
                "tokens": [
                    "breast", "cancer", "treatment", "research"
                ]
            },
            "DOC-2": {
                "tokens": [
                    "cancer", "treatment", "for",
                    "breast", "cancer"
                ]
            },
            "DOC-3": {
                "tokens": [
                    "breast", "cancer", "research", "treatment"
                ]
            },
            "DOC-4": {
                "tokens": [
                    "lung", "cancer", "treatment"
                ]
            }
        }

        self.index = PositionalInvertedIndex()
        self.index.build_index(self.documents)

        self.searcher = PhraseSearcher(self.index)

    def test_breast_cancer(self):
        self.assertEqual(
            self.searcher.search("breast cancer"),
            {"DOC-1", "DOC-2", "DOC-3"}
        )

    def test_cancer_treatment(self):
        self.assertEqual(
            self.searcher.search("cancer treatment"),
            {"DOC-1", "DOC-2", "DOC-4"}
        )

    def test_three_term_phrase(self):
        self.assertEqual(
            self.searcher.search("breast cancer treatment"),
            {"DOC-1"}
        )

    def test_cancer_research(self):
        self.assertEqual(
            self.searcher.search("cancer research"),
            {"DOC-3"}
        )

    def test_lung_cancer(self):
        self.assertEqual(
            self.searcher.search("lung cancer"),
            {"DOC-4"}
        )

    def test_wrong_term_order(self):
        self.assertEqual(
            self.searcher.search("cancer breast"),
            set()
        )

    def test_non_consecutive_terms(self):
        self.assertEqual(
            self.searcher.search("cancer breast"),
            set()
        )

    def test_unknown_phrase(self):
        self.assertEqual(
            self.searcher.search("diabetes research"),
            set()
        )

    def test_empty_phrase(self):
        with self.assertRaises(ValueError):
            self.searcher.search("")

    def test_whitespace_only_phrase(self):
        with self.assertRaises(ValueError):
            self.searcher.search("   ")

    def test_phrase_with_extra_whitespace(self):
        self.assertEqual(
            self.searcher.search("  breast   cancer  "),
            {"DOC-1", "DOC-2", "DOC-3"}
        )


if __name__ == "__main__":
    unittest.main()
