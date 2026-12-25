
import unittest

from src.indexing import PositionalInvertedIndex
from src.proximity_search import ProximitySearcher


class TestProximitySearcher(unittest.TestCase):

    def setUp(self):
        self.documents = {
            "DOC-1": {
                "tokens": ["cancer", "treatment", "research"]
            },
            "DOC-2": {
                "tokens": [
                    "cancer", "advanced", "medical", "treatment"
                ]
            },
            "DOC-3": {
                "tokens": ["treatment", "for", "cancer"]
            },
            "DOC-4": {
                "tokens": [
                    "cancer", "research", "and", "new", "treatment"
                ]
            },
            "DOC-5": {
                "tokens": ["diabetes", "research", "treatment"]
            }
        }

        self.index = PositionalInvertedIndex()
        self.index.build_index(self.documents)

        self.searcher = ProximitySearcher(self.index)

    def test_distance_one(self):
        self.assertEqual(
            self.searcher.search(
                "cancer treatment", max_distance=1
            ),
            {"DOC-1"}
        )

    def test_distance_three(self):
        self.assertEqual(
            self.searcher.search(
                "cancer treatment", max_distance=3
            ),
            {"DOC-1", "DOC-2"}
        )

    def test_distance_five(self):
        self.assertEqual(
            self.searcher.search(
                "cancer treatment", max_distance=5
            ),
            {"DOC-1", "DOC-2", "DOC-4"}
        )

    def test_cancer_research_distance_two(self):
        self.assertEqual(
            self.searcher.search(
                "cancer research", max_distance=2
            ),
            {"DOC-1", "DOC-4"}
        )

    def test_cancer_research_distance_three(self):
        self.assertEqual(
            self.searcher.search(
                "cancer research", max_distance=3
            ),
            {"DOC-1", "DOC-4"}
        )

    def test_terms_must_follow_query_order(self):
        self.assertNotIn(
            "DOC-3",
            self.searcher.search(
                "cancer treatment", max_distance=5
            )
        )

    def test_zero_distance(self):
        self.assertEqual(
            self.searcher.search(
                "cancer treatment", max_distance=0
            ),
            set()
        )

    def test_single_term_query(self):
        self.assertEqual(
            self.searcher.search(
                "cancer", max_distance=0
            ),
            {"DOC-1", "DOC-2", "DOC-3", "DOC-4"}
        )

    def test_unknown_term(self):
        self.assertEqual(
            self.searcher.search(
                "cancer diabetes", max_distance=5
            ),
            set()
        )

    def test_empty_query(self):
        with self.assertRaises(ValueError):
            self.searcher.search("")

    def test_whitespace_only_query(self):
        with self.assertRaises(ValueError):
            self.searcher.search("   ")

    def test_negative_distance(self):
        with self.assertRaises(ValueError):
            self.searcher.search(
                "cancer treatment", max_distance=-1
            )

    def test_non_integer_distance(self):
        with self.assertRaises(ValueError):
            self.searcher.search(
                "cancer treatment", max_distance=2.5
            )

    def test_boolean_distance_is_rejected(self):
        with self.assertRaises(ValueError):
            self.searcher.search(
                "cancer treatment", max_distance=True
            )

    def test_repeated_query_terms(self):
        documents = {
            "DOC-1": {
                "tokens": ["cancer", "advanced", "cancer"]
            },
            "DOC-2": {
                "tokens": ["cancer", "treatment"]
            }
        }

        index = PositionalInvertedIndex()
        index.build_index(documents)

        searcher = ProximitySearcher(index)

        self.assertEqual(
            searcher.search("cancer cancer", max_distance=2),
            {"DOC-1"}
        )


if __name__ == "__main__":
    unittest.main()
