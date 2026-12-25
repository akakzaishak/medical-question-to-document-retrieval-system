
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.indexing import PositionalInvertedIndex
from src.boolean_search import (
    BooleanSearcher,
    load_boolean_searcher,
)


class TestBooleanSearcher(unittest.TestCase):

    def setUp(self):
        self.documents = {
            "DOC-1": {
                "tokens": ["breast", "cancer", "treatment"]
            },
            "DOC-2": {
                "tokens": ["breast", "cancer", "research"]
            },
            "DOC-3": {
                "tokens": ["diabet", "insulin", "treatment"]
            },
            "DOC-4": {
                "tokens": ["cancer", "research", "oncology"]
            },
            "DOC-5": {
                "tokens": ["diabet", "treatment", "research"]
            },
        }

        self.index = PositionalInvertedIndex()
        self.index.build_index(self.documents)
        self.searcher = BooleanSearcher(self.index)

    def test_single_term(self):
        self.assertEqual(
            self.searcher.search("cancer"),
            {"DOC-1", "DOC-2", "DOC-4"}
        )

    def test_and_operator(self):
        self.assertEqual(
            self.searcher.search("cancer AND treatment"),
            {"DOC-1"}
        )

    def test_or_operator(self):
        self.assertEqual(
            self.searcher.search("cancer OR diabetes"),
            {"DOC-1", "DOC-2", "DOC-3", "DOC-4", "DOC-5"}
        )

    def test_not_operator(self):
        self.assertEqual(
            self.searcher.search("NOT cancer"),
            {"DOC-3", "DOC-5"}
        )

    def test_and_not_operator(self):
        self.assertEqual(
            self.searcher.search("cancer AND NOT treatment"),
            {"DOC-2", "DOC-4"}
        )

    def test_parentheses(self):
        self.assertEqual(
            self.searcher.search(
                "(cancer OR diabetes) AND treatment"
            ),
            {"DOC-1", "DOC-3", "DOC-5"}
        )

    def test_operator_precedence_not_before_and(self):
        result = self.searcher.search(
            "cancer AND NOT treatment"
        )

        expected = (
            self.searcher.search("cancer")
            & (
                self.searcher.all_documents
                - self.searcher.search("treatment")
            )
        )

        self.assertEqual(result, expected)

    def test_operator_precedence_and_before_or(self):
        result = self.searcher.search(
            "cancer OR diabetes AND treatment"
        )

        expected = (
            self.searcher.search("cancer")
            | (
                self.searcher.search("diabetes")
                & self.searcher.search("treatment")
            )
        )

        self.assertEqual(result, expected)

    def test_nested_parentheses(self):
        self.assertEqual(
            self.searcher.search(
                "cancer OR (diabetes AND (insulin OR treatment))"
            ),
            {"DOC-1", "DOC-2", "DOC-3", "DOC-4", "DOC-5"}
        )

    def test_double_not(self):
        self.assertEqual(
            self.searcher.search("NOT NOT cancer"),
            self.searcher.search("cancer")
        )

    def test_case_insensitive_operators(self):
        self.assertEqual(
            self.searcher.search("cancer and treatment"),
            {"DOC-1"}
        )

    def test_unknown_term(self):
        self.assertEqual(
            self.searcher.search("unknown"),
            set()
        )

    def test_empty_query(self):
        with self.assertRaises(ValueError):
            self.searcher.search("")

    def test_whitespace_only_query(self):
        with self.assertRaises(ValueError):
            self.searcher.search("   ")

    def test_unmatched_opening_parenthesis(self):
        with self.assertRaises(ValueError):
            self.searcher.search("(cancer AND treatment")

    def test_unmatched_closing_parenthesis(self):
        with self.assertRaises(ValueError):
            self.searcher.search("cancer AND treatment)")

    def test_operator_without_operand(self):
        for query in (
            "AND cancer",
            "OR cancer",
            "cancer AND",
            "cancer OR",
            "NOT",
        ):
            with self.subTest(query=query):
                with self.assertRaises(ValueError):
                    self.searcher.search(query)

    def test_consecutive_binary_operators(self):
        for query in (
            "cancer AND OR treatment",
            "cancer OR AND treatment",
        ):
            with self.subTest(query=query):
                with self.assertRaises(ValueError):
                    self.searcher.search(query)

    def test_empty_parentheses(self):
        with self.assertRaises(ValueError):
            self.searcher.search("()")

    def test_adjacent_terms_without_operator(self):
        with self.assertRaises(ValueError):
            self.searcher.search("cancer treatment")

    def test_double_not_parenthesized(self):
        self.assertEqual(
            self.searcher.search("NOT (NOT cancer)"),
            self.searcher.search("cancer")
        )

    def test_de_morgan_law_and(self):
        left = self.searcher.search("NOT (cancer AND treatment)")

        right = (
            self.searcher.search("NOT cancer")
            | self.searcher.search("NOT treatment")
        )

        self.assertEqual(left, right)

    def test_de_morgan_law_or(self):
        left = self.searcher.search("NOT (cancer OR treatment)")

        right = (
            self.searcher.search("NOT cancer")
            & self.searcher.search("NOT treatment")
        )

        self.assertEqual(left, right)

    def test_set_complement(self):
        cancer = self.searcher.search("cancer")
        not_cancer = self.searcher.search("NOT cancer")

        self.assertEqual(
            cancer | not_cancer,
            self.searcher.all_documents
        )

        self.assertEqual(
            cancer & not_cancer,
            set()
        )

    def test_save_and_load_searcher(self):
        with TemporaryDirectory() as temp_dir:
            index_path = Path(temp_dir) / "test_index.json"
            self.index.save(index_path)

            loaded_searcher = load_boolean_searcher(index_path)

            self.assertEqual(
                loaded_searcher.search("cancer AND treatment"),
                {"DOC-1"}
            )

            self.assertEqual(
                loaded_searcher.all_documents,
                self.searcher.all_documents
            )


class TestBooleanNFCorpusIntegration(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        project_root = Path(__file__).resolve().parent.parent

        index_file = (
            project_root
            / "data"
            / "processed"
            / "positional_index.json"
        )

        if not index_file.exists():
            raise FileNotFoundError(
                f"Processed index not found: {index_file}"
            )

        cls.searcher = load_boolean_searcher(index_file)

    def test_nfc_treatments_and_cancer(self):
        cancer = self.searcher.search("cancer")
        treatment = self.searcher.search("treatment")

        self.assertEqual(
            self.searcher.search("cancer AND treatment"),
            cancer & treatment
        )

    def test_nfc_cancer_or_diabetes(self):
        cancer = self.searcher.search("cancer")
        diabetes = self.searcher.search("diabetes")

        self.assertEqual(
            self.searcher.search("cancer OR diabetes"),
            cancer | diabetes
        )

    def test_nfc_cancer_and_not_treatment(self):
        cancer = self.searcher.search("cancer")
        treatment = self.searcher.search("treatment")

        self.assertEqual(
            self.searcher.search("cancer AND NOT treatment"),
            cancer - treatment
        )

    def test_nfc_not_cancer(self):
        cancer = self.searcher.search("cancer")

        self.assertEqual(
            self.searcher.search("NOT cancer"),
            self.searcher.all_documents - cancer
        )

    def test_nfc_parenthesized_query(self):
        cancer = self.searcher.search("cancer")
        diabetes = self.searcher.search("diabetes")
        treatment = self.searcher.search("treatment")

        self.assertEqual(
            self.searcher.search(
                "(cancer OR diabetes) AND treatment"
            ),
            (cancer | diabetes) & treatment
        )

    def test_nfc_complement_covers_collection(self):
        cancer = self.searcher.search("cancer")
        not_cancer = self.searcher.search("NOT cancer")

        self.assertEqual(
            cancer | not_cancer,
            self.searcher.all_documents
        )

        self.assertEqual(
            cancer & not_cancer,
            set()
        )


if __name__ == "__main__":
    unittest.main()
