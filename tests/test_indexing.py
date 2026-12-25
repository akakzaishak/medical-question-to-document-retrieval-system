
import json
import tempfile
import unittest
from pathlib import Path

from src.indexing import (
    PositionalInvertedIndex,
    build_index_from_file,
)


class TestPositionalInvertedIndex(unittest.TestCase):

    def setUp(self):
        self.documents = {
            "DOC-1": {
                "tokens": [
                    "breast", "cancer", "treatment",
                    "breast", "cancer"
                ]
            },
            "DOC-2": {
                "tokens": [
                    "cancer", "treatment", "research"
                ]
            },
            "DOC-3": {
                "tokens": [
                    "breast", "cancer", "research"
                ]
            }
        }

        self.index = PositionalInvertedIndex()
        self.index.build_index(self.documents)

    def test_vocabulary(self):
        expected = {
            "breast",
            "cancer",
            "treatment",
            "research",
        }

        self.assertEqual(self.index.get_vocabulary(), expected)

    def test_postings(self):
        postings = self.index.get_postings("cancer")

        self.assertEqual(
            dict(postings),
            {
                "DOC-1": [1, 4],
                "DOC-2": [0],
                "DOC-3": [1],
            }
        )

    def test_document_retrieval(self):
        self.assertEqual(
            self.index.get_documents("cancer"),
            {"DOC-1", "DOC-2", "DOC-3"}
        )

        self.assertEqual(
            self.index.get_documents("breast"),
            {"DOC-1", "DOC-3"}
        )

    def test_term_frequency(self):
        self.assertEqual(
            self.index.get_term_frequency("cancer", "DOC-1"),
            2
        )

        self.assertEqual(
            self.index.get_term_frequency("cancer", "DOC-2"),
            1
        )

    def test_document_frequency(self):
        self.assertEqual(
            self.index.get_document_frequency("cancer"),
            3
        )

        self.assertEqual(
            self.index.get_document_frequency("breast"),
            2
        )

    def test_document_lengths(self):
        self.assertEqual(
            self.index.get_document_length("DOC-1"),
            5
        )

        self.assertEqual(
            self.index.get_document_length("DOC-2"),
            3
        )

        self.assertEqual(
            self.index.get_document_length("DOC-3"),
            3
        )

    def test_total_document_count(self):
        self.assertEqual(self.index.total_documents, 3)

    def test_index_statistics(self):
        statistics = self.index.get_statistics()

        self.assertEqual(statistics["total_documents"], 3)
        self.assertEqual(statistics["vocabulary_size"], 4)
        self.assertEqual(statistics["total_tokens"], 11)
        self.assertAlmostEqual(
            statistics["average_document_length"],
            11 / 3
        )
        self.assertEqual(statistics["total_postings"], 9)

    def test_unknown_term(self):
        self.assertEqual(
            self.index.get_documents("unknown"),
            set()
        )

        self.assertEqual(
            self.index.get_document_frequency("unknown"),
            0
        )

        self.assertEqual(
            self.index.get_term_frequency("unknown", "DOC-1"),
            0
        )

    def test_unknown_document(self):
        self.assertEqual(
            self.index.get_document_length("UNKNOWN"),
            0
        )

        self.assertEqual(
            self.index.get_term_frequency("cancer", "UNKNOWN"),
            0
        )

    def test_save_and_load(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            index_path = Path(temp_dir) / "nested" / "index.json"

            self.index.save(index_path)

            self.assertTrue(index_path.exists())

            loaded_index = PositionalInvertedIndex()
            loaded_index.load(index_path)

            self.assertEqual(
                loaded_index.get_vocabulary(),
                self.index.get_vocabulary()
            )

            self.assertEqual(
                loaded_index.get_postings("cancer"),
                self.index.get_postings("cancer")
            )

            self.assertEqual(
                loaded_index.get_statistics(),
                self.index.get_statistics()
            )

            self.assertEqual(
                loaded_index.document_lengths,
                self.index.document_lengths
            )

            self.assertEqual(
                loaded_index.document_frequency,
                self.index.document_frequency
            )

    def test_build_index_from_file(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            documents_path = Path(temp_dir) / "documents.json"

            with documents_path.open("w", encoding="utf-8") as file:
                json.dump(self.documents, file)

            loaded_index = build_index_from_file(documents_path)

            self.assertEqual(
                loaded_index.get_documents("cancer"),
                {"DOC-1", "DOC-2", "DOC-3"}
            )

            self.assertEqual(
                loaded_index.get_document_frequency("cancer"),
                3
            )

    def test_rebuilding_index(self):
        new_documents = {
            "DOC-4": {
                "tokens": ["diabetes", "research"]
            }
        }

        self.index.build_index(new_documents)

        self.assertEqual(
            self.index.get_vocabulary(),
            {"diabetes", "research"}
        )

        self.assertEqual(self.index.total_documents, 1)

        self.assertEqual(
            self.index.get_documents("cancer"),
            set()
        )

        self.assertEqual(
            self.index.get_document_length("DOC-4"),
            2
        )


if __name__ == "__main__":
    unittest.main()
