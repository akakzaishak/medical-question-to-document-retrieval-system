
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.dataset_loader import (
    load_documents,
    load_queries,
    load_qrels,
    load_raw_documents,
    load_split,
    print_dataset_statistics,
)


class TestDatasetLoader(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.dataset_dir = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def write_file(self, filename, content):
        file_path = self.dataset_dir / filename
        file_path.write_text(content, encoding="utf-8")
        return file_path

    # --------------------------------------------------------
    # DOCUMENT LOADING
    # --------------------------------------------------------

    def test_load_documents(self):
        self.write_file(
            "train.docs",
            "DOC-1\tCancer treatment\n"
            "DOC-2\tMedical research\n",
        )

        with patch("src.dataset_loader.DATASET_DIR", self.dataset_dir):
            documents = load_documents("train")

        self.assertEqual(len(documents), 2)
        self.assertEqual(documents["DOC-1"], "Cancer treatment")
        self.assertEqual(documents["DOC-2"], "Medical research")

    def test_load_documents_duplicate_id(self):
        self.write_file(
            "train.docs",
            "DOC-1\tFirst document\n"
            "DOC-1\tSecond document\n",
        )

        with patch("src.dataset_loader.DATASET_DIR", self.dataset_dir):
            with self.assertRaisesRegex(ValueError, "Duplicate document ID"):
                load_documents("train")

    def test_load_documents_invalid_format(self):
        self.write_file(
            "train.docs",
            "DOC-1\tValid document\n"
            "INVALID LINE\n",
        )

        with patch("src.dataset_loader.DATASET_DIR", self.dataset_dir):
            with self.assertRaisesRegex(ValueError, "Invalid document format"):
                load_documents("train")

    # --------------------------------------------------------
    # QUERY LOADING
    # --------------------------------------------------------

    def test_load_queries(self):
        self.write_file(
            "train.titles.queries",
            "Q-1\tCancer treatment\n"
            "Q-2\tMedical research\n",
        )

        with patch("src.dataset_loader.DATASET_DIR", self.dataset_dir):
            queries = load_queries("train", "titles")

        self.assertEqual(len(queries), 2)
        self.assertEqual(queries["Q-1"], "Cancer treatment")
        self.assertEqual(queries["Q-2"], "Medical research")

    def test_load_queries_duplicate_id(self):
        self.write_file(
            "train.titles.queries",
            "Q-1\tFirst query\n"
            "Q-1\tSecond query\n",
        )

        with patch("src.dataset_loader.DATASET_DIR", self.dataset_dir):
            with self.assertRaisesRegex(ValueError, "Duplicate query ID"):
                load_queries("train", "titles")

    def test_load_queries_invalid_format(self):
        self.write_file(
            "train.titles.queries",
            "Q-1\tValid query\n"
            "INVALID LINE\n",
        )

        with patch("src.dataset_loader.DATASET_DIR", self.dataset_dir):
            with self.assertRaisesRegex(ValueError, "Invalid query format"):
                load_queries("train", "titles")

    # --------------------------------------------------------
    # RELEVANCE JUDGMENT LOADING
    # --------------------------------------------------------

    def test_load_qrels(self):
        self.write_file(
            "train.2-1-0.qrel",
            "Q-1 0 DOC-1 2\n"
            "Q-1 0 DOC-2 1\n"
            "Q-2 0 DOC-3 0\n",
        )

        with patch("src.dataset_loader.DATASET_DIR", self.dataset_dir):
            qrels = load_qrels("train")

        self.assertEqual(len(qrels), 2)
        self.assertEqual(qrels["Q-1"]["DOC-1"], 2)
        self.assertEqual(qrels["Q-1"]["DOC-2"], 1)
        self.assertEqual(qrels["Q-2"]["DOC-3"], 0)

    def test_load_qrels_invalid_format(self):
        self.write_file(
            "train.2-1-0.qrel",
            "Q-1 0 DOC-1 2\n"
            "INVALID LINE\n",
        )

        with patch("src.dataset_loader.DATASET_DIR", self.dataset_dir):
            with self.assertRaisesRegex(ValueError, "Invalid qrel format"):
                load_qrels("train")

    # --------------------------------------------------------
    # RAW DOCUMENT LOADING
    # --------------------------------------------------------

    def test_load_raw_documents(self):
        raw_file = self.write_file(
            "doc_dump.txt",
            "DOC-1\thttps://example.com\tCancer research\t"
            "Medical research abstract.\n",
        )

        with patch("src.dataset_loader.RAW_DOCUMENTS_FILE", raw_file):
            documents = load_raw_documents()

        self.assertEqual(len(documents), 1)
        self.assertEqual(
            documents["DOC-1"]["url"],
            "https://example.com",
        )
        self.assertEqual(
            documents["DOC-1"]["title"],
            "Cancer research",
        )
        self.assertEqual(
            documents["DOC-1"]["abstract"],
            "Medical research abstract.",
        )

    def test_load_raw_documents_duplicate_id(self):
        raw_file = self.write_file(
            "doc_dump.txt",
            "DOC-1\thttps://example.com\tTitle 1\tAbstract 1\n"
            "DOC-1\thttps://example.com\tTitle 2\tAbstract 2\n",
        )

        with patch("src.dataset_loader.RAW_DOCUMENTS_FILE", raw_file):
            with self.assertRaisesRegex(ValueError, "Duplicate raw document ID"):
                load_raw_documents()

    def test_load_raw_documents_invalid_format(self):
        raw_file = self.write_file(
            "doc_dump.txt",
            "DOC-1\thttps://example.com\tTitle\tAbstract\n"
            "INVALID LINE\n",
        )

        with patch("src.dataset_loader.RAW_DOCUMENTS_FILE", raw_file):
            with self.assertRaisesRegex(ValueError, "Invalid raw document format"):
                load_raw_documents()

    # --------------------------------------------------------
    # DATASET SPLIT LOADING
    # --------------------------------------------------------

    def test_load_split(self):
        self.write_file("train.docs", "DOC-1\tCancer treatment\n")
        self.write_file("train.all.queries", "Q-1\tCancer\n")
        self.write_file("train.2-1-0.qrel", "Q-1 0 DOC-1 2\n")

        with patch("src.dataset_loader.DATASET_DIR", self.dataset_dir):
            data = load_split("train")

        self.assertEqual(set(data.keys()), {"documents", "queries", "qrels"})
        self.assertIn("DOC-1", data["documents"])
        self.assertIn("Q-1", data["queries"])
        self.assertEqual(data["qrels"]["Q-1"]["DOC-1"], 2)

    def test_load_split_invalid_name(self):
        with self.assertRaisesRegex(ValueError, "Split must be"):
            load_split("invalid")

    # --------------------------------------------------------
    # REAL NFCORPUS INTEGRATION TESTS
    # --------------------------------------------------------

    def test_real_dataset_splits(self):
        for split in ("train", "dev", "test"):
            with self.subTest(split=split):
                data = load_split(split)

                self.assertTrue(data["documents"])
                self.assertTrue(data["queries"])
                self.assertTrue(data["qrels"])

                self.assertTrue(
                    all(isinstance(key, str) for key in data["documents"])
                )
                self.assertTrue(
                    all(isinstance(value, str) for value in data["documents"].values())
                )
                self.assertTrue(
                    all(isinstance(key, str) for key in data["queries"])
                )

    def test_real_raw_documents(self):
        documents = load_raw_documents()

        self.assertTrue(documents)

        first_document = next(iter(documents.values()))

        self.assertIn("url", first_document)
        self.assertIn("title", first_document)
        self.assertIn("abstract", first_document)

    def test_print_dataset_statistics(self):
        with patch("src.dataset_loader.load_split") as mocked_load_split:
            mocked_load_split.side_effect = [
                {
                    "documents": {"DOC-1": "text"},
                    "queries": {"Q-1": "query"},
                    "qrels": {"Q-1": {"DOC-1": 2}},
                }
            ] * 3

            with self.assertNoLogs():
                print_dataset_statistics()

            self.assertEqual(mocked_load_split.call_count, 3)


if __name__ == "__main__":
    unittest.main()
