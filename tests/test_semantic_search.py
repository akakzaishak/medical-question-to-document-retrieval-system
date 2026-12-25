
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from src.semantic_search import SemanticSearcher


class TestSemanticSearcher(unittest.TestCase):

    def setUp(self):
        self.documents = {
            "DOC-1": {
                "title": "Breast cancer treatment",
                "abstract": "Treatment options for breast cancer."
            },
            "DOC-2": {
                "title": "Diabetes management",
                "abstract": "Insulin and blood glucose management."
            },
            "DOC-3": {
                "title": "",
                "abstract": "",
                "tokens": ["medical", "research", "study"]
            }
        }

        self.document_embeddings = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0]
            ],
            dtype=np.float32
        )

        self.mock_model = MagicMock()

        self.mock_model.encode.side_effect = [
            self.document_embeddings,
            np.array([1.0, 0.0, 0.0], dtype=np.float32)
        ]

        self.model_patcher = patch(
            "src.semantic_search.SentenceTransformer",
            return_value=self.mock_model
        )

        self.mock_transformer = self.model_patcher.start()

        self.addCleanup(self.model_patcher.stop)

        self.searcher = SemanticSearcher(
            self.documents,
            model_name="test-model",
            device="cpu"
        )

    def test_initialization_loads_model(self):
        self.mock_transformer.assert_called_once_with(
            "test-model",
            device="cpu"
        )

    def test_document_ids_preserve_input_order(self):
        self.assertEqual(
            self.searcher.document_ids,
            ["DOC-1", "DOC-2", "DOC-3"]
        )

    def test_document_embeddings_shape(self):
        self.assertEqual(
            self.searcher.document_embeddings.shape,
            (3, 3)
        )

    def test_document_text_extraction(self):
        self.assertEqual(
            self.searcher.document_texts[0],
            "Breast cancer treatment. Treatment options for breast cancer."
        )

    def test_document_text_uses_title_and_abstract(self):
        self.assertEqual(
            self.searcher.document_texts[1],
            "Diabetes management. Insulin and blood glucose management."
        )

    def test_document_text_falls_back_to_tokens(self):
        self.assertEqual(
            self.searcher.document_texts[2],
            "medical research study"
        )

    def test_embedding_generation_uses_normalization(self):
        first_call = self.mock_model.encode.call_args_list[0]

        self.assertEqual(
            first_call.kwargs["batch_size"],
            32
        )

        self.assertTrue(
            first_call.kwargs["convert_to_numpy"]
        )

        self.assertTrue(
            first_call.kwargs["normalize_embeddings"]
        )

    def test_search_returns_expected_number_of_results(self):
        results = self.searcher.search(
            "breast cancer treatment",
            top_k=2
        )

        self.assertEqual(len(results), 2)

    def test_search_returns_document_ids_and_scores(self):
        results = self.searcher.search(
            "breast cancer treatment",
            top_k=3
        )

        self.assertEqual(
            results[0],
            ("DOC-1", 1.0)
        )

        self.assertEqual(
            results[1][0],
            "DOC-2"
        )

        self.assertAlmostEqual(results[1][1], 0.0)

    def test_search_ranks_documents_by_similarity(self):
        results = self.searcher.search(
            "breast cancer treatment",
            top_k=3
        )

        self.assertEqual(
            [doc_id for doc_id, _ in results],
            ["DOC-1", "DOC-2", "DOC-3"]
        )

    def test_search_scores_are_cosine_similarities(self):
        results = self.searcher.search(
            "breast cancer treatment",
            top_k=3
        )

        for _, score in results:
            self.assertGreaterEqual(score, -1.0)
            self.assertLessEqual(score, 1.0)

    def test_search_returns_all_documents_when_top_k_is_large(self):
        results = self.searcher.search(
            "breast cancer treatment",
            top_k=100
        )

        self.assertEqual(len(results), 3)

    def test_search_rejects_empty_query(self):
        for query in ["", " ", "\t", "\n"]:
            with self.subTest(query=query):
                with self.assertRaises(ValueError):
                    self.searcher.search(query)

    def test_search_rejects_zero_top_k(self):
        with self.assertRaises(ValueError):
            self.searcher.search("cancer", top_k=0)

    def test_search_rejects_negative_top_k(self):
        with self.assertRaises(ValueError):
            self.searcher.search("cancer", top_k=-1)

    def test_search_rejects_non_integer_top_k(self):
        invalid_values = [1.5, "5", None, True]

        for value in invalid_values:
            with self.subTest(top_k=value):
                with self.assertRaises(ValueError):
                    self.searcher.search(
                        "cancer",
                        top_k=value
                    )

    def test_search_encodes_query(self):
        self.searcher.search(
            "breast cancer treatment",
            top_k=2
        )

        query_call = self.mock_model.encode.call_args_list[1]

        self.assertEqual(
            query_call.args[0],
            "breast cancer treatment"
        )

        self.assertTrue(
            query_call.kwargs["normalize_embeddings"]
        )

    def test_empty_documents_are_rejected(self):
        with self.assertRaises(ValueError):
            SemanticSearcher({})

    def test_embedding_persistence(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = (
                Path(temporary_directory) / "embeddings.npz"
            )

            self.searcher.save_embeddings(output_path)

            self.assertTrue(output_path.exists())

            loaded = SemanticSearcher.load_embeddings(
                output_path
            )

            self.assertEqual(
                loaded["document_ids"],
                self.searcher.document_ids
            )

            self.assertEqual(
                loaded["model_name"],
                "test-model"
            )

            np.testing.assert_array_equal(
                loaded["embeddings"],
                self.searcher.document_embeddings
            )

    def test_embedding_persistence_creates_parent_directories(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = (
                Path(temporary_directory)
                / "nested"
                / "folder"
                / "embeddings.npz"
            )

            self.searcher.save_embeddings(output_path)

            self.assertTrue(output_path.exists())


if __name__ == "__main__":
    unittest.main()
