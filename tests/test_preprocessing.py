
import tempfile
import unittest
from pathlib import Path

from src.preprocessing import (
    TextPreprocessor,
    NFCORPUS_STOPWORDS,
    DEFAULT_STOPWORDS_PATH,
    load_stopwords,
    preprocess_text,
    preprocess_to_string,
)


class TestTextPreprocessor(unittest.TestCase):

    def setUp(self):
        self.processor = TextPreprocessor()

    # --------------------------------------------------------
    # Stopword resource tests
    # --------------------------------------------------------

    def test_stopword_file_exists(self):
        self.assertTrue(DEFAULT_STOPWORDS_PATH.is_file())

    def test_stopwords_are_loaded(self):
        self.assertGreater(len(NFCORPUS_STOPWORDS), 0)

    def test_stopwords_are_lowercase(self):
        for word in NFCORPUS_STOPWORDS:
            self.assertEqual(word, word.lower())

    def test_known_stopwords_are_loaded(self):
        self.assertIn("the", NFCORPUS_STOPWORDS)
        self.assertIn("about", NFCORPUS_STOPWORDS)
        self.assertIn("and", NFCORPUS_STOPWORDS)

    def test_custom_stopword_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stopwords.txt"
            path.write_text(
                "THE\nAbout\nAND\n",
                encoding="utf-8"
            )

            words = load_stopwords(path)

            self.assertEqual(
                words,
                {"the", "about", "and"}
            )

    def test_missing_stopword_file(self):
        with self.assertRaises(FileNotFoundError):
            load_stopwords(
                "nonexistent_stopwords_file.txt"
            )

    # --------------------------------------------------------
    # Tokenization tests
    # --------------------------------------------------------

    def test_tokenization(self):
        text = "The MEDICAL system, in 2024!"

        self.assertEqual(
            self.processor.tokenize(text),
            ["the", "medical", "system", "in"],
        )

    def test_punctuation_and_number_removal(self):
        text = "COVID-19 patients: 123 treatments!"

        self.assertEqual(
            self.processor.tokenize(text),
            ["covid", "patients", "treatments"],
        )

    # --------------------------------------------------------
    # Stopword removal tests
    # --------------------------------------------------------

    def test_stopword_removal(self):
        tokens = ["the", "patient", "is", "studying"]

        result = self.processor.remove_stopwords(tokens)

        self.assertNotIn("the", result)
        self.assertNotIn("is", result)
        self.assertIn("patient", result)
        self.assertIn("studying", result)

    def test_without_stopword_removal(self):
        processor = TextPreprocessor(
            remove_stopwords=False
        )

        tokens = ["the", "patient", "is", "studying"]

        self.assertEqual(
            processor.remove_stopwords(tokens),
            tokens
        )

    # --------------------------------------------------------
    # Stemming tests
    # --------------------------------------------------------

    def test_stemming(self):
        tokens = ["patients", "studying", "treatments"]

        self.assertEqual(
            self.processor.stem_tokens(tokens),
            ["patient", "studi", "treatment"],
        )

    # --------------------------------------------------------
    # Complete pipeline tests
    # --------------------------------------------------------

    def test_complete_pipeline(self):
        text = "The patients are studying medical treatments!"

        self.assertEqual(
            self.processor.preprocess(text),
            ["patient", "studi", "medic", "treatment"],
        )

    def test_complete_pipeline_without_stopwords(self):
        processor = TextPreprocessor(
            remove_stopwords=False
        )

        text = "The patients are studying medical treatments!"

        self.assertEqual(
            processor.preprocess(text),
            [
                "the",
                "patient",
                "are",
                "studi",
                "medic",
                "treatment",
            ],
        )

    # --------------------------------------------------------
    # String output tests
    # --------------------------------------------------------

    def test_preprocess_to_string(self):
        text = "Medical treatments for patients"

        self.assertEqual(
            self.processor.preprocess_to_string(text),
            "medic treatment patient",
        )

    def test_global_functions(self):
        text = "The patients are studying medical treatments!"

        self.assertEqual(
            preprocess_text(text),
            ["patient", "studi", "medic", "treatment"],
        )

        self.assertEqual(
            preprocess_to_string(text),
            "patient studi medic treatment",
        )

    # --------------------------------------------------------
    # Input validation tests
    # --------------------------------------------------------

    def test_invalid_input(self):
        with self.assertRaises(TypeError):
            self.processor.preprocess(123)

    def test_empty_input(self):
        self.assertEqual(
            self.processor.preprocess(""),
            [],
        )

    def test_whitespace_only_input(self):
        self.assertEqual(
            self.processor.preprocess("   \t\n  "),
            [],
        )


if __name__ == "__main__":
    unittest.main()
