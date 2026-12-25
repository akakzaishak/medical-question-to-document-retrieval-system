import unittest

from src.preprocessing import (
    TextPreprocessor,
    preprocess_text,
    preprocess_to_string,
)


class TestTextPreprocessor(unittest.TestCase):

    def setUp(self):
        self.processor = TextPreprocessor()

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

    def test_stopword_removal(self):
        processor = TextPreprocessor(remove_stopwords=True)
        tokens = ["the", "patient", "is", "studying"]
        self.assertEqual(
            processor.remove_stopwords(tokens),
            ["patient", "studying"],
        )

    def test_without_stopword_removal(self):
        processor = TextPreprocessor(remove_stopwords=False)
        tokens = ["the", "patient", "is", "studying"]
        self.assertEqual(processor.remove_stopwords(tokens), tokens)

    def test_stemming(self):
        tokens = ["patients", "studying", "treatments"]
        self.assertEqual(
            self.processor.stem_tokens(tokens),
            ["patient", "studi", "treatment"],
        )

    def test_complete_pipeline(self):
        text = "The patients are studying medical treatments!"
        self.assertEqual(
            self.processor.preprocess(text),
            ["patient", "studi", "medic", "treatment"],
        )

    def test_complete_pipeline_without_stopwords(self):
        processor = TextPreprocessor(remove_stopwords=False)
        text = "The patients are studying medical treatments!"
        self.assertEqual(
            processor.preprocess(text),
            ["the", "patient", "are", "studi", "medic", "treatment"],
        )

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

    def test_invalid_input(self):
        with self.assertRaises(TypeError):
            self.processor.preprocess(123)

    def test_empty_input(self):
        self.assertEqual(self.processor.preprocess(""), [])

    def test_whitespace_only_input(self):
        self.assertEqual(
            self.processor.preprocess("   \t\n  "),
            [],
        )


if __name__ == "__main__":
    unittest.main()


# from src.preprocessing import (
#     TextPreprocessor,
#     preprocess_text,
#     preprocess_to_string,
# )


# # ============================================================
# # 1. TEST TOKENIZATION
# # ============================================================

# def test_tokenization():

#     processor = TextPreprocessor()

#     text = "The MEDICAL system, in 2024!"

#     result = processor.tokenize(text)

#     expected = [
#         "the",
#         "medical",
#         "system",
#         "in",
#     ]

#     assert result == expected

#     print("[PASS] Tokenization and lowercasing")


# # ============================================================
# # 2. TEST PUNCTUATION AND NUMBER REMOVAL
# # ============================================================

# def test_punctuation_and_numbers():

#     processor = TextPreprocessor()

#     text = "COVID-19 patients: 123 treatments!"

#     result = processor.tokenize(text)

#     expected = [
#         "covid",
#         "patients",
#         "treatments",
#     ]

#     assert result == expected

#     print("[PASS] Punctuation and number removal")


# # ============================================================
# # 3. TEST STOPWORD REMOVAL
# # ============================================================

# def test_stopword_removal():

#     processor = TextPreprocessor(
#         remove_stopwords=True
#     )

#     tokens = [
#         "the",
#         "patient",
#         "is",
#         "studying",
#     ]

#     result = processor.remove_stopwords(tokens)

#     expected = [
#         "patient",
#         "studying",
#     ]

#     assert result == expected

#     print("[PASS] Stopword removal")


# # ============================================================
# # 4. TEST DISABLING STOPWORD REMOVAL
# # ============================================================

# def test_without_stopword_removal():

#     processor = TextPreprocessor(
#         remove_stopwords=False
#     )

#     tokens = [
#         "the",
#         "patient",
#         "is",
#         "studying",
#     ]

#     result = processor.remove_stopwords(tokens)

#     assert result == tokens

#     print("[PASS] Stopword removal can be disabled")


# # ============================================================
# # 5. TEST PORTER STEMMING
# # ============================================================

# def test_stemming():

#     processor = TextPreprocessor()

#     tokens = [
#         "patients",
#         "studying",
#         "treatments",
#     ]

#     result = processor.stem_tokens(tokens)

#     expected = [
#         "patient",
#         "studi",
#         "treatment",
#     ]

#     assert result == expected

#     print("[PASS] Porter stemming")


# # ============================================================
# # 6. TEST COMPLETE PREPROCESSING PIPELINE
# # ============================================================

# def test_complete_pipeline():

#     processor = TextPreprocessor(
#         remove_stopwords=True
#     )

#     text = "The patients are studying medical treatments!"

#     result = processor.preprocess(text)

#     expected = [
#         "patient",
#         "studi",
#         "medic",
#         "treatment",
#     ]

#     assert result == expected

#     print("[PASS] Complete preprocessing pipeline")


# # ============================================================
# # 7. TEST PIPELINE WITHOUT STOPWORD REMOVAL
# # ============================================================

# def test_complete_pipeline_without_stopwords():

#     processor = TextPreprocessor(
#         remove_stopwords=False
#     )

#     text = "The patients are studying medical treatments!"

#     result = processor.preprocess(text)

#     expected = [
#         "the",
#         "patient",
#         "are",
#         "studi",
#         "medic",
#         "treatment",
#     ]

#     assert result == expected

#     print("[PASS] Complete pipeline without stopword removal")


# # ============================================================
# # 8. TEST STRING OUTPUT
# # ============================================================

# def test_preprocess_to_string():

#     processor = TextPreprocessor()

#     text = "Medical treatments for patients"

#     result = processor.preprocess_to_string(text)

#     expected = "medic treatment patient"

#     assert result == expected

#     print("[PASS] Preprocessed string output")


# # ============================================================
# # 9. TEST GLOBAL CONVENIENCE FUNCTIONS
# # ============================================================

# def test_global_functions():

#     text = "The patients are studying medical treatments!"

#     tokens = preprocess_text(text)

#     processed_string = preprocess_to_string(text)

#     assert tokens == [
#         "patient",
#         "studi",
#         "medic",
#         "treatment",
#     ]

#     assert processed_string == "patient studi medic treatment"

#     print("[PASS] Global convenience functions")


# # ============================================================
# # 10. TEST INVALID INPUT
# # ============================================================

# def test_invalid_input():

#     processor = TextPreprocessor()

#     try:

#         processor.preprocess(123)

#     except TypeError:

#         pass

#     else:

#         raise AssertionError(
#             "Expected TypeError for non-string input."
#         )

#     print("[PASS] Invalid input validation")


# # ============================================================
# # 11. RUN ALL TESTS
# # ============================================================

# def main():

#     print("=" * 65)
#     print("          MEDIR - PREPROCESSING UNIT TESTS")
#     print("=" * 65)

#     test_tokenization()
#     test_punctuation_and_numbers()
#     test_stopword_removal()
#     test_without_stopword_removal()
#     test_stemming()
#     test_complete_pipeline()
#     test_complete_pipeline_without_stopwords()
#     test_preprocess_to_string()
#     test_global_functions()
#     test_invalid_input()

#     print("\n" + "=" * 65)
#     print("ALL PREPROCESSING TESTS PASSED SUCCESSFULLY!")
#     print("=" * 65)


# if __name__ == "__main__":
#     main()
