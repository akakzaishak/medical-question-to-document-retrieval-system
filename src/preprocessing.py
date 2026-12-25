
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer


# ============================================================
# 1. LOAD ENGLISH STOPWORDS
# ============================================================

try:
    ENGLISH_STOPWORDS = set(stopwords.words("english"))

except LookupError:
    nltk.download("stopwords")
    ENGLISH_STOPWORDS = set(stopwords.words("english"))


# ============================================================
# 2. TEXT PREPROCESSING CLASS
# ============================================================

class TextPreprocessor:

    def __init__(self, remove_stopwords=True):

        self.stopwords = ENGLISH_STOPWORDS
        self.stemmer = PorterStemmer()

        # Enable or disable stopword removal.
        self.remove_stopwords_enabled = remove_stopwords

    # --------------------------------------------------------
    # Tokenization and lowercasing
    # --------------------------------------------------------

    def tokenize(self, text):

        if not isinstance(text, str):
            raise TypeError("Input text must be a string.")

        text = text.lower()

        # Extract alphabetic tokens.
        # Punctuation and numbers are excluded.
        tokens = re.findall(r"[a-z]+", text)

        return tokens

    # --------------------------------------------------------
    # Stopword removal
    # --------------------------------------------------------

    def remove_stopwords(self, tokens):

        if not self.remove_stopwords_enabled:
            return tokens

        processed_tokens = []

        for token in tokens:

            if token not in self.stopwords:
                processed_tokens.append(token)

        return processed_tokens

    # --------------------------------------------------------
    # Porter stemming
    # --------------------------------------------------------

    def stem_tokens(self, tokens):

        processed_tokens = []

        for token in tokens:

            stemmed_token = self.stemmer.stem(token)

            processed_tokens.append(stemmed_token)

        return processed_tokens

    # --------------------------------------------------------
    # Complete preprocessing pipeline
    # --------------------------------------------------------

    def preprocess(self, text):

        # Step 1: Tokenization.
        tokens = self.tokenize(text)

        # Step 2: Stopword removal.
        tokens = self.remove_stopwords(tokens)

        # Step 3: Porter stemming.
        tokens = self.stem_tokens(tokens)

        return tokens

    # --------------------------------------------------------
    # Return processed tokens as a string
    # --------------------------------------------------------

    def preprocess_to_string(self, text):

        tokens = self.preprocess(text)

        return " ".join(tokens)


# ============================================================
# 3. CREATE DEFAULT PREPROCESSOR
# ============================================================

# Stopword removal is enabled by default.
preprocessor = TextPreprocessor(remove_stopwords=True)


# ============================================================
# 4. CONVENIENCE FUNCTIONS
# ============================================================

def preprocess_text(text):

    return preprocessor.preprocess(text)


def preprocess_to_string(text):

    return preprocessor.preprocess_to_string(text)
