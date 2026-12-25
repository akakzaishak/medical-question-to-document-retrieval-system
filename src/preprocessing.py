
import re
from pathlib import Path

from nltk.stem import PorterStemmer


# ============================================================
# 1. LOAD NFCORPUS STOPWORDS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_STOPWORDS_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "nfcorpus"
    / "nfcorpus"
    / "raw"
    / "stopwords.large"
)


def load_stopwords(stopwords_path=DEFAULT_STOPWORDS_PATH):
    """
    Load the stopword list supplied with NFCorpus.

    Each non-empty line represents one stopword.
    Entries are converted to lowercase to match tokenization.
    """

    path = Path(stopwords_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"NFCorpus stopword file not found: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        words = {
            line.strip().lower()
            for line in file
            if line.strip()
        }

    if not words:
        raise ValueError(
            f"The stopword file is empty: {path}"
        )

    return words


NFCORPUS_STOPWORDS = load_stopwords()


# ============================================================
# 2. TEXT PREPROCESSING CLASS
# ============================================================

class TextPreprocessor:

    def __init__(
        self,
        remove_stopwords=True,
        stopwords_path=None
    ):

        if stopwords_path is None:
            self.stopwords = NFCORPUS_STOPWORDS.copy()
        else:
            self.stopwords = load_stopwords(stopwords_path)

        self.stemmer = PorterStemmer()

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

        return [
            token
            for token in tokens
            if token.lower() not in self.stopwords
        ]

    # --------------------------------------------------------
    # Porter stemming
    # --------------------------------------------------------

    def stem_tokens(self, tokens):

        return [
            self.stemmer.stem(token)
            for token in tokens
        ]

    # --------------------------------------------------------
    # Complete preprocessing pipeline
    # --------------------------------------------------------

    def preprocess(self, text):

        # Step 1: Tokenization and lowercasing.
        tokens = self.tokenize(text)

        # Step 2: NFCorpus stopword removal.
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

preprocessor = TextPreprocessor(remove_stopwords=True)


# ============================================================
# 4. CONVENIENCE FUNCTIONS
# ============================================================

def preprocess_text(text):

    return preprocessor.preprocess(text)


def preprocess_to_string(text):

    return preprocessor.preprocess_to_string(text)
