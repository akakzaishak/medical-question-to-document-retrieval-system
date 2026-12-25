
import re
from pathlib import Path

from src.indexing import PositionalInvertedIndex
from src.preprocessing import preprocess_text


class BooleanSearcher:
    """
    Boolean retrieval over a positional inverted index.

    Supported operators:
        NOT > AND > OR

    Parentheses are supported.
    """

    def __init__(self, index):
        self.index = index
        self.all_documents = set(index.document_lengths.keys())
        self.position = 0

    def _tokenize_query(self, query):
        """Split a Boolean query into terms, operators, and parentheses."""
        raw_tokens = re.findall(
            r"\(|\)|[A-Za-z][A-Za-z0-9'-]*",
            query
        )

        tokens = []

        for token in raw_tokens:
            upper_token = token.upper()

            if upper_token in {"AND", "OR", "NOT"}:
                tokens.append(upper_token)
            else:
                tokens.append(token)

        return tokens

    def _peek(self, expected):
        """Check whether the current token matches the expected value."""
        return (
            self.position < len(self._current_tokens)
            and self._current_tokens[self.position] == expected
        )

    def _get_term_documents(self, term):
        """Return documents containing the preprocessed term."""
        processed = preprocess_text(term)

        if not processed:
            return set()

        result = set()

        for token in processed:
            result.update(self.index.get_documents(token))

        return result

    def _parse(self, tokens):
        """Evaluate using recursive descent with NOT > AND > OR."""
        self.position = 0
        self._current_tokens = tokens

        def parse_or():
            result = parse_and()

            while self._peek("OR"):
                self.position += 1
                right = parse_and()
                result = result | right

            return result

        def parse_and():
            result = parse_not()

            while self._peek("AND"):
                self.position += 1
                right = parse_not()
                result = result & right

            return result

        def parse_not():
            if self._peek("NOT"):
                self.position += 1
                return self.all_documents - parse_not()

            return parse_primary()

        def parse_primary():
            if self.position >= len(tokens):
                raise ValueError("Unexpected end of Boolean query.")

            token = tokens[self.position]

            if token == "(":
                self.position += 1
                result = parse_or()

                if not self._peek(")"):
                    raise ValueError("Missing closing parenthesis.")

                self.position += 1
                return result

            if token == ")" or token in {"AND", "OR"}:
                raise ValueError(f"Unexpected token: {token}")

            self.position += 1
            return self._get_term_documents(token)

        result = parse_or()

        if self.position < len(tokens):
            raise ValueError(
                f"Unexpected token: {tokens[self.position]}"
            )

        return result

    def search(self, query):
        """Execute a Boolean query and return matching document IDs."""
        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        tokens = self._tokenize_query(query)

        if not tokens:
            return set()

        return self._parse(tokens)


def load_boolean_searcher(index_path):
    """Load a saved index and create a BooleanSearcher."""
    index = PositionalInvertedIndex()
    index.load(Path(index_path))
    return BooleanSearcher(index)
