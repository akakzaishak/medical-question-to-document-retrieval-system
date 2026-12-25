
from src.indexing import PositionalInvertedIndex
from src.preprocessing import preprocess_text


class PhraseSearcher:
    """
    Exact phrase retrieval using positional inverted index.

    A document matches when all phrase terms occur consecutively
    and in the same order.
    """

    def __init__(self, index):
        self.index = index

    def search(self, phrase):
        """Return document IDs containing the exact processed phrase."""

        if not phrase or not phrase.strip():
            raise ValueError("Phrase cannot be empty.")

        terms = preprocess_text(phrase)

        if not terms:
            return set()

        # Start with documents containing the first term.
        first_postings = self.index.get_postings(terms[0])
        candidate_docs = set(first_postings.keys())

        # Intersect with documents containing every other term.
        for term in terms[1:]:
            candidate_docs &= self.index.get_documents(term)

        results = set()

        # Verify consecutive positions in each candidate document.
        for doc_id in candidate_docs:
            first_positions = first_postings[doc_id]

            for start_position in first_positions:
                match = True

                for offset, term in enumerate(terms[1:], start=1):
                    positions = self.index.get_postings(term).get(doc_id, [])

                    if start_position + offset not in positions:
                        match = False
                        break

                if match:
                    results.add(doc_id)
                    break

        return results
