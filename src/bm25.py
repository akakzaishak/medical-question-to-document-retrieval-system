import math
from collections import Counter

from src.preprocessing import preprocess_text


class BM25Retriever:
    """
    BM25 (Okapi BM25) ranked retrieval.

    Parameters:
        k1: Controls term-frequency saturation.
        b: Controls document-length normalization.
    """

    def __init__(self, index, k1=1.5, b=0.75):
        if not isinstance(k1, (int, float)) or isinstance(k1, bool) or k1 <= 0:
            raise ValueError("k1 must be a positive number.")

        if not isinstance(b, (int, float)) or isinstance(b, bool) or not 0 <= b <= 1:
            raise ValueError("b must be between 0 and 1.")

        self.index = index
        self.k1 = float(k1)
        self.b = float(b)

        self.total_documents = index.total_documents

        if self.total_documents == 0:
            raise ValueError("Cannot initialize BM25 with an empty index.")

        self.average_document_length = (
            sum(index.document_lengths.values()) / self.total_documents
        )

        if self.average_document_length <= 0:
            raise ValueError("Average document length must be positive.")

        self._idf_cache = {}

    def inverse_document_frequency(self, term):
        """
        BM25 IDF with positive-score smoothing:
        log(1 + (N - DF + 0.5) / (DF + 0.5))
        """
        if term not in self._idf_cache:
            df = self.index.get_document_frequency(term)

            self._idf_cache[term] = math.log(
                1 + (
                    self.total_documents - df + 0.5
                ) / (df + 0.5)
            )

        return self._idf_cache[term]

    def term_score(self, term, doc_id, query_frequency=1):
        tf = self.index.get_term_frequency(term, doc_id)

        if tf == 0:
            return 0.0

        doc_length = self.index.get_document_length(doc_id)

        length_normalization = (
            1 - self.b
            + self.b * doc_length / self.average_document_length
        )

        denominator = tf + self.k1 * length_normalization

        score = (
            self.inverse_document_frequency(term)
            * (tf * (self.k1 + 1))
            / denominator
        )

        return score * query_frequency

    def search(self, query, top_k=10):
        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        if not isinstance(top_k, int) or isinstance(top_k, bool):
            raise ValueError("top_k must be an integer.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        query_terms = preprocess_text(query)

        if not query_terms:
            return []

        query_frequencies = Counter(query_terms)

        candidate_docs = set()

        for term in query_frequencies:
            candidate_docs.update(self.index.get_documents(term))

        results = []

        for doc_id in candidate_docs:
            score = 0.0

            for term, frequency in query_frequencies.items():
                score += self.term_score(
                    term,
                    doc_id,
                    query_frequency=frequency
                )

            if score > 0:
                results.append((doc_id, score))

        results.sort(key=lambda item: (-item[1], item[0]))

        return results[:top_k]
