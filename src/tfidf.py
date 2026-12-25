
import math

from src.preprocessing import preprocessor as default_preprocessor


class TFIDFRetriever:
    """
    TF-IDF ranked retrieval following Lecture 6, slides 13 and 22.

    TF weighting:
        1 + log10(tf)

    IDF weighting:
        log10(N / df)

    Term weight:
        (1 + log10(tf)) * log10(N / df)

    Retrieval score:
        Score(q, d) = sum(weight(t, d) for t in q AND d)

    This coursework formula does NOT use cosine similarity.
    """

    def __init__(self, index, text_preprocessor=None):

        self.index = index
        self.total_documents = index.total_documents

        if self.total_documents == 0:
            raise ValueError(
                "Cannot initialize TF-IDF with an empty index."
            )

        self.preprocessor = (
            text_preprocessor
            if text_preprocessor is not None
            else default_preprocessor
        )

        self._idf_cache = {}

    # --------------------------------------------------------
    # TERM FREQUENCY
    # --------------------------------------------------------

    def term_frequency(self, term, doc_id):
        """
        Return the raw frequency of a term in a document.
        """

        return self.index.get_term_frequency(term, doc_id)

    # --------------------------------------------------------
    # LOGARITHMIC TF WEIGHTING
    # --------------------------------------------------------

    def weighted_term_frequency(self, term, doc_id):
        """
        Calculate:

            1 + log10(tf)

        Return zero if the term does not occur in the document.
        """

        tf = self.term_frequency(term, doc_id)

        if tf <= 0:
            return 0.0

        return 1 + math.log10(tf)

    # --------------------------------------------------------
    # INVERSE DOCUMENT FREQUENCY
    # --------------------------------------------------------

    def inverse_document_frequency(self, term):
        """
        Calculate:

            log10(N / df)

        No smoothing is applied, following the lecture formula.
        """

        if term not in self._idf_cache:

            df = self.index.get_document_frequency(term)

            if df <= 0:
                self._idf_cache[term] = 0.0
            else:
                self._idf_cache[term] = math.log10(
                    self.total_documents / df
                )

        return self._idf_cache[term]

    # --------------------------------------------------------
    # TF-IDF TERM WEIGHT
    # --------------------------------------------------------

    def tf_idf(self, term, doc_id):
        """
        Calculate:

            (1 + log10(tf)) * log10(N / df)
        """

        tf_weight = self.weighted_term_frequency(
            term,
            doc_id
        )

        if tf_weight == 0:
            return 0.0

        idf_weight = self.inverse_document_frequency(term)

        return tf_weight * idf_weight

    # --------------------------------------------------------
    # RANKED RETRIEVAL
    # --------------------------------------------------------

    def search(self, query, top_k=10):
        """
        Rank documents using the coursework TF-IDF scoring formula.

        Score(q, d) = sum(w(t, d) for t in q intersection d)

        Query term frequency is not used in the scoring formula.
        Each distinct query term contributes once.

        Returns:
            List of (doc_id, score), sorted by descending score.
        """

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        if not isinstance(top_k, int) or isinstance(top_k, bool):
            raise ValueError("top_k must be an integer.")

        if top_k <= 0:
            raise ValueError(
                "top_k must be greater than zero."
            )

        # Apply the same preprocessing used for the index.
        query_terms = self.preprocessor.preprocess(query)

        if not query_terms:
            return []

        # The lecture formula sums over q intersection d.
        # Therefore, duplicate query terms contribute only once.
        unique_query_terms = set(query_terms)

        # Retrieve documents containing at least one query term.
        candidate_docs = set()

        for term in unique_query_terms:

            candidate_docs.update(
                self.index.get_documents(term)
            )

        results = []

        for doc_id in candidate_docs:

            score = 0.0

            for term in unique_query_terms:

                score += self.tf_idf(term, doc_id)

            if score > 0:
                results.append((doc_id, score))

        # Sort by descending score, then document ID.
        results.sort(
            key=lambda item: (-item[1], item[0])
        )

        return results[:top_k]
