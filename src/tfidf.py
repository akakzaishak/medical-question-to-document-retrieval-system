
import math
from collections import Counter

from src.preprocessing import preprocessor as default_preprocessor


class TFIDFRetriever:
    """
    TF-IDF ranked retrieval using full document-vector normalization.

    TF  = raw term frequency
    IDF = log((N + 1) / (DF + 1)) + 1

    Ranking uses cosine similarity between the query vector
    and the complete document vector.

    The preprocessor can be configured to enable or disable
    stopword removal. It must match the preprocessing used
    to build the corresponding index.
    """

    def __init__(self, index, text_preprocessor=None):

        self.index = index
        self.total_documents = index.total_documents

        if self.total_documents == 0:
            raise ValueError(
                "Cannot initialize TF-IDF with an empty index."
            )

        # Use the default preprocessor unless another one is supplied.
        self.preprocessor = (
            text_preprocessor
            if text_preprocessor is not None
            else default_preprocessor
        )

        self._idf_cache = {}
        self._document_norms = {}

        self._build_document_norms()

    # --------------------------------------------------------
    # TERM FREQUENCY
    # --------------------------------------------------------

    def term_frequency(self, term, doc_id):

        return self.index.get_term_frequency(term, doc_id)

    # --------------------------------------------------------
    # INVERSE DOCUMENT FREQUENCY
    # --------------------------------------------------------

    def inverse_document_frequency(self, term):

        if term not in self._idf_cache:

            df = self.index.get_document_frequency(term)

            self._idf_cache[term] = (
                math.log(
                    (self.total_documents + 1) / (df + 1)
                ) + 1
            )

        return self._idf_cache[term]

    # --------------------------------------------------------
    # TF-IDF WEIGHT
    # --------------------------------------------------------

    def tf_idf(self, term, doc_id):

        tf = self.term_frequency(term, doc_id)

        if tf == 0:
            return 0.0

        return tf * self.inverse_document_frequency(term)

    # --------------------------------------------------------
    # DOCUMENT VECTOR NORMALIZATION
    # --------------------------------------------------------

    def _build_document_norms(self):

        squared_norms = {
            doc_id: 0.0
            for doc_id in self.index.document_lengths
        }

        # Include every term in each document.
        for term, postings in self.index.index.items():

            idf = self.inverse_document_frequency(term)

            for doc_id, positions in postings.items():

                tf = len(positions)
                weight = tf * idf

                squared_norms[doc_id] += weight ** 2

        self._document_norms = {
            doc_id: math.sqrt(value)
            for doc_id, value in squared_norms.items()
        }

    # --------------------------------------------------------
    # RANKED RETRIEVAL
    # --------------------------------------------------------

    def search(self, query, top_k=10):

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        if not isinstance(top_k, int) or isinstance(top_k, bool):
            raise ValueError("top_k must be an integer.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        # Preprocess the query using the same configuration
        # that was used to build the index.
        query_terms = self.preprocessor.preprocess(query)

        if not query_terms:
            return []

        query_tf = Counter(query_terms)

        query_vector = {
            term: frequency * self.inverse_document_frequency(term)
            for term, frequency in query_tf.items()
        }

        query_norm = math.sqrt(
            sum(weight ** 2 for weight in query_vector.values())
        )

        if query_norm == 0:
            return []

        # Retrieve documents containing at least one query term.
        candidate_docs = set()

        for term in query_vector:

            candidate_docs.update(
                self.index.get_documents(term)
            )

        results = []

        for doc_id in candidate_docs:

            dot_product = 0.0

            for term, query_weight in query_vector.items():

                document_weight = self.tf_idf(term, doc_id)

                dot_product += (
                    query_weight * document_weight
                )

            document_norm = self._document_norms.get(
                doc_id, 0.0
            )

            if document_norm == 0:
                continue

            score = dot_product / (
                query_norm * document_norm
            )

            if score > 0:
                results.append((doc_id, score))

        # Sort by descending score, then document ID.
        results.sort(
            key=lambda item: (-item[1], item[0])
        )

        return results[:top_k]
