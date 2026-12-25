
import json
from pathlib import Path
from collections import defaultdict


class PositionalInvertedIndex:
    """
    Positional inverted index.

    Structure:
        term -> document_id -> list of positions

    Example:
        {
            "cancer": {
                "MED-10": [1, 4],
                "MED-25": [0]
            }
        }
    """

    def __init__(self):
        self.index = defaultdict(lambda: defaultdict(list))
        self.document_lengths = {}
        self.document_frequency = {}
        self.total_documents = 0

    def build_index(self, documents):
        """
        Build the positional inverted index.

        Parameters:
            documents: Dictionary containing processed documents.
                       Each document must have a 'tokens' field.
        """

        self.index.clear()
        self.document_lengths.clear()

        self.total_documents = len(documents)

        for doc_id, document in documents.items():

            tokens = document["tokens"]

            self.document_lengths[doc_id] = len(tokens)

            for position, token in enumerate(tokens):
                self.index[token][doc_id].append(position)

        # Document frequency: number of documents containing each term.
        self.document_frequency = {
            term: len(postings)
            for term, postings in self.index.items()
        }

        return self

    def get_postings(self, term):
        """
        Return the documents and positions for a term.
        """

        return self.index.get(term, {})

    def get_documents(self, term):
        """
        Return the set of documents containing a term.
        """

        return set(self.index.get(term, {}).keys())

    def get_document_frequency(self, term):
        """
        Return the number of documents containing a term.
        """

        return self.document_frequency.get(term, 0)

    def get_term_frequency(self, term, doc_id):
        """
        Return the number of occurrences of a term in a document.
        """

        return len(
            self.index.get(term, {}).get(doc_id, [])
        )

    def get_document_length(self, doc_id):
        """
        Return the number of processed tokens in a document.
        """

        return self.document_lengths.get(doc_id, 0)

    def get_vocabulary(self):
        """
        Return all unique indexed terms.
        """

        return set(self.index.keys())

    def get_statistics(self):
        """
        Return basic index statistics.
        """

        total_tokens = sum(self.document_lengths.values())

        return {
            "total_documents": self.total_documents,
            "vocabulary_size": len(self.index),
            "total_tokens": total_tokens,
            "average_document_length": (
                total_tokens / self.total_documents
                if self.total_documents else 0
            ),
            "total_postings": sum(
                len(postings)
                for postings in self.index.values()
            )
        }

    def save(self, output_path):
        """
        Save the index as JSON.
        """

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        serializable_index = {
            term: {
                doc_id: positions
                for doc_id, positions in postings.items()
            }
            for term, postings in self.index.items()
        }

        data = {
            "index": serializable_index,
            "document_lengths": self.document_lengths,
            "document_frequency": self.document_frequency,
            "total_documents": self.total_documents
        }

        with output_path.open("w", encoding="utf-8") as file:
            json.dump(data, file)

    def load(self, input_path):
        """
        Load an index from a JSON file.
        """

        with Path(input_path).open("r", encoding="utf-8") as file:
            data = json.load(file)

        self.index = defaultdict(
            lambda: defaultdict(list)
        )

        for term, postings in data["index"].items():
            for doc_id, positions in postings.items():
                self.index[term][doc_id] = positions

        self.document_lengths = data["document_lengths"]
        self.document_frequency = data["document_frequency"]
        self.total_documents = data["total_documents"]

        return self


def build_index_from_file(input_path):
    """
    Load processed documents and build their positional index.
    """

    with Path(input_path).open("r", encoding="utf-8") as file:
        documents = json.load(file)

    index = PositionalInvertedIndex()
    index.build_index(documents)

    return index
