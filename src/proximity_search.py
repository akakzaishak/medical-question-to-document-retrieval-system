
from src.indexing import PositionalInvertedIndex
from src.preprocessing import preprocess_text


class ProximitySearcher:
    """
    Proximity retrieval using a positional inverted index.

    Finds documents where query terms occur within a specified
    maximum positional distance.

    Example:
        search("cancer treatment", 3)
    """

    def __init__(self, index):
        self.index = index

    def search(self, query, max_distance=5):
        """
        Return documents containing all query terms within
        max_distance positions of one another.

        Distance is measured as the difference between the
        first and last matched term positions.
        """

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        if not isinstance(max_distance, int) or isinstance(max_distance, bool):
            raise ValueError("max_distance must be an integer.")

        if max_distance < 0:
            raise ValueError("max_distance cannot be negative.")

        terms = preprocess_text(query)

        if not terms:
            return set()

        # A single term does not require a proximity condition.
        if len(terms) == 1:
            return self.index.get_documents(terms[0])

        # Retrieve positional postings for every query term.
        postings = []

        for term in terms:
            term_postings = self.index.get_postings(term)

            if not term_postings:
                return set()

            postings.append(term_postings)

        # Only documents containing every query term are candidates.
        candidate_docs = set(postings[0].keys())

        for term_postings in postings[1:]:
            candidate_docs &= set(term_postings.keys())

        results = set()

        for doc_id in candidate_docs:
            position_lists = [
                term_postings[doc_id]
                for term_postings in postings
            ]

            # Check whether positions can be selected in query order.
            def find_match(term_index, previous_position, first_position):
                if term_index == len(position_lists):
                    return True

                for position in position_lists[term_index]:
                    if position <= previous_position:
                        continue

                    if position - first_position > max_distance:
                        break

                    if find_match(
                        term_index + 1,
                        position,
                        first_position
                    ):
                        return True

                return False

            for start_position in position_lists[0]:
                if find_match(1, start_position, start_position):
                    results.add(doc_id)
                    break

        return results
