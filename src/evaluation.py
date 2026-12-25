
import math


class RetrievalEvaluator:
    """
    Evaluation metrics for Information Retrieval.

    Relevance judgments:
        A document is relevant when its relevance grade > 0.

    Graded relevance:
        Original relevance grades are retained for nDCG.
    """

    def __init__(self, qrels):
        self.qrels = qrels

    def _get_relevant_documents(self, query_id):
        judgments = self.qrels.get(query_id, {})

        return {
            doc_id
            for doc_id, relevance in judgments.items()
            if relevance > 0
        }

    def precision_at_k(self, retrieved, relevant, k=10):
        if k <= 0:
            raise ValueError("k must be greater than zero.")

        retrieved_k = retrieved[:k]

        if not retrieved_k:
            return 0.0

        relevant_retrieved = sum(
            1 for doc_id in retrieved_k
            if doc_id in relevant
        )

        return relevant_retrieved / k

    def recall_at_k(self, retrieved, relevant, k=10):
        if k <= 0:
            raise ValueError("k must be greater than zero.")

        if not relevant:
            return 0.0

        retrieved_k = retrieved[:k]

        relevant_retrieved = sum(
            1 for doc_id in retrieved_k
            if doc_id in relevant
        )

        return relevant_retrieved / len(relevant)

    def f1_at_k(self, retrieved, relevant, k=10):
        precision = self.precision_at_k(retrieved, relevant, k)
        recall = self.recall_at_k(retrieved, relevant, k)

        if precision + recall == 0:
            return 0.0

        return 2 * precision * recall / (precision + recall)

    def average_precision(self, retrieved, relevant):
        if not relevant:
            return 0.0

        hits = 0
        precision_sum = 0.0

        for rank, doc_id in enumerate(retrieved, start=1):
            if doc_id in relevant:
                hits += 1
                precision_sum += hits / rank

        return precision_sum / len(relevant)

    def reciprocal_rank(self, retrieved, relevant):
        for rank, doc_id in enumerate(retrieved, start=1):
            if doc_id in relevant:
                return 1.0 / rank

        return 0.0

    def ndcg_at_k(self, retrieved, query_id, k=10):
        if k <= 0:
            raise ValueError("k must be greater than zero.")

        judgments = self.qrels.get(query_id, {})

        if not judgments:
            return 0.0

        def dcg(relevance_scores):
            total = 0.0

            for rank, relevance in enumerate(relevance_scores, start=1):
                gain = (2 ** relevance) - 1
                discount = math.log2(rank + 1)
                total += gain / discount

            return total

        actual_relevances = [
            judgments.get(doc_id, 0)
            for doc_id in retrieved[:k]
        ]

        ideal_relevances = sorted(
            judgments.values(),
            reverse=True
        )[:k]

        actual_dcg = dcg(actual_relevances)
        ideal_dcg = dcg(ideal_relevances)

        if ideal_dcg == 0:
            return 0.0

        return actual_dcg / ideal_dcg

    def evaluate_query(self, query_id, retrieved, k=10):
        relevant = self._get_relevant_documents(query_id)

        return {
            f"Precision@{k}": self.precision_at_k(
                retrieved, relevant, k
            ),
            f"Recall@{k}": self.recall_at_k(
                retrieved, relevant, k
            ),
            f"F1@{k}": self.f1_at_k(
                retrieved, relevant, k
            ),
            "AP": self.average_precision(
                retrieved, relevant
            ),
            "RR": self.reciprocal_rank(
                retrieved, relevant
            ),
            f"nDCG@{k}": self.ndcg_at_k(
                retrieved, query_id, k
            )
        }

    def evaluate_all(self, results, k=10):
        """
        results format:
        {
            query_id: [doc_id_1, doc_id_2, ...],
            ...
        }
        """

        if not results:
            raise ValueError("Results cannot be empty.")

        query_metrics = {}

        for query_id, retrieved in results.items():
            if query_id not in self.qrels:
                continue

            query_metrics[query_id] = self.evaluate_query(
                query_id,
                retrieved,
                k
            )

        if not query_metrics:
            raise ValueError(
                "No evaluated queries have relevance judgments."
            )

        metric_names = next(iter(query_metrics.values()))

        averages = {
            metric: sum(
                values[metric]
                for values in query_metrics.values()
            ) / len(query_metrics)
            for metric in metric_names
        }

        averages["MAP"] = averages.pop("AP")
        averages["MRR"] = averages.pop("RR")

        return {
            "metrics": averages,
            "per_query": query_metrics,
            "evaluated_queries": len(query_metrics)
        }
