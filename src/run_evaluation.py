
import json
import csv
import time
from pathlib import Path

import numpy as np

from src.indexing import PositionalInvertedIndex
from src.tfidf import TFIDFRetriever
from src.bm25 import BM25Retriever
from src.semantic_search import SemanticSearcher
from src.evaluation import RetrievalEvaluator


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_results_csv(results, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "Model",
        "Precision@5",
        "Precision@10",
        "Recall@10",
        "F1@10",
        "MAP",
        "MRR",
        "nDCG@10",
        "Evaluated Queries",
        "Execution Time (seconds)"
    ]

    with open(output_path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for model_name, values in results.items():
            writer.writerow({
                "Model": model_name,
                **values
            })


def evaluate_model(name, retriever, queries, evaluator, total_documents):
    print(f"\n{'=' * 70}")
    print(f"EVALUATING: {name.upper()}")
    print("=" * 70)

    results = {}
    start_time = time.perf_counter()

    for query_id, query_data in queries.items():
        query_text = query_data["original_text"]

        retrieved = retriever.search(
            query_text,
            top_k=total_documents
        )

        # Ranked retrieval methods return (document_id, score).
        retrieved_ids = [
            doc_id for doc_id, score in retrieved
        ]

        results[query_id] = retrieved_ids

    execution_time = time.perf_counter() - start_time

    # Calculate metrics at K=10.
    metrics_10 = evaluator.evaluate_all(results, k=10)

    # Calculate Precision@5 separately.
    precision_5_values = []

    for query_id, retrieved_ids in results.items():
        relevant = evaluator._get_relevant_documents(query_id)

        precision_5_values.append(
            evaluator.precision_at_k(
                retrieved_ids,
                relevant,
                k=5
            )
        )

    precision_5 = sum(precision_5_values) / len(precision_5_values)

    summary = {
        "Precision@5": precision_5,
        "Precision@10": metrics_10["metrics"]["Precision@10"],
        "Recall@10": metrics_10["metrics"]["Recall@10"],
        "F1@10": metrics_10["metrics"]["F1@10"],
        "MAP": metrics_10["metrics"]["MAP"],
        "MRR": metrics_10["metrics"]["MRR"],
        "nDCG@10": metrics_10["metrics"]["nDCG@10"],
        "Evaluated Queries": metrics_10["evaluated_queries"],
        "Execution Time (seconds)": execution_time
    }

    print(f"\nEvaluated queries: {summary['Evaluated Queries']}")

    for metric, value in summary.items():
        if isinstance(value, float):
            print(f"{metric}: {value:.6f}")
        else:
            print(f"{metric}: {value}")

    return summary


def main():
    print("=" * 70)
    print("             MEDIR - FULL RETRIEVAL EVALUATION")
    print("=" * 70)

    project_root = Path(__file__).resolve().parent.parent
    processed_dir = project_root / "data" / "processed"
    output_dir = project_root / "outputs"

    # --------------------------------------------------
    # 1. Load test queries and relevance judgments
    # --------------------------------------------------

    print("\n[1/5] Loading test queries and qrels...")

    queries = load_json(processed_dir / "queries_test.json")
    qrels = load_json(processed_dir / "qrels_test.json")

    print(f"Test queries: {len(queries)}")
    print(f"Queries with qrels: {len(qrels)}")

    if set(queries) != set(qrels):
        raise ValueError(
            "Test query IDs and qrels query IDs do not match."
        )

    # --------------------------------------------------
    # 2. Load positional index
    # --------------------------------------------------

    print("\n[2/5] Loading positional index...")

    index = PositionalInvertedIndex()

    index.load(
        processed_dir / "positional_index.json"
    )

    print(f"Indexed documents: {index.total_documents}")
    print(f"Vocabulary size: {len(index.get_vocabulary())}")

    # --------------------------------------------------
    # 3. Initialize retrieval models
    # --------------------------------------------------

    print("\n[3/5] Initializing retrieval models...")

    tfidf = TFIDFRetriever(index)
    bm25 = BM25Retriever(index)

    # --------------------------------------------------
    # 4. Load precomputed semantic embeddings
    # --------------------------------------------------

    print("\n[4/5] Loading semantic embeddings...")

    embeddings_path = output_dir / "semantic_embeddings.npz"

    semantic_data = SemanticSearcher.load_embeddings(
        embeddings_path
    )

    documents = load_json(processed_dir / "documents.json")

    semantic_ids = semantic_data["document_ids"]
    semantic_embeddings = semantic_data["embeddings"]
    semantic_model_name = semantic_data["model_name"]

    if len(semantic_ids) != len(documents):
        raise ValueError(
            "Semantic embedding document count does not match collection."
        )

    if set(semantic_ids) != set(documents):
        raise ValueError(
            "Semantic embedding document IDs do not match collection."
        )

    print(f"Semantic model: {semantic_model_name}")
    print(f"Embedding shape: {semantic_embeddings.shape}")

    # Load the transformer model, but do not re-encode documents.
    from sentence_transformers import SentenceTransformer

    semantic_model = SentenceTransformer(
        semantic_model_name,
        device="cpu"
    )

    class PrecomputedSemanticRetriever:
        def __init__(self, model, doc_ids, embeddings):
            self.model = model
            self.document_ids = doc_ids
            self.document_embeddings = embeddings

        def search(self, query, top_k=10):
            if not query or not query.strip():
                raise ValueError("Query cannot be empty.")

            if not isinstance(top_k, int) or isinstance(top_k, bool):
                raise ValueError("top_k must be an integer.")

            if top_k <= 0:
                raise ValueError("top_k must be greater than zero.")

            query_embedding = self.model.encode(
                query,
                convert_to_numpy=True,
                normalize_embeddings=True
            )

            scores = np.dot(
                self.document_embeddings,
                query_embedding
            )

            top_indices = np.argsort(-scores, kind="stable")[:top_k]

            return [
                (
                    self.document_ids[i],
                    float(scores[i])
                )
                for i in top_indices
            ]

    semantic = PrecomputedSemanticRetriever(
        semantic_model,
        semantic_ids,
        semantic_embeddings
    )

    # --------------------------------------------------
    # 5. Evaluate all models
    # --------------------------------------------------

    print("\n[5/5] Running evaluation...")

    evaluator = RetrievalEvaluator(qrels)

    models = {
        "TF-IDF": tfidf,
        "BM25": bm25,
        "Semantic": semantic
    }

    comparison = {}

    for model_name, retriever in models.items():
        comparison[model_name] = evaluate_model(
        model_name,
        retriever,
        queries,
        evaluator,
        index.total_documents
    )

    # --------------------------------------------------
    # 6. Display comparison
    # --------------------------------------------------

    print("\n" + "=" * 95)
    print("                    FINAL MODEL COMPARISON")
    print("=" * 95)

    columns = [
        "Precision@5",
        "Precision@10",
        "Recall@10",
        "F1@10",
        "MAP",
        "MRR",
        "nDCG@10"
    ]

    print(f"{'Model':<12}", end="")

    for column in columns:
        print(f"{column:>14}", end="")

    print()

    print("-" * 95)

    for model_name, values in comparison.items():
        print(f"{model_name:<12}", end="")

        for column in columns:
            print(f"{values[column]:>14.4f}", end="")

        print()

    # --------------------------------------------------
    # 7. Save comparison CSV
    # --------------------------------------------------

    csv_path = output_dir / "retrieval_comparison.csv"

    save_results_csv(comparison, csv_path)

    print("\nResults saved to:")
    print(csv_path)

    print("\n" + "=" * 70)
    print("FULL EVALUATION COMPLETED SUCCESSFULLY!")
    print("=" * 70)


if __name__ == "__main__":
    main()
