import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


class SemanticSearcher:
    """
    Semantic document retrieval using Sentence Transformers
    and cosine similarity.
    """

    def __init__(
        self,
        documents,
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        device="cpu"
    ):
        if not documents:
            raise ValueError("Documents collection cannot be empty.")

        self.documents = documents
        self.model_name = model_name

        print(f"Loading embedding model: {model_name}")

        self.model = SentenceTransformer(
            model_name,
            device=device
        )

        self.document_ids = list(documents.keys())

        self.document_texts = [
            self._get_document_text(documents[doc_id])
            for doc_id in self.document_ids
        ]

        print(f"Encoding {len(self.document_texts)} documents...")

        self.document_embeddings = self.model.encode(
            self.document_texts,
            batch_size=32,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        print("Document embeddings generated successfully.")

    @staticmethod
    def _get_document_text(document):
        title = document.get("title", "")
        abstract = document.get("abstract", "")

        text = f"{title}. {abstract}".strip()

        if not text.strip(". "):
            text = " ".join(document.get("tokens", []))

        return text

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

        # Normalized embeddings allow cosine similarity
        # to be calculated using the dot product.
        scores = np.dot(
            self.document_embeddings,
            query_embedding
        )

        top_indices = np.argsort(-scores, kind="stable")[:top_k]

        results = []

        for index in top_indices:
            results.append((
                self.document_ids[index],
                float(scores[index])
            ))

        return results

    def save_embeddings(self, output_path):
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        np.savez_compressed(
            output_path,
            document_ids=np.array(self.document_ids),
            embeddings=self.document_embeddings,
            model_name=np.array(self.model_name)
        )

        print(f"Embeddings saved to: {output_path}")

    @staticmethod
    def load_embeddings(input_path):
        data = np.load(input_path, allow_pickle=False)

        return {
            "document_ids": data["document_ids"].tolist(),
            "embeddings": data["embeddings"],
            "model_name": str(data["model_name"])
        }
