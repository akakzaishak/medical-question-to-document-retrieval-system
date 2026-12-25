
import json
from pathlib import Path

from src.semantic_search import SemanticSearcher


def load_documents(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def main():
    project_root = Path(__file__).resolve().parent.parent

    processed_dir = project_root / "data" / "processed"
    output_dir = project_root / "outputs"

    documents_path = processed_dir / "documents.json"
    embeddings_path = output_dir / "semantic_embeddings.npz"

    print("=" * 70)
    print("MEDIR - SEMANTIC EMBEDDING GENERATION")
    print("=" * 70)

    print("\n[1/3] Loading processed documents...")

    documents = load_documents(documents_path)

    print(f"Documents loaded: {len(documents)}")

    if not documents:
        raise ValueError("The document collection is empty.")

    print("\n[2/3] Generating semantic embeddings...")

    semantic_searcher = SemanticSearcher(
        documents=documents,
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        device="cpu"
    )

    print("\n[3/3] Saving semantic embeddings...")

    semantic_searcher.save_embeddings(embeddings_path)

    print("\nVerification:")
    print(f"Document IDs: {len(semantic_searcher.document_ids)}")
    print(f"Embedding shape: {semantic_searcher.document_embeddings.shape}")
    print(f"Model: {semantic_searcher.model_name}")
    print(f"Output: {embeddings_path}")

    if len(semantic_searcher.document_ids) != len(documents):
        raise RuntimeError("Document ID count mismatch.")

    if semantic_searcher.document_embeddings.shape[0] != len(documents):
        raise RuntimeError("Embedding count mismatch.")

    print("\n" + "=" * 70)
    print("SEMANTIC EMBEDDINGS GENERATED SUCCESSFULLY!")
    print("=" * 70)


if __name__ == "__main__":
    main()
