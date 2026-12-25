
from src.dataset_loader import (
    load_documents,
    load_queries
)

SPLITS = ["train", "dev", "test"]

documents_by_split = {}
queries_by_split = {}

for split in SPLITS:
    documents_by_split[split] = load_documents(split)
    queries_by_split[split] = load_queries(
        split, "nontopic-titles"
    )

print("=" * 70)
print("             NFCORPUS COLLECTION ANALYSIS")
print("=" * 70)

# Build the unique document collection
unique_documents = {}

conflicting_documents = []

for split in SPLITS:
    for doc_id, text in documents_by_split[split].items():

        if doc_id not in unique_documents:
            unique_documents[doc_id] = text

        elif unique_documents[doc_id] != text:
            conflicting_documents.append((doc_id, split))

print("\nDOCUMENT COLLECTION")
print("-" * 50)

for split in SPLITS:
    print(f"{split}: {len(documents_by_split[split])} documents")

print(f"\nUnique documents across all splits: {len(unique_documents)}")
print(f"Conflicting document versions: {len(conflicting_documents)}")

if conflicting_documents:
    print("Examples:", conflicting_documents[:10])

# Check query overlap
print("\nQUERY PARTITION ANALYSIS")
print("-" * 50)

for i, split_a in enumerate(SPLITS):
    for split_b in SPLITS[i + 1:]:
        overlap = (
            set(queries_by_split[split_a])
            & set(queries_by_split[split_b])
        )

        print(f"{split_a} / {split_b}: {len(overlap)} shared queries")

all_queries = set().union(
    *(set(queries_by_split[s]) for s in SPLITS)
)

print(f"\nUnique queries: {len(all_queries)}")

print("\nAnalysis completed!")
