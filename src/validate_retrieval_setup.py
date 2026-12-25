
from src.dataset_loader import (
    load_documents,
    load_queries,
    load_qrels
)

SPLITS = ["train", "dev", "test"]
QUERY_TYPE = "nontopic-titles"

print("=" * 75)
print("             RETRIEVAL DATASET VALIDATION")
print("=" * 75)

document_sets = {}
query_sets = {}
qrels_sets = {}

# Load the selected data
for split in SPLITS:
    document_sets[split] = set(load_documents(split).keys())
    query_sets[split] = set(
        load_queries(split, QUERY_TYPE).keys()
    )
    qrels_sets[split] = load_qrels(split)

all_document_ids = set().union(*document_sets.values())

# Check each split
for split in SPLITS:
    docs = document_sets[split]
    queries = query_sets[split]
    qrels = qrels_sets[split]

    relevant_document_ids = set()

    for query_id in queries:
        relevant_document_ids.update(
            qrels.get(query_id, {}).keys()
        )

    missing_from_split = relevant_document_ids - docs
    missing_from_corpus = relevant_document_ids - all_document_ids

    print(f"\n{split.upper()} SET")
    print("-" * 50)
    print(f"Documents: {len(docs)}")
    print(f"Queries ({QUERY_TYPE}): {len(queries)}")
    print(f"Queries with qrels: {sum(q in qrels for q in queries)}")
    print(f"Unique relevant documents: {len(relevant_document_ids)}")
    print(f"Relevant documents missing from split: {len(missing_from_split)}")
    print(f"Relevant documents missing from all splits: {len(missing_from_corpus)}")

    if missing_from_split:
        print("Examples missing from split:", list(missing_from_split)[:5])

    if missing_from_corpus:
        print("Examples missing from corpus:", list(missing_from_corpus)[:5])

# Check overlap between document splits
print("\n" + "=" * 75)
print("DOCUMENT SPLIT OVERLAP")
print("=" * 75)

for i, split_a in enumerate(SPLITS):
    for split_b in SPLITS[i + 1:]:
        overlap = document_sets[split_a] & document_sets[split_b]
        print(f"{split_a} / {split_b}: {len(overlap)} shared documents")

print("\nValidation completed!")
