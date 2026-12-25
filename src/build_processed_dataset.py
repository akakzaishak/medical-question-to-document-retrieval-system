
import json
from pathlib import Path

from src.dataset_loader import (
    load_documents,
    load_queries,
    load_qrels,
    load_raw_documents
)
from src.preprocessing import TextPreprocessor


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

SPLITS = ["train", "dev", "test"]
QUERY_TYPE = "nontopic-titles"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

processor = TextPreprocessor()


# --------------------------------------------------
# 1. BUILD UNIQUE DOCUMENT COLLECTION
# --------------------------------------------------

print("=" * 70)
print("             BUILDING PROCESSED NFCORPUS")
print("=" * 70)

print("\nLoading original documents...")

raw_documents = load_raw_documents()

all_document_ids = set()

for split in SPLITS:
    split_documents = load_documents(split)
    all_document_ids.update(split_documents.keys())

print(f"Unique document IDs: {len(all_document_ids)}")

processed_documents = {}

total_document_tokens = 0

for index, doc_id in enumerate(sorted(all_document_ids), start=1):

    original = raw_documents[doc_id]

    title = original["title"]
    abstract = original["abstract"]

    # Combine title and abstract for retrieval.
    full_text = f"{title} {abstract}"

    tokens = processor.preprocess(full_text)

    processed_documents[doc_id] = {
        "title": title,
        "abstract": abstract,
        "tokens": tokens
    }

    total_document_tokens += len(tokens)

    if index % 500 == 0:
        print(f"Processed {index}/{len(all_document_ids)} documents")

# Save processed documents.
documents_path = OUTPUT_DIR / "documents.json"

with documents_path.open("w", encoding="utf-8") as file:
    json.dump(
        processed_documents,
        file,
        ensure_ascii=False
    )

print(f"\nSaved documents: {documents_path}")


# --------------------------------------------------
# 2. PROCESS QUERIES AND QRELS
# --------------------------------------------------

query_statistics = {}

for split in SPLITS:

    print(f"\nProcessing {split.upper()} queries...")

    original_queries = load_queries(split, QUERY_TYPE)
    original_qrels = load_qrels(split)

    processed_queries = {}

    total_query_tokens = 0

    for query_id, query_text in original_queries.items():

        tokens = processor.preprocess(query_text)

        processed_queries[query_id] = {
            "original_text": query_text,
            "tokens": tokens
        }

        total_query_tokens += len(tokens)

    # Keep relevance judgments for the selected queries.
    processed_qrels = {
        query_id: original_qrels[query_id]
        for query_id in original_queries
        if query_id in original_qrels
    }

    # Save processed queries.
    query_path = OUTPUT_DIR / f"queries_{split}.json"

    with query_path.open("w", encoding="utf-8") as file:
        json.dump(
            processed_queries,
            file,
            ensure_ascii=False
        )

    # Save relevance judgments.
    qrels_path = OUTPUT_DIR / f"qrels_{split}.json"

    with qrels_path.open("w", encoding="utf-8") as file:
        json.dump(
            processed_qrels,
            file,
            ensure_ascii=False
        )

    query_statistics[split] = {
        "queries": len(processed_queries),
        "queries_with_qrels": len(processed_qrels),
        "tokens": total_query_tokens
    }

    print(f"Queries processed: {len(processed_queries)}")
    print(f"Queries with qrels: {len(processed_qrels)}")
    print(f"Total query tokens: {total_query_tokens}")


# --------------------------------------------------
# 3. SAVE PROCESSING SUMMARY
# --------------------------------------------------

summary = {
    "dataset": "NFCorpus",
    "query_type": QUERY_TYPE,
    "preprocessing": [
        "lowercasing",
        "alphabetic_tokenization",
        "punctuation_and_number_removal",
        "english_stopword_removal",
        "porter_stemming"
    ],
    "document_count": len(processed_documents),
    "total_document_tokens": total_document_tokens,
    "average_document_tokens": round(
        total_document_tokens / len(processed_documents), 2
    ),
    "query_statistics": query_statistics
}

summary_path = OUTPUT_DIR / "processing_summary.json"

with summary_path.open("w", encoding="utf-8") as file:
    json.dump(summary, file, indent=4, ensure_ascii=False)


# --------------------------------------------------
# 4. DISPLAY FINAL STATISTICS
# --------------------------------------------------

print("\n" + "=" * 70)
print("             PROCESSING SUMMARY")
print("=" * 70)

print(f"Unique documents: {len(processed_documents)}")
print(f"Total document tokens: {total_document_tokens}")
print(f"Average tokens/document: {summary['average_document_tokens']}")

for split, stats in query_statistics.items():
    print(f"\n{split.upper()}")
    print(f"Queries: {stats['queries']}")
    print(f"Queries with qrels: {stats['queries_with_qrels']}")
    print(f"Total query tokens: {stats['tokens']}")

print("\nGenerated files:")
for path in sorted(OUTPUT_DIR.glob("*.json")):
    print(f"  {path.name} ({path.stat().st_size / 1024:.2f} KB)")

print("\nDataset preprocessing completed successfully!")
