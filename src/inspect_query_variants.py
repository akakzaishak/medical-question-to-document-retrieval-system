
from src.dataset_loader import load_queries, load_qrels

SPLITS = ["train", "dev", "test"]

QUERY_TYPES = [
    "all",
    "titles",
    "nontopic-titles",
    "vid-titles",
    "vid-desc"
]

print("=" * 75)
print("                 NFCORPUS QUERY VARIANTS ANALYSIS")
print("=" * 75)

for split in SPLITS:
    qrels = load_qrels(split)

    print(f"\n{'=' * 75}")
    print(f" {split.upper()} SET")
    print("=" * 75)

    for query_type in QUERY_TYPES:
        queries = load_queries(split, query_type)

        lengths = [
            len(text.split())
            for text in queries.values()
        ]

        matched = sum(
            1 for query_id in queries
            if query_id in qrels
        )

        avg_length = (
            sum(lengths) / len(lengths)
            if lengths else 0
        )

        print(f"\nQuery type: {query_type}")
        print(f"Number of queries: {len(queries)}")
        print(f"Queries with qrels: {matched}")
        print(f"Average words per query: {avg_length:.2f}")

        if queries:
            query_id, query_text = next(iter(queries.items()))
            print(f"Example ID: {query_id}")
            print(f"Example: {query_text[:250]}")

print("\nAnalysis completed!")
