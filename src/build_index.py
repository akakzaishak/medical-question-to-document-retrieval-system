
from pathlib import Path

from src.indexing import build_index_from_file


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DOCUMENTS_FILE = PROJECT_ROOT / "data" / "processed" / "documents.json"
INDEX_FILE = PROJECT_ROOT / "data" / "processed" / "positional_index.json"


# --------------------------------------------------
# BUILD INDEX
# --------------------------------------------------

print("=" * 70)
print("             BUILDING NFCORPUS POSITIONAL INDEX")
print("=" * 70)

print("\nLoading processed documents and building index...")

index = build_index_from_file(DOCUMENTS_FILE)


# --------------------------------------------------
# DISPLAY STATISTICS
# --------------------------------------------------

statistics = index.get_statistics()

print("\nINDEX STATISTICS")
print("-" * 50)

for key, value in statistics.items():

    if isinstance(value, float):
        print(f"{key}: {value:.2f}")
    else:
        print(f"{key}: {value:,}")


# --------------------------------------------------
# SAVE INDEX
# --------------------------------------------------

print("\nSaving positional index...")

index.save(INDEX_FILE)

print(f"Index saved to: {INDEX_FILE}")
print(f"File size: {INDEX_FILE.stat().st_size / (1024 * 1024):.2f} MB")


# --------------------------------------------------
# VERIFY SAVED INDEX
# --------------------------------------------------

print("\nVERIFYING SAVED INDEX")
print("-" * 50)

from src.indexing import PositionalInvertedIndex

loaded_index = PositionalInvertedIndex()
loaded_index.load(INDEX_FILE)

loaded_statistics = loaded_index.get_statistics()

assert loaded_statistics == statistics

print("Index successfully reloaded.")
print("Statistics match the original index.")

# Verify a medical term
term = "cancer"

print(f"\nExample term: {term}")
print(f"Document frequency: {loaded_index.get_document_frequency(term)}")

postings = loaded_index.get_postings(term)

for doc_id, positions in list(postings.items())[:5]:
    print(f"{doc_id}: {positions}")

print("\n" + "=" * 70)
print("NFCORPUS INDEX BUILD COMPLETED SUCCESSFULLY!")
print("=" * 70)
