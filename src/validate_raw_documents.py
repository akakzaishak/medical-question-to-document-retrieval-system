
from src.dataset_loader import (
    load_documents,
    load_raw_documents
)

SPLITS = ["train", "dev", "test"]

# Collect all unique document IDs
all_document_ids = set()

for split in SPLITS:
    documents = load_documents(split)
    all_document_ids.update(documents.keys())

# Load original documents
raw_documents = load_raw_documents()

print("=" * 70)
print("             RAW DOCUMENT COVERAGE VALIDATION")
print("=" * 70)

print(f"\nUnique collection documents: {len(all_document_ids)}")
print(f"Original raw documents:      {len(raw_documents)}")

# Check coverage
missing_ids = all_document_ids - set(raw_documents.keys())

print(f"Missing raw documents:       {len(missing_ids)}")

if missing_ids:
    print("Examples:", list(missing_ids)[:10])

# Inspect a sample
print("\n" + "=" * 70)
print("ORIGINAL DOCUMENT EXAMPLE")
print("=" * 70)

sample_id = sorted(all_document_ids)[0]
sample = raw_documents[sample_id]

print("Document ID:", sample_id)
print("Title:", sample["title"])
print("\nAbstract:")
print(sample["abstract"][:500])

print("\n" + "=" * 70)

if not missing_ids:
    print("SUCCESS: All collection documents have original text.")
else:
    print("WARNING: Some documents are missing from the raw dump.")

print("Validation completed!")
