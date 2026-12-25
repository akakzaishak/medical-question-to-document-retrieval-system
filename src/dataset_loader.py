
from pathlib import Path


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "nfcorpus"
    / "nfcorpus"
)

RAW_DOCUMENTS_FILE = DATASET_DIR / "raw" / "doc_dump.txt"


def load_documents(split):
    """
    Load preprocessed documents.

    File format:
    DOCUMENT_ID<TAB>DOCUMENT_TEXT

    Returns:
        dict: {document_id: document_text}
    """
    file_path = DATASET_DIR / f"{split}.docs"

    documents = {}

    with file_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.rstrip("\r\n")

            if not line:
                continue

            parts = line.split("\t", maxsplit=1)

            if len(parts) != 2:
                raise ValueError(
                    f"Invalid document format in {file_path}, "
                    f"line {line_number}"
                )

            doc_id, text = parts

            if doc_id in documents:
                raise ValueError(f"Duplicate document ID: {doc_id}")

            documents[doc_id] = text.strip()

    return documents


def load_queries(split, query_type="all"):
    """
    Load queries.

    Supported query types:
        all
        titles
        nontopic-titles
        vid-titles
        vid-desc

    File format:
    QUERY_ID<TAB>QUERY_TEXT

    Returns:
        dict: {query_id: query_text}
    """
    file_path = DATASET_DIR / f"{split}.{query_type}.queries"

    queries = {}

    with file_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.rstrip("\r\n")

            if not line:
                continue

            parts = line.split("\t", maxsplit=1)

            if len(parts) != 2:
                raise ValueError(
                    f"Invalid query format in {file_path}, "
                    f"line {line_number}"
                )

            query_id, query_text = parts

            if query_id in queries:
                raise ValueError(f"Duplicate query ID: {query_id}")

            queries[query_id] = query_text.strip()

    return queries


def load_qrels(split, relevance_type="2-1-0"):
    """
    Load relevance judgments in TREC format.

    Format:
    QUERY_ID  0  DOCUMENT_ID  RELEVANCE_LEVEL

    Returns:
        dict: {
            query_id: {
                document_id: relevance_level
            }
        }
    """
    file_path = DATASET_DIR / f"{split}.{relevance_type}.qrel"

    qrels = {}

    with file_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            parts = line.split()

            if not parts:
                continue

            if len(parts) != 4:
                raise ValueError(
                    f"Invalid qrel format in {file_path}, "
                    f"line {line_number}"
                )

            query_id, _, doc_id, relevance = parts

            qrels.setdefault(query_id, {})[doc_id] = int(relevance)

    return qrels


def load_raw_documents():
    """
    Load original documents from raw/doc_dump.txt.

    Format:
    DOCUMENT_ID<TAB>URL<TAB>TITLE<TAB>ABSTRACT

    Returns:
        dict: {
            document_id: {
                "url": ...,
                "title": ...,
                "abstract": ...
            }
        }
    """
    documents = {}

    with RAW_DOCUMENTS_FILE.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.rstrip("\r\n")

            if not line:
                continue

            parts = line.split("\t", maxsplit=3)

            if len(parts) != 4:
                raise ValueError(
                    f"Invalid raw document format, "
                    f"line {line_number}"
                )

            doc_id, url, title, abstract = parts

            if doc_id in documents:
                raise ValueError(f"Duplicate raw document ID: {doc_id}")

            documents[doc_id] = {
                "url": url,
                "title": title,
                "abstract": abstract
            }

    return documents


def load_split(split, query_type="all", relevance_type="2-1-0"):
    """
    Load all components of one dataset split.
    """
    if split not in {"train", "dev", "test"}:
        raise ValueError("Split must be train, dev, or test.")

    documents = load_documents(split)
    queries = load_queries(split, query_type)
    qrels = load_qrels(split, relevance_type)

    return {
        "documents": documents,
        "queries": queries,
        "qrels": qrels
    }


def print_dataset_statistics():
    """
    Display dataset statistics for all splits.
    """
    print("=" * 65)
    print("                 NFCORPUS DATASET STATISTICS")
    print("=" * 65)

    for split in ["train", "dev", "test"]:
        data = load_split(split)

        print(f"\n{split.upper()} SET")
        print("-" * 40)
        print(f"Documents:             {len(data['documents']):,}")
        print(f"Queries:               {len(data['queries']):,}")
        print(f"Queries with qrels:    {len(data['qrels']):,}")
        print(
            f"Relevance judgments:  "
            f"{sum(len(v) for v in data['qrels'].values()):,}"
        )

    print("\n" + "=" * 65)
