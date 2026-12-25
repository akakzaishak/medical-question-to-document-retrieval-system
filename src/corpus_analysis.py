
import csv
import json
import math
import re

from collections import Counter
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DOCUMENTS_PATH = (
    PROJECT_ROOT / "data" / "processed" / "documents.json"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "corpus_analysis"


# ============================================================
# 1. LOAD PROCESSED DOCUMENTS
# ============================================================

def load_processed_documents(file_path=DOCUMENTS_PATH):

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Processed documents file not found: {file_path}"
        )

    with file_path.open("r", encoding="utf-8") as file:
        documents = json.load(file)

    if not isinstance(documents, dict):
        raise ValueError("Documents file must contain a dictionary.")

    return documents


# ============================================================
# 2. GET ALL PROCESSED TOKENS
# ============================================================

def get_all_tokens(documents):

    all_tokens = []

    for document in documents.values():

        tokens = document.get("tokens", [])

        if not isinstance(tokens, list):
            raise ValueError("Each document must contain a token list.")

        all_tokens.extend(tokens)

    return all_tokens


# ============================================================
# 3. ZIPF'S LAW
# ============================================================

def calculate_term_frequencies(documents):

    all_tokens = get_all_tokens(documents)

    frequencies = Counter(all_tokens)

    return frequencies


def zipf_analysis(
    documents,
    output_dir=None,
    create_plot=False
):

    print("\n" + "=" * 65)
    print("                    ZIPF'S LAW ANALYSIS")
    print("=" * 65)

    frequencies = calculate_term_frequencies(documents)

    ranked_terms = frequencies.most_common()

    total_tokens = sum(frequencies.values())
    vocabulary_size = len(frequencies)

    print(f"Total tokens: {total_tokens:,}")
    print(f"Vocabulary size: {vocabulary_size:,}")

    print("\nTop 20 most frequent terms:")
    print("-" * 45)

    print(f"{'Rank':<8}{'Term':<20}{'Frequency':<12}")

    for rank, (term, frequency) in enumerate(
        ranked_terms[:20],
        start=1
    ):

        print(f"{rank:<8}{term:<20}{frequency:<12}")

    results = {
        "total_tokens": total_tokens,
        "vocabulary_size": vocabulary_size,
        "ranked_terms": ranked_terms,
    }

    if output_dir is not None:

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        csv_path = output_dir / "zipf_frequencies.csv"

        with csv_path.open(
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.writer(file)

            writer.writerow([
                "Rank",
                "Term",
                "Frequency"
            ])

            for rank, (term, frequency) in enumerate(
                ranked_terms,
                start=1
            ):

                writer.writerow([
                    rank,
                    term,
                    frequency
                ])

        print(f"\nZipf data saved: {csv_path}")

    if create_plot:

        if output_dir is None:
            raise ValueError(
                "An output directory is required for plotting."
            )

        import matplotlib.pyplot as plt

        ranks = list(range(1, len(ranked_terms) + 1))
        values = [frequency for _, frequency in ranked_terms]

        plt.figure(figsize=(10, 6))

        plt.loglog(ranks, values, marker=".", linestyle="none")

        plt.title("Zipf's Law - Term Frequency Distribution")
        plt.xlabel("Term Rank (log scale)")
        plt.ylabel("Term Frequency (log scale)")
        plt.grid(True, which="both", linestyle="--", alpha=0.4)

        plt.tight_layout()

        plot_path = Path(output_dir) / "zipf_law.png"

        plt.savefig(plot_path, dpi=300)
        plt.close()

        print(f"Zipf plot saved: {plot_path}")

    return results


# ============================================================
# 4. HEAP'S LAW
# ============================================================

def fit_heap_law(sample_points):

    valid_points = [
        (tokens, vocabulary)
        for tokens, vocabulary in sample_points
        if tokens > 0 and vocabulary > 0
    ]

    if len(valid_points) < 2:
        raise ValueError(
            "At least two valid sample points are required."
        )

    x_values = [
        math.log(tokens)
        for tokens, _ in valid_points
    ]

    y_values = [
        math.log(vocabulary)
        for _, vocabulary in valid_points
    ]

    count = len(valid_points)

    mean_x = sum(x_values) / count
    mean_y = sum(y_values) / count

    numerator = 0.0
    denominator = 0.0

    for x, y in zip(x_values, y_values):

        numerator += (x - mean_x) * (y - mean_y)
        denominator += (x - mean_x) ** 2

    if denominator == 0:
        raise ValueError(
            "Cannot fit Heap's Law with identical token counts."
        )

    beta = numerator / denominator

    intercept = mean_y - beta * mean_x

    k = math.exp(intercept)

    return k, beta


def heap_law_analysis(
    documents,
    output_dir=None,
    create_plot=False,
    sample_points=50
):

    print("\n" + "=" * 65)
    print("                    HEAP'S LAW ANALYSIS")
    print("=" * 65)

    if not isinstance(sample_points, int) or sample_points < 2:
        raise ValueError(
            "sample_points must be an integer greater than or equal to 2."
        )

    document_ids = sorted(documents.keys())

    total_tokens = sum(
        len(documents[doc_id].get("tokens", []))
        for doc_id in document_ids
    )

    if total_tokens < 2:
        raise ValueError(
            "The collection must contain at least two tokens."
        )

    interval = max(1, total_tokens // sample_points)

    vocabulary = set()

    current_token_count = 0
    next_sample = interval

    points = []

    for doc_id in document_ids:

        tokens = documents[doc_id].get("tokens", [])

        for token in tokens:

            current_token_count += 1
            vocabulary.add(token)

            if current_token_count >= next_sample:

                points.append(
                    (current_token_count, len(vocabulary))
                )

                next_sample += interval

    # Always include the final collection statistics.
    final_point = (current_token_count, len(vocabulary))

    if not points or points[-1] != final_point:
        points.append(final_point)

    k, beta = fit_heap_law(points)

    print(f"Total tokens: {current_token_count:,}")
    print(f"Final vocabulary size: {len(vocabulary):,}")
    print(f"Number of sample points: {len(points)}")

    print("\nHeap's Law model:")
    print("V(T) = K * T^beta")
    print(f"K = {k:.6f}")
    print(f"beta = {beta:.6f}")

    results = {
        "total_tokens": current_token_count,
        "vocabulary_size": len(vocabulary),
        "K": k,
        "beta": beta,
        "sample_points": points,
    }

    if output_dir is not None:

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        csv_path = output_dir / "heap_law_data.csv"

        with csv_path.open(
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.writer(file)

            writer.writerow([
                "Total Tokens",
                "Vocabulary Size"
            ])

            writer.writerows(points)

        print(f"\nHeap data saved: {csv_path}")

    if create_plot:

        if output_dir is None:
            raise ValueError(
                "An output directory is required for plotting."
            )

        import matplotlib.pyplot as plt

        token_counts = [
            tokens for tokens, _ in points
        ]

        vocabulary_sizes = [
            vocabulary for _, vocabulary in points
        ]

        fitted_values = [
            k * (tokens ** beta)
            for tokens in token_counts
        ]

        plt.figure(figsize=(10, 6))

        plt.plot(
            token_counts,
            vocabulary_sizes,
            marker="o",
            linestyle="none",
            label="Observed vocabulary"
        )

        plt.plot(
            token_counts,
            fitted_values,
            linestyle="-",
            label=f"Heap's Law: K={k:.3f}, beta={beta:.3f}"
        )

        plt.title("Heap's Law - Vocabulary Growth")
        plt.xlabel("Total Number of Tokens")
        plt.ylabel("Vocabulary Size")
        plt.legend()
        plt.grid(True, linestyle="--", alpha=0.4)

        plt.tight_layout()

        plot_path = Path(output_dir) / "heap_law.png"

        plt.savefig(plot_path, dpi=300)
        plt.close()

        print(f"Heap plot saved: {plot_path}")

    return results


# ============================================================
# 5. LEADING-DIGIT FREQUENCY ANALYSIS
# ============================================================

def extract_leading_digits(documents):

    digit_counts = Counter()

    # Match integer and decimal numeric expressions.
    number_pattern = re.compile(r"\d+(?:[.,]\d+)?")

    for document in documents.values():

        title = document.get("title", "")
        abstract = document.get("abstract", "")

        original_text = f"{title} {abstract}"

        numbers = number_pattern.findall(original_text)

        for number in numbers:

            # Find the first nonzero digit.
            leading_digit = None

            for character in number:

                if character.isdigit() and character != "0":

                    leading_digit = character
                    break

            if leading_digit is not None:

                digit_counts[leading_digit] += 1

    return digit_counts


def leading_digit_analysis(
    documents,
    output_dir=None,
    create_plot=False
):

    print("\n" + "=" * 65)
    print("              LEADING-DIGIT FREQUENCY ANALYSIS")
    print("=" * 65)

    digit_counts = extract_leading_digits(documents)

    total_numbers = sum(digit_counts.values())

    if total_numbers == 0:
        print("No usable numeric values were found.")

        return {
            "total_numbers": 0,
            "counts": {},
            "proportions": {},
        }

    proportions = {}

    print(f"Numeric values analyzed: {total_numbers:,}")

    print("\nDigit frequency distribution:")
    print("-" * 45)

    print(f"{'Digit':<12}{'Frequency':<15}{'Percentage':<12}")

    for digit in "123456789":

        count = digit_counts[digit]

        percentage = count / total_numbers * 100

        proportions[digit] = percentage / 100

        print(
            f"{digit:<12}{count:<15}{percentage:.2f}%"
        )

    results = {
        "total_numbers": total_numbers,
        "counts": {
            digit: digit_counts[digit]
            for digit in "123456789"
        },
        "proportions": proportions,
    }

    if output_dir is not None:

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        csv_path = output_dir / "leading_digit_distribution.csv"

        with csv_path.open(
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.writer(file)

            writer.writerow([
                "Leading Digit",
                "Frequency",
                "Proportion"
            ])

            for digit in "123456789":

                writer.writerow([
                    digit,
                    digit_counts[digit],
                    proportions[digit]
                ])

        print(f"\nLeading-digit data saved: {csv_path}")

    if create_plot:

        if output_dir is None:
            raise ValueError(
                "An output directory is required for plotting."
            )

        import matplotlib.pyplot as plt

        digits = list("123456789")

        values = [
            digit_counts[digit]
            for digit in digits
        ]

        plt.figure(figsize=(9, 5))

        plt.bar(digits, values)

        plt.title("Leading-Digit Frequency Distribution")
        plt.xlabel("Leading Digit")
        plt.ylabel("Frequency")
        plt.grid(axis="y", linestyle="--", alpha=0.4)

        plt.tight_layout()

        plot_path = Path(output_dir) / "leading_digit_distribution.png"

        plt.savefig(plot_path, dpi=300)
        plt.close()

        print(f"Leading-digit plot saved: {plot_path}")

    return results


# ============================================================
# 6. BAG OF WORDS
# ============================================================

def build_bag_of_words(documents):

    print("\n" + "=" * 65)
    print("                  BAG OF WORDS REPRESENTATION")
    print("=" * 65)

    vocabulary_set = set()

    # Step 1: Build the vocabulary.
    for document in documents.values():

        for token in document.get("tokens", []):

            vocabulary_set.add(token)

    vocabulary = sorted(vocabulary_set)

    # Step 2: Create a sparse document-term representation.
    document_vectors = {}

    total_nonzero_entries = 0

    for doc_id, document in documents.items():

        term_counts = Counter(document.get("tokens", []))

        # Store only terms that actually occur.
        document_vectors[doc_id] = dict(term_counts)

        total_nonzero_entries += len(term_counts)

    total_documents = len(documents)
    vocabulary_size = len(vocabulary)

    total_possible_entries = (
        total_documents * vocabulary_size
    )

    density = (
        total_nonzero_entries / total_possible_entries
        if total_possible_entries > 0
        else 0
    )

    print(f"Number of documents: {total_documents:,}")
    print(f"Vocabulary size: {vocabulary_size:,}")

    print(
        f"Dense matrix dimensions: "
        f"{total_documents} x {vocabulary_size}"
    )

    print(f"Nonzero entries: {total_nonzero_entries:,}")
    print(f"Matrix density: {density:.6%}")

    print("\nSample document-term frequencies:")

    if document_vectors:

        first_doc_id = next(iter(document_vectors))

        print(f"Document: {first_doc_id}")

        for term, frequency in list(
            document_vectors[first_doc_id].items()
        )[:15]:

            print(f"  {term}: {frequency}")

    return {
        "vocabulary": vocabulary,
        "document_vectors": document_vectors,
        "total_documents": total_documents,
        "vocabulary_size": vocabulary_size,
        "nonzero_entries": total_nonzero_entries,
        "matrix_density": density,
    }


# ============================================================
# 7. RUN ALL LAB 1 EXPERIMENTS
# ============================================================

def run_all_experiments():

    print("=" * 65)
    print("              MEDIR - LAB 1 CORPUS ANALYSIS")
    print("=" * 65)

    documents = load_processed_documents()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\nLoaded documents: {len(documents):,}")

    # Experiment 1: Zipf's Law.
    zipf_results = zipf_analysis(
        documents,
        output_dir=OUTPUT_DIR,
        create_plot=True
    )

    # Experiment 2: Heap's Law.
    heap_results = heap_law_analysis(
        documents,
        output_dir=OUTPUT_DIR,
        create_plot=True
    )

    # Experiment 3: Leading-digit analysis.
    digit_results = leading_digit_analysis(
        documents,
        output_dir=OUTPUT_DIR,
        create_plot=True
    )

    # Experiment 4: Bag of Words.
    bow_results = build_bag_of_words(documents)

    # Save a compact summary.
    summary = {
        "dataset": "NFCorpus",
        "document_count": len(documents),
        "zipf": {
            "total_tokens": zipf_results["total_tokens"],
            "vocabulary_size": zipf_results["vocabulary_size"],
        },
        "heap": {
            "K": heap_results["K"],
            "beta": heap_results["beta"],
            "sample_count": len(heap_results["sample_points"]),
        },
        "leading_digits": {
            "total_numbers": digit_results["total_numbers"],
            "counts": digit_results["counts"],
        },
        "bag_of_words": {
            "total_documents": bow_results["total_documents"],
            "vocabulary_size": bow_results["vocabulary_size"],
            "nonzero_entries": bow_results["nonzero_entries"],
            "matrix_density": bow_results["matrix_density"],
            "representation": "Sparse document-term frequency dictionaries",
        },
    }

    summary_path = OUTPUT_DIR / "analysis_summary.json"

    with summary_path.open("w", encoding="utf-8") as file:

        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n" + "=" * 65)
    print("              LAB 1 EXPERIMENTS COMPLETED")
    print("=" * 65)

    print(f"\nResults directory: {OUTPUT_DIR}")

    print("\nGenerated files:")

    for path in sorted(OUTPUT_DIR.iterdir()):

        if path.is_file():

            print(
                f"  {path.name} "
                f"({path.stat().st_size / 1024:.2f} KB)"
            )

    return summary


# ============================================================
# 8. MAIN
# ============================================================

if __name__ == "__main__":

    run_all_experiments()
