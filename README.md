# MedIR â€” Medical Question-to-Document Retrieval System

A medical information retrieval system built using the **NFCorpus** dataset. MedIR implements and compares classical, Boolean, positional, and semantic retrieval techniques to retrieve relevant medical documents in response to user queries.

## 1. Project Overview

MedIR is an Information Retrieval (IR) project developed as part of the Information Retrieval coursework.

The system provides multiple retrieval approaches through a Streamlit web application, allowing users to search a collection of medical documents and compare different retrieval methods.

### Main Objectives

- Implement a complete text preprocessing pipeline.
- Analyze the statistical properties of a medical document collection.
- Build a positional inverted index.
- Implement Boolean, phrase, and proximity retrieval.
- Implement TF-IDF and BM25 ranking models.
- Integrate semantic retrieval using Sentence Transformers.
- Evaluate retrieval effectiveness using standard IR metrics.
- Provide an interactive search interface.

## 2. Implemented Features

| Component | Implementation |
|---|---|
| Text preprocessing | Lowercasing, tokenization, stopword removal, stemming |
| Corpus analysis | Zipf's Law, Heap's Law, leading-digit analysis |
| Indexing | Positional inverted index |
| Boolean retrieval | AND, OR, NOT, parentheses |
| Phrase retrieval | Exact phrase matching |
| Proximity retrieval | Ordered proximity search |
| Ranked retrieval | TF-IDF and BM25 |
| Semantic retrieval | Sentence Transformers |
| Evaluation | Precision, Recall, F1, MAP, MRR, nDCG |
| Interface | Streamlit |

## 3. Dataset

MedIR uses **NFCorpus**, a biomedical information retrieval dataset.

The project uses the `nontopic-titles` query variant.

### Processed collection

| Property | Value |
|---|---:|
| Unique documents | 3,633 |
| Queries â€” training | 1,141 |
| Queries â€” development | 144 |
| Queries â€” testing | 144 |
| Total tokens | 549,592 |
| Vocabulary size | 16,454 |
| Average document length | 151.28 tokens |

The processed document collection is the union of the unique documents referenced across the training, development, and testing splits.

The query and relevance-judgment files remain separated by split. Therefore, evaluation uses the same document collection for all query splits rather than independent document partitions.

## 4. System Architecture

The project is organized into three main layers:

1. **Data processing:** Loading NFCorpus, preprocessing documents and queries, and generating processed datasets.
2. **Retrieval and evaluation:** Building the index, executing retrieval algorithms, and measuring their effectiveness.
3. **Application:** Providing an interactive Streamlit interface for searching and exploring results.

### Retrieval Methods

**Classical retrieval**
- TF-IDF with cosine similarity.
- BM25 ranking.

**Structured retrieval**
- Boolean search.
- Exact phrase search.
- Ordered proximity search.

**Semantic retrieval**
- Sentence Transformers using `sentence-transformers/all-MiniLM-L6-v2`.
- Document and query embeddings.
- Cosine similarity through normalized embedding dot products.

## 5. Evaluation Results

The three ranked retrieval methods were evaluated using the 144 test queries.

### Experimental results

| Metric | TF-IDF | BM25 | Semantic |
|---|---:|---:|---:|
| Precision@5 | 0.259722 | 0.279167 | **0.306944** |
| Precision@10 | 0.202778 | 0.221528 | **0.246528** |
| Recall@10 | 0.140924 | 0.151559 | **0.166649** |
| F1@10 | 0.119206 | 0.129048 | **0.147167** |
| MAP | 0.123952 | 0.137133 | **0.166346** |
| MRR | 0.503246 | 0.532337 | **0.550211** |
| nDCG@10 | 0.265042 | 0.302457 | **0.320016** |

Semantic retrieval achieved the highest value across all seven reported metrics, followed by BM25 and TF-IDF.

These results describe the current experiment and are not guarantees of performance on other medical collections.

## 6. Technologies

- Python
- NumPy
- NLTK
- Sentence Transformers
- PyTorch
- scikit-learn
- Matplotlib
- Streamlit

## 7. Project Structure

```text
MedIR/
â”‚
â”œâ”€â”€ app/
â”‚   â””â”€â”€ streamlit_app.py
â”‚
â”œâ”€â”€ data/
â”‚   â”œâ”€â”€ raw/
â”‚   â”‚   â””â”€â”€ nfcorpus/
â”‚   â””â”€â”€ processed/
â”‚       â”œâ”€â”€ documents.json
â”‚       â”œâ”€â”€ positional_index.json
â”‚       â”œâ”€â”€ processing_summary.json
â”‚       â”œâ”€â”€ queries_train.json
â”‚       â”œâ”€â”€ queries_dev.json
â”‚       â”œâ”€â”€ queries_test.json
â”‚       â”œâ”€â”€ qrels_train.json
â”‚       â”œâ”€â”€ qrels_dev.json
â”‚       â””â”€â”€ qrels_test.json
â”‚
â”œâ”€â”€ docs/
â”‚
â”œâ”€â”€ outputs/
â”‚   â”œâ”€â”€ corpus_analysis/
â”‚   â”œâ”€â”€ retrieval_comparison.csv
â”‚   â””â”€â”€ semantic_embeddings.npz
â”‚
â”œâ”€â”€ src/
â”‚   â”œâ”€â”€ preprocessing.py
â”‚   â”œâ”€â”€ dataset_loader.py
â”‚   â”œâ”€â”€ build_processed_dataset.py
â”‚   â”œâ”€â”€ indexing.py
â”‚   â”œâ”€â”€ build_index.py
â”‚   â”œâ”€â”€ boolean_search.py
â”‚   â”œâ”€â”€ phrase_search.py
â”‚   â”œâ”€â”€ proximity_search.py
â”‚   â”œâ”€â”€ tfidf.py
â”‚   â”œâ”€â”€ bm25.py
â”‚   â”œâ”€â”€ semantic_search.py
â”‚   â”œâ”€â”€ evaluation.py
â”‚   â”œâ”€â”€ run_evaluation.py
â”‚   â””â”€â”€ corpus_analysis.py
â”‚
â”œâ”€â”€ tests/
â”‚   â”œâ”€â”€ __init__.py
â”‚   â”œâ”€â”€ test_preprocessing.py
â”‚   â”œâ”€â”€ test_dataset_loader.py
â”‚   â”œâ”€â”€ test_indexing.py
â”‚   â”œâ”€â”€ test_boolean_search.py
â”‚   â”œâ”€â”€ test_phrase_search.py
â”‚   â”œâ”€â”€ test_proximity_search.py
â”‚   â”œâ”€â”€ test_tfidf.py
â”‚   â”œâ”€â”€ test_bm25.py
â”‚   â”œâ”€â”€ test_semantic_search.py
â”‚   â”œâ”€â”€ test_evaluation.py
â”‚   â””â”€â”€ test_corpus_analysis.py
â”‚
â”œâ”€â”€ main.py
â”œâ”€â”€ README.md
â”œâ”€â”€ requirements.txt
â””â”€â”€ .gitignore
```

## 8. Installation

### Prerequisites

- Python 3.10 or newer.
- pip.
- Internet access for downloading required Python packages and, if necessary, the NLTK stopwords resource and Sentence Transformer model.

### Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/MedIR.git
cd MedIR
```

### Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### Install dependencies

```powershell
pip install -r requirements.txt
```

The final dependency list will be maintained in `requirements.txt`.

## 9. Dataset Preparation

Download NFCorpus and place its extracted files under:

```text
data/raw/nfcorpus/
```

The expected dataset files include the document collection, training/development/testing queries, and their corresponding relevance judgments.

The project uses the `nontopic-titles` query variant.

After placing the dataset, generate the processed collection:

```powershell
python -m src.build_processed_dataset
```

Build the positional index:

```powershell
python -m src.build_index
```

Run these preparation steps when the processed dataset or index needs to be generated again.

## 10. Running the Application

Start the Streamlit interface:

```powershell
python -m streamlit run app/streamlit_app.py
```

The application provides access to the implemented retrieval methods and displays search results with their corresponding scores.

## 11. Running Evaluation

Execute the retrieval comparison:

```powershell
python -m src.run_evaluation
```

The evaluation compares TF-IDF, BM25, and semantic retrieval using the test queries and saves the aggregate results to:

```text
outputs/retrieval_comparison.csv
```

## 12. Corpus Analysis

Run the corpus analysis module:

```powershell
python -m src.corpus_analysis
```

The analysis generates statistical outputs and visualizations, including:

- Zipf's Law frequency distribution.
- Heap's Law vocabulary growth.
- Leading-digit frequency distribution.
- Sparse bag-of-words representation.

Generated outputs are stored in:

```text
outputs/corpus_analysis/
```

## 13. Automated Testing

The project includes a `unittest` test suite covering preprocessing, indexing, retrieval, evaluation, dataset loading, semantic retrieval, and corpus analysis.

Run all tests:

```powershell
python -m unittest discover -s tests -v
```

Current verified result:

- **173 tests executed**
- **173 tests passed**
- **0 failures**
- **0 errors**

## 14. Preprocessing Methodology

The preprocessing pipeline applies the following operations:

1. Convert text to lowercase.
2. Extract alphabetic tokens using the regular expression `[a-z]+`.
3. Remove English stopwords using NLTK.
4. Apply Porter stemming.

Stopword removal is enabled by default.

The same preprocessing approach is used consistently in the document and query processing workflows.

## 15. Limitations

- The collection is limited to NFCorpus.
- The current evaluation uses a shared document collection across query splits.
- Semantic retrieval ranks documents using embedding similarity rather than a calibrated relevance probability.
- Semantic model inference requires additional computational resources compared with the classical ranking methods.
- Retrieval performance may differ on other datasets and query distributions.

## 16. Future Improvements

Potential extensions include:

- More extensive retrieval experiments on additional biomedical datasets.
- Improved query understanding.
- Further optimization of indexing and retrieval performance.
- Additional evaluation and error analysis.
- Improved explainability of retrieved results.

## 17. Academic Context

**Project:** MedIR â€” Medical Question-to-Document Retrieval System
**Course:** Information Retrieval
**Academic level:** Fifth-Year Artificial Intelligence Engineering

Developed as an academic project using the NFCorpus biomedical information retrieval dataset.

---

**Note:** This README describes the current project implementation and its verified experimental results. Commands and project organization should be kept synchronized with the final repository structure.
