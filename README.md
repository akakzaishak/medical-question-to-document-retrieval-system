
# MedIR — Medical Question-to-Document Retrieval System

MedIR is a medical information retrieval system developed using the **NFCorpus** biomedical information retrieval dataset. It implements and compares Boolean, positional, classical ranked, and semantic retrieval techniques to retrieve relevant medical documents in response to user queries.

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
- Develop automated tests to verify system functionality.

## 2. Implemented Features

| Component | Implementation |
|---|---|
| Text preprocessing | Lowercasing, tokenization, stopword removal, Porter stemming |
| Corpus analysis | Zipf's Law, Heap's Law, leading-digit analysis |
| Indexing | Positional inverted index |
| Boolean retrieval | AND, OR, NOT, parentheses |
| Phrase retrieval | Exact phrase matching |
| Proximity retrieval | Ordered proximity search |
| Ranked retrieval | TF-IDF and BM25 |
| Semantic retrieval | Sentence Transformers |
| Evaluation | Precision, Recall, F1, MAP, MRR, nDCG |
| Interface | Streamlit |
| Testing | Python unittest framework |

## 3. Dataset

MedIR uses **NFCorpus**, a biomedical information retrieval dataset.

The project uses the `nontopic-titles` query variant and the `2-1-0` relevance-judgment files.

### Processed collection statistics

| Property | Value |
|---|---:|
| Unique documents | 3,633 |
| Training queries | 1,141 |
| Development queries | 144 |
| Testing queries | 144 |
| Total processed tokens | 496,738 |
| Vocabulary size | 16,252 |
| Average document length | 136.73 tokens |
| Total positional postings | 296,004 |

The processed document collection is the union of the unique documents referenced across the training, development, and testing splits.

The query and relevance-judgment files remain separated by split. Therefore, evaluation uses the same document collection for all query splits rather than independent document partitions.

## 4. System Architecture

The project is organized into three main layers:

1. **Data processing:** Loading NFCorpus, preprocessing documents and queries, and generating processed datasets.
2. **Retrieval and evaluation:** Building the positional index, executing retrieval algorithms, and measuring their effectiveness.
3. **Application:** Providing an interactive Streamlit interface for searching and exploring results.

### Retrieval Methods

**Structured retrieval**

- Boolean search with AND, OR, and NOT operators.
- Exact phrase search using positional information.
- Ordered proximity search.

**Classical ranked retrieval**

- TF-IDF using the additive scoring formula specified in the course lecture.
- BM25 probabilistic ranking.

The TF-IDF implementation uses:

\[
w_{t,d} =
(1+\log_{10}(tf_{t,d}))
\times
\log_{10}\left(\frac{N}{df_t}\right)
\]

The document score is:

\[
Score(q,d)=
\sum_{t\in q\cap d}w_{t,d}
\]

where:

- \(tf_{t,d}\) is the frequency of term \(t\) in document \(d\).
- \(df_t\) is the number of documents containing term \(t\).
- \(N\) is the total number of indexed documents.
- \(q\cap d\) represents the distinct query terms that occur in the document.

This implementation uses base-10 logarithms, unsmoothed IDF, and no cosine normalization.

**Semantic retrieval**

- Sentence Transformers using `sentence-transformers/all-MiniLM-L6-v2`.
- Document and query embeddings.
- Title and abstract representations for documents.
- Cosine similarity calculated through normalized embedding dot products.

## 5. Evaluation Results

The three ranked retrieval methods were evaluated using the 144 test queries.

### Experimental results

| Metric | TF-IDF | BM25 | Semantic |
|---|---:|---:|---:|
| Precision@5 | 0.273611 | 0.276389 | **0.306944** |
| Precision@10 | 0.213194 | 0.218750 | **0.246528** |
| Recall@10 | 0.138114 | 0.144494 | **0.166649** |
| F1@10 | 0.123547 | 0.127318 | **0.147167** |
| MAP | **0.136895** | 0.136497 | 0.166346 |
| MRR | 0.538304 | 0.532869 | **0.550211** |
| nDCG@10 | 0.296455 | 0.301580 | **0.320016** |

Semantic retrieval achieved the highest value across all seven reported effectiveness metrics.

BM25 generally performed better than TF-IDF, although TF-IDF achieved a slightly higher MAP and MRR in this experiment.

### Execution time

| Retrieval method | Execution time (seconds) |
|---|---:|
| TF-IDF | 0.336866 |
| BM25 | 0.472753 |
| Semantic | 1.817842 |

TF-IDF was the fastest method in the experiment, while semantic retrieval required the most execution time.

These measurements describe the current experimental setup and are not guarantees of performance on other datasets or hardware.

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
├── app/
│   └── streamlit_app.py
│
├── data/
│   ├── raw/
│   │   └── nfcorpus/
│   │       └── nfcorpus/
│   │           ├── raw/
│   │           ├── train.docs
│   │           ├── dev.docs
│   │           ├── test.docs
│   │           ├── train.nontopic-titles.queries
│   │           ├── dev.nontopic-titles.queries
│   │           ├── test.nontopic-titles.queries
│   │           ├── train.2-1-0.qrel
│   │           ├── dev.2-1-0.qrel
│   │           └── test.2-1-0.qrel
│   │
│   └── processed/
│       ├── documents.json
│       ├── positional_index.json
│       ├── processing_summary.json
│       ├── queries_train.json
│       ├── queries_dev.json
│       ├── queries_test.json
│       ├── qrels_train.json
│       ├── qrels_dev.json
│       └── qrels_test.json
│
├── docs/
│   └── TECHNICAL_DOCUMENTATION.md
│
├── outputs/
│   ├── corpus_analysis/
│   ├── retrieval_comparison.csv
│   └── semantic_embeddings.npz
│
├── src/
│   ├── preprocessing.py
│   ├── dataset_loader.py
│   ├── build_processed_dataset.py
│   ├── indexing.py
│   ├── build_index.py
│   ├── boolean_search.py
│   ├── phrase_search.py
│   ├── proximity_search.py
│   ├── tfidf.py
│   ├── bm25.py
│   ├── semantic_search.py
│   ├── generate_semantic_embeddings.py
│   ├── evaluation.py
│   ├── run_evaluation.py
│   └── corpus_analysis.py
│
├── tests/
│   ├── test_preprocessing.py
│   ├── test_dataset_loader.py
│   ├── test_indexing.py
│   ├── test_boolean_search.py
│   ├── test_phrase_search.py
│   ├── test_proximity_search.py
│   ├── test_tfidf.py
│   ├── test_bm25.py
│   ├── test_semantic_search.py
│   ├── test_evaluation.py
│   └── test_corpus_analysis.py
│
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

The raw dataset is excluded from Git and must be downloaded separately.

## 8. Installation

### Prerequisites

- Python 3.10 or newer.
- pip.
- Internet access for installing dependencies and downloading the Sentence Transformer model when required.

### Clone the repository

```bash
git clone https://github.com/akakzaishak/medical-question-to-document-retrieval-system.git
cd medical-question-to-document-retrieval-system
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

## 9. Dataset Preparation

Download the NFCorpus dataset and extract it into:

```text
data/raw/nfcorpus/nfcorpus/
```

The expected directory structure is:

```text
data/raw/nfcorpus/nfcorpus/
├── raw/
│   ├── doc_dump.txt
│   └── stopwords.large
│
├── train.docs
├── dev.docs
├── test.docs
│
├── train.nontopic-titles.queries
├── dev.nontopic-titles.queries
├── test.nontopic-titles.queries
│
├── train.2-1-0.qrel
├── dev.2-1-0.qrel
└── test.2-1-0.qrel
```

The dataset files are loaded from this directory by `src/dataset_loader.py`.

After placing the dataset, generate the processed collection:

```powershell
python -m src.build_processed_dataset
```

Build the positional index:

```powershell
python -m src.build_index
```

The preprocessing pipeline reads stopwords from NFCorpus's `raw/stopwords.large` file. This file must be present for preprocessing to work.

## 10. Generating Semantic Embeddings

Generate document embeddings using:

```powershell
python -m src.generate_semantic_embeddings
```

The generated embeddings are stored in:

```text
outputs/semantic_embeddings.npz
```

The implementation uses the `sentence-transformers/all-MiniLM-L6-v2` model and CPU inference.

## 11. Running the Application

Start the Streamlit interface:

```powershell
python -m streamlit run app/streamlit_app.py
```

The application provides access to the implemented retrieval methods and displays search results with their corresponding scores.

## 12. Running Evaluation

Execute the retrieval comparison:

```powershell
python -m src.run_evaluation
```

The evaluation compares TF-IDF, BM25, and semantic retrieval using the test queries and saves aggregate results to:

```text
outputs/retrieval_comparison.csv
```

The semantic embedding file must be generated before running evaluation if it is not already available.

## 13. Corpus Analysis

Run the corpus analysis module:

```powershell
python -m src.corpus_analysis
```

The analysis generates statistical outputs and visualizations, including:

- Zipf's Law frequency distribution.
- Heap's Law vocabulary growth.
- Leading-digit frequency distribution.
- Sparse bag-of-words representation.

The leading-digit analysis extracts the first non-zero digit from numeric expressions found in document titles and abstracts. It reports the resulting frequency distribution; it does not establish that the corpus follows Benford's Law.

Generated outputs are stored in:

```text
outputs/corpus_analysis/
```

## 14. Automated Testing

The project includes a `unittest` test suite covering preprocessing, indexing, retrieval, evaluation, dataset loading, semantic retrieval, and corpus analysis.

Run all tests:

```powershell
python -m unittest discover -s tests -v
```

Latest verified result:

- **187 tests executed**
- **187 tests passed**
- **0 failures**
- **0 errors**

## 15. Preprocessing Methodology

The preprocessing pipeline applies the following operations:

1. Convert text to lowercase.
2. Extract alphabetic tokens using the regular expression `[a-z]+`.
3. Remove stopwords using NFCorpus's `raw/stopwords.large` list.
4. Apply Porter stemming.

Stopword removal is enabled by default.

The same preprocessing approach is used consistently in document and query processing.

NLTK is used for Porter stemming; stopword removal does not depend on the NLTK English stopwords corpus.

## 16. Limitations

- The collection is limited to NFCorpus.
- The current evaluation uses a shared document collection across query splits.
- Semantic retrieval ranks documents using embedding similarity rather than a calibrated relevance probability.
- Semantic model inference requires additional computational resources compared with classical ranking methods.
- Retrieval performance may differ on other datasets and query distributions.

## 17. Future Improvements

Potential extensions include:

- More extensive retrieval experiments on additional biomedical datasets.
- Improved query understanding.
- Further optimization of indexing and retrieval performance.
- Additional evaluation and error analysis.
- Improved explainability of retrieved results.

## 18. Academic Context

**Project:** MedIR — Medical Question-to-Document Retrieval System

**Course:** Information Retrieval

**Academic level:** Fifth-Year Artificial Intelligence Engineering

Developed as an academic project using the NFCorpus biomedical information retrieval dataset.

---

**Note:** This README describes the current project implementation and its verified experimental results. The raw dataset is not distributed with the repository and must be prepared separately before rebuilding the processed collection.
