# MedIR — Medical Question-to-Document Retrieval System

## 1. Introduction

MedIR is an Information Retrieval (IR) system designed to retrieve relevant medical documents in response to user queries.

The project uses the NFCorpus medical information retrieval dataset and implements several retrieval approaches, ranging from traditional lexical retrieval methods to semantic retrieval based on sentence embeddings.

The main objectives are:

- Preprocess medical documents and queries.
- Build a positional inverted index.
- Support Boolean, phrase, and proximity searching.
- Implement ranked retrieval using TF-IDF and BM25.
- Explore semantic retrieval using Sentence Transformers.
- Evaluate retrieval effectiveness using standard IR metrics.
- Analyze the statistical properties of the document collection.
- Provide an interactive interface through Streamlit.

The system is implemented in Python and organized into separate modules to facilitate testing, maintenance, and future development.

## 2. System Architecture

MedIR follows a modular architecture consisting of five main stages.

### 2.1 Dataset Loading

The system loads the NFCorpus dataset, including:

- Medical documents.
- Queries.
- Relevance judgments (qrels).
- The NFCorpus-provided stopword list.

The dataset is loaded and converted into a structured representation suitable for indexing and retrieval.

### 2.2 Text Preprocessing

Documents and queries are processed using the same preprocessing pipeline:

1. Lowercase conversion.
2. Tokenization.
3. Stopword removal.
4. Porter stemming.

The resulting tokens are used by the indexing and lexical retrieval components.

### 2.3 Indexing

The system builds a positional inverted index containing:

- Terms.
- Document frequencies.
- Document identifiers.
- Term positions within documents.

This structure supports efficient Boolean, phrase, proximity, and ranked retrieval.

### 2.4 Retrieval

The system implements six retrieval methods:

1. Boolean retrieval.
2. Phrase retrieval.
3. Proximity retrieval.
4. TF-IDF ranked retrieval.
5. BM25 ranked retrieval.
6. Semantic retrieval.

### 2.5 Evaluation and Application

Retrieval methods are evaluated using relevance judgments from NFCorpus.

The Streamlit application provides an interactive interface for testing the different retrieval approaches.

## 3. Dataset

### 3.1 NFCorpus

The project uses NFCorpus, a publicly available medical information retrieval dataset.

The dataset contains medical documents, queries, and relevance judgments. It is suitable for evaluating information retrieval systems in the biomedical domain.

The selected query variant is `nontopic-titles`.

The raw dataset includes:

- `train.docs`, `dev.docs`, and `test.docs`
- `train.nontopic-titles.queries`, `dev.nontopic-titles.queries`, and `test.nontopic-titles.queries`
- `train.2-1-0.qrel`, `dev.2-1-0.qrel`, and `test.2-1-0.qrel`
- `raw/stopwords.large`

### 3.2 Processed Dataset Statistics

After preprocessing and merging the document collections, the system contains the following statistics:

| Statistic | Value |
|---|---:|
| Unique documents | 3,633 |
| Total processed tokens | 496,738 |
| Vocabulary size | 16,252 |
| Average document length | 136.73 tokens |

The query and relevance-judgment collections are organized into three splits:

| Split | Queries | Qrels |
|---|---:|---:|
| Training | 1,141 | 1,141 |
| Development | 144 | 144 |
| Testing | 144 | 144 |
| **Total** | **1,429** | **1,429** |

The processed document collection is the union of the unique documents referenced across the dataset splits. The same document collection is used for the different query splits; documents are not independently partitioned into training, development, and testing collections.

### 3.3 Processed Data Format

The processed dataset is stored in JSON files under `data/processed/`.

**documents.json**

Each document contains:

- `title`: document title.
- `abstract`: document abstract.
- `tokens`: preprocessed token list.

**queries_train.json**, **queries_dev.json**, and **queries_test.json**

Each query is represented by:

- `original_text`: original query text.
- `tokens`: preprocessed query tokens.

**qrels_train.json**, **qrels_dev.json**, and **qrels_test.json**

These files contain relevance judgments associating query identifiers with document identifiers and their relevance levels.

## 4. Text Preprocessing

### 4.1 Preprocessing Pipeline

The preprocessing pipeline is implemented in `src/preprocessing.py`.

It applies the following operations.

**1. Lowercase Conversion**

All input text is converted to lowercase to ensure consistent processing.

**2. Tokenization**

The system extracts alphabetic sequences using the regular expression:

`[a-z]+`

This removes punctuation, digits, and other non-alphabetic characters from the token stream.

**3. Stopword Removal**

The system uses the stopword list supplied with NFCorpus:

`data/raw/nfcorpus/nfcorpus/raw/stopwords.large`

The list is loaded into a Python set to make membership checks efficient.

Tokens matching the stopword list are removed.

**4. Stemming**

The Porter Stemmer from NLTK is applied to reduce words to their stems.

For example, related word forms such as `studies`, `studying`, and `studied` can be reduced to a common stem.

### 4.2 Preprocessing Implementation

The main class is `TextPreprocessor`.

Its responsibilities include:

- Loading the stopword list.
- Tokenizing input text.
- Removing stopwords.
- Applying stemming.
- Returning processed tokens or a space-separated string.

The module also exposes helper functions:

- `preprocess_text(text)`
- `preprocess_to_string(text)`

The same preprocessing approach is used when constructing the document collection and processing lexical retrieval queries.

### 4.3 Preprocessing Dependencies

The preprocessing module uses:

- Python regular expressions for tokenization.
- NLTK's Porter Stemmer for stemming.
- The NFCorpus `stopwords.large` file for stopword removal.

The raw NFCorpus dataset must therefore be available locally for the default stopword configuration.

NLTK is used for stemming; stopword removal does not depend on the NLTK English stopwords corpus.

## 5. Positional Inverted Index

### 5.1 Index Structure

The system implements a positional inverted index in `src/indexing.py`.

For each term, the index stores:

- Document frequency (DF).
- Document identifiers.
- The positions where the term occurs in each document.

Conceptually, the structure is:

```text
term:
    df: number of documents containing the term
    postings:
        document_id:
            [position_1, position_2, ...]
```

For example:

```text
cancer:
    df: 787
    postings:
        MED-10: [2, 5, 12, ...]
        MED-20: [4, 9, ...]
```

The example illustrates the structure; actual positions are obtained from the generated index.

### 5.2 Index Statistics

The updated positional index contains:

| Statistic | Value |
|---|---:|
| Documents | 3,633 |
| Vocabulary size | 16,252 |
| Total tokens | 496,738 |
| Average document length | 136.73 |
| Total postings | 296,004 |

The serialized index is saved in:

`data/processed/positional_index.json`

### 5.3 Index Construction

The indexing process:

1. Loads the processed document collection.
2. Iterates through each document's token sequence.
3. Records each term's document identifier and token positions.
4. Calculates document frequencies.
5. Serializes the resulting index to JSON.

The index can subsequently be loaded by the retrieval components without rebuilding it.

### 5.4 Index Validation

The index-building process verifies that the generated index can be saved and loaded successfully.

The validation checks include:

- Document count.
- Vocabulary size.
- Total token count.
- Posting structure.
- Document frequencies and term positions.

## 6. Retrieval Methods

MedIR implements six retrieval approaches.

### 6.1 Boolean Retrieval

Boolean retrieval is implemented in `src/boolean_search.py`.

It supports:

- AND
- OR
- NOT

AND retrieves documents containing all specified terms.

OR retrieves documents containing at least one of the specified terms.

NOT excludes documents containing the specified term.

Boolean retrieval is based on set operations over document postings.

### 6.2 Phrase Retrieval

Phrase retrieval is implemented in `src/phrase_search.py`.

It uses positional information from the inverted index to identify documents containing consecutive query terms in the specified order.

For example, the phrase:

`"breast cancer"`

matches a document only when the corresponding terms occur consecutively and in the correct order.

This approach is more restrictive than ordinary Boolean AND retrieval.

### 6.3 Proximity Retrieval

Proximity retrieval is implemented in `src/proximity_search.py`.

It uses positional information to identify documents in which query terms occur within a specified distance.

The implementation supports ordered proximity matching.

This allows the system to retrieve documents where terms occur near one another rather than requiring them to be consecutive.

### 6.4 TF-IDF Ranked Retrieval

TF-IDF retrieval is implemented in `src/tfidf.py`.

It assigns a weight to each query term based on its frequency within a document and its inverse document frequency.

The term-weighting formula follows the formula presented in Lecture 6, *Ranked IR*, for the coursework:

\[
w_{t,d} =
(1+\log_{10}(tf_{t,d}))
\times
\log_{10}\left(\frac{N}{df_t}\right)
\]

Where:

- \(tf_{t,d}\): frequency of term \(t\) in document \(d\).
- \(df_t\): number of documents containing term \(t\).
- \(N\): total number of indexed documents.

The document score for a query is:

\[
Score(q,d)=
\sum_{t\in q\cap d} w_{t,d}
\]

The implementation uses base-10 logarithms and does not apply IDF smoothing.

The scoring function uses the set of distinct query terms, so repeated occurrences of a query term do not multiply its contribution.

Documents are ranked in descending order of their scores.

### 6.5 BM25 Ranked Retrieval

BM25 is implemented in `src/bm25.py`.

BM25 is a probabilistic ranking function that considers:

- Term frequency.
- Inverse document frequency.
- Document length.
- Average document length.

The standard BM25 scoring function is:

\[
Score(q,d)=
\sum_{t\in q}
IDF(t)
\cdot
\frac{tf_{t,d}(k_1+1)}
{tf_{t,d}+k_1
\left(1-b+b\frac{|d|}{avgdl}\right)}
\]

Where:

- \(tf_{t,d}\): frequency of term \(t\) in document \(d\).
- \(|d|\): document length.
- \(avgdl\): average document length.
- \(k_1\): term-frequency saturation parameter.
- \(b\): document-length normalization parameter.

BM25 provides an alternative to the coursework TF-IDF scoring model and is included for comparative evaluation.

### 6.6 Semantic Retrieval

Semantic retrieval is implemented in `src/semantic_search.py`.

It uses the Sentence Transformers model:

`sentence-transformers/all-MiniLM-L6-v2`

The model converts documents and queries into dense vector representations.

For document representation, the system uses the document title and abstract.

The generated embeddings are normalized, allowing cosine similarity to be calculated using the dot product between normalized vectors.

The semantic retrieval process consists of:

1. Loading the processed documents.
2. Encoding document title and abstract text.
3. Generating normalized document embeddings.
4. Encoding the input query.
5. Computing cosine similarity.
6. Ranking documents by similarity.

Document embeddings are saved in:

`outputs/semantic_embeddings.npz`

The generation process is implemented in:

`src/generate_semantic_embeddings.py`

The regenerated embedding matrix contains:

| Property | Value |
|---|---:|
| Documents | 3,633 |
| Embedding dimensions | 384 |
| Model | all-MiniLM-L6-v2 |
| Matrix shape | 3,633 × 384 |

Semantic retrieval provides an additional retrieval approach that can identify conceptual similarities beyond exact term matching.

## 7. Evaluation Methodology

### 7.1 Test Collection

The evaluation uses the NFCorpus test split:

- Test queries: 144.
- Queries with relevance judgments: 144.
- Indexed documents: 3,633.

The evaluation compares TF-IDF, BM25, and semantic retrieval.

### 7.2 Evaluation Metrics

The following metrics are used.

**Precision@5**

The proportion of relevant documents among the top five retrieved documents.

\[
P@5 =
\frac{\text{Relevant documents in top 5}}{5}
\]

**Precision@10**

The proportion of relevant documents among the top ten retrieved documents.

\[
P@10 =
\frac{\text{Relevant documents in top 10}}{10}
\]

**Recall@10**

The proportion of all relevant documents retrieved within the top ten results.

\[
R@10 =
\frac{\text{Relevant documents in top 10}}
{\text{Total relevant documents}}
\]

**F1@10**

The harmonic mean of Precision@10 and Recall@10.

\[
F1@10 =
2 \cdot
\frac{P@10 \cdot R@10}
{P@10+R@10}
\]

**Mean Average Precision (MAP)**

MAP measures ranking quality by averaging Average Precision across all evaluated queries.

**Mean Reciprocal Rank (MRR)**

MRR evaluates how early the first relevant document appears in the ranked results.

**Normalized Discounted Cumulative Gain (nDCG@10)**

nDCG@10 evaluates ranking quality while accounting for the positions and graded relevance of retrieved documents.

### 7.3 Evaluation Implementation

Evaluation is implemented in:

- `src/evaluation.py`
- `src/run_evaluation.py`

The evaluation script loads the test queries, relevance judgments, positional index, and semantic embeddings.

The three ranked retrieval methods are evaluated against the same test collection and relevance judgments.

The results are exported to:

`outputs/retrieval_comparison.csv`

## 8. Experimental Results

### 8.1 Retrieval Effectiveness

The following results were obtained after applying the updated NFCorpus stopword preprocessing, rebuilding the processed dataset and positional index, and regenerating semantic embeddings.

The TF-IDF implementation follows the weighting formula specified in Lecture 6.

| Metric | TF-IDF | BM25 | Semantic |
|---|---:|---:|---:|
| Precision@5 | 0.273611 | 0.276389 | **0.306944** |
| Precision@10 | 0.213194 | 0.218750 | **0.246528** |
| Recall@10 | 0.138114 | 0.144494 | **0.166649** |
| F1@10 | 0.123547 | 0.127318 | **0.147167** |
| MAP | 0.136895 | 0.136497 | **0.166346** |
| MRR | 0.538304 | 0.532869 | **0.550211** |
| nDCG@10 | 0.296455 | 0.301580 | **0.320016** |

### 8.2 Results Discussion

The experimental results show that semantic retrieval achieves the highest value across all seven reported effectiveness metrics.

Its Precision@5 is 0.306944, compared with 0.276389 for BM25 and 0.273611 for TF-IDF.

Semantic retrieval also achieves the highest Recall@10, F1@10, MAP, MRR, and nDCG@10.

BM25 performs better than TF-IDF in:

- Precision@5.
- Precision@10.
- Recall@10.
- F1@10.
- nDCG@10.

TF-IDF achieves slightly higher MAP and MRR than BM25.

These results suggest that semantic retrieval provides the strongest overall ranking effectiveness in this experiment, while BM25 and TF-IDF remain useful lexical retrieval baselines.

### 8.3 Execution Time

The measured execution times are:

| Method | Execution Time (seconds) |
|---|---:|
| TF-IDF | 0.336866 |
| BM25 | 0.472753 |
| Semantic | 1.817842 |

TF-IDF is the fastest method in this experiment, followed by BM25.

Semantic retrieval takes longer because it performs query embedding generation and similarity calculations against the document embedding collection.

These times correspond to the current evaluation environment and should not be interpreted as hardware-independent benchmarks.

### 8.4 Results Interpretation

The results illustrate the difference between lexical and semantic retrieval.

Lexical approaches rank documents according to term statistics and matching terms. Semantic retrieval uses dense representations to capture contextual and conceptual similarities.

Although semantic retrieval achieves the best effectiveness metrics, it has a higher execution cost.

The results therefore demonstrate a trade-off between retrieval effectiveness and execution time.

## 9. Streamlit Application

The interactive interface is implemented in:

`app/streamlit_app.py`

The application allows users to interact with the retrieval system without directly executing individual Python modules.

Its main functionality includes:

- Entering a medical query.
- Selecting a retrieval method.
- Displaying retrieved documents.
- Viewing ranking scores where applicable.
- Comparing retrieval approaches.

The application provides a practical demonstration of the implemented retrieval methods.

To launch the application:

```bash
streamlit run app/streamlit_app.py
```

## 10. Project Structure

The project is organized as follows:

```text
MedIR/
│
├── main.py
├── README.md
├── requirements.txt
├── .gitignore
│
├── app/
│   └── streamlit_app.py
│
├── data/
│   ├── raw/
│   │   └── nfcorpus/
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
│   ├── retrieval_comparison.csv
│   ├── semantic_embeddings.npz
│   │
│   └── corpus_analysis/
│       ├── analysis_summary.json
│       ├── zipf_frequencies.csv
│       ├── zipf_law.png
│       ├── heap_law_data.csv
│       ├── heap_law.png
│       ├── leading_digit_distribution.csv
│       └── leading_digit_distribution.png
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
│   ├── corpus_analysis.py
│   ├── inspect_corpus_overlap.py
│   ├── inspect_query_variants.py
│   ├── validate_raw_documents.py
│   └── validate_retrieval_setup.py
│
└── tests/
    ├── test_preprocessing.py
    ├── test_dataset_loader.py
    ├── test_indexing.py
    ├── test_boolean_search.py
    ├── test_phrase_search.py
    ├── test_proximity_search.py
    ├── test_tfidf.py
    ├── test_bm25.py
    ├── test_semantic_search.py
    ├── test_evaluation.py
    └── test_corpus_analysis.py
```

The raw dataset is kept locally and excluded from version control.

## 11. Automated Testing

The project includes an automated test suite implemented using Python's `unittest` framework.

The tests cover:

- Text preprocessing.
- Dataset loading.
- Positional index construction.
- Boolean retrieval.
- Phrase retrieval.
- Proximity retrieval.
- TF-IDF scoring.
- BM25 scoring.
- Semantic retrieval.
- Evaluation metrics.
- Corpus analysis.

The full test suite is executed using:

```bash
python -m unittest discover -s tests -v
```

### 11.1 Latest Test Results

The latest full test execution produced:

```text
Ran 187 tests in 1.020s

OK
```

All 187 tests passed successfully.

This verifies the tested behavior of the main project components after the preprocessing and indexing updates.

## 12. Corpus Analysis

Corpus analysis is implemented in:

`src/corpus_analysis.py`

It examines the statistical properties of the processed document collection and produces numerical results, CSV files, and visualizations.

### 12.1 Zipf's Law

Zipf's Law describes the relationship between a term's frequency and its rank in a collection.

The analysis counts the occurrences of each term and sorts terms by decreasing frequency.

The updated collection contains:

| Statistic | Value |
|---|---:|
| Total tokens | 496,738 |
| Vocabulary size | 16,252 |

The most frequent terms include:

| Rank | Term | Frequency |
|---:|---|---:|
| 1 | studi | 5,410 |
| 2 | risk | 4,057 |
| 3 | effect | 3,802 |
| 4 | abstract | 3,655 |
| 5 | cancer | 3,414 |
| 6 | intak | 3,151 |
| 7 | diet | 3,136 |
| 8 | increas | 2,936 |
| 9 | pubm | 2,834 |
| 10 | ncbi | 2,777 |

The frequency distribution is visualized in `zipf_law.png`.

The complete frequency list is exported to `zipf_frequencies.csv`.

### 12.2 Heap's Law

Heap's Law models vocabulary growth as the collection size increases.

The model is:

\[
V(T)=K \cdot T^\beta
\]

Where:

- \(V(T)\): vocabulary size after processing \(T\) tokens.
- \(T\): number of processed tokens.
- \(K\): scaling constant.
- \(\beta\): vocabulary growth exponent.

The parameters are estimated using linear regression on logarithmically transformed sample points.

The updated analysis produces:

| Parameter | Value |
|---|---:|
| K | 15.559321 |
| β | 0.530034 |
| Sample points | 51 |
| Total tokens | 496,738 |
| Final vocabulary | 16,252 |

The fitted curve and observed vocabulary growth are visualized in `heap_law.png`.

The sample data are exported to `heap_law_data.csv`.

### 12.3 Bag-of-Words Representation

The system constructs a sparse document-term frequency representation.

Each document is represented by a dictionary containing the terms occurring in that document and their corresponding frequencies.

The resulting statistics are:

| Statistic | Value |
|---|---:|
| Documents | 3,633 |
| Vocabulary size | 16,252 |
| Matrix dimensions | 3,633 × 16,252 |
| Non-zero entries | 296,004 |
| Matrix density | 0.501332% |

The matrix density is calculated as:

\[
Density =
\frac{\text{Non-zero entries}}
{\text{Total possible entries}}
\]

The low density indicates that most possible document-term combinations contain zero occurrences.

A sparse dictionary representation is therefore more suitable than storing the complete dense matrix.

### 12.4 Leading-Digit Analysis

The analysis extracts numeric expressions from document titles and abstracts and identifies their first non-zero digit.

A total of 47,586 numeric values were analyzed.

The observed distribution is:

| Leading Digit | Frequency | Percentage |
|---:|---:|---:|
| 1 | 14,526 | 30.53% |
| 2 | 9,739 | 20.47% |
| 3 | 5,058 | 10.63% |
| 4 | 3,524 | 7.41% |
| 5 | 3,661 | 7.69% |
| 6 | 2,860 | 6.01% |
| 7 | 2,190 | 4.60% |
| 8 | 2,101 | 4.42% |
| 9 | 3,927 | 8.25% |

The results are exported to `leading_digit_distribution.csv` and visualized in `leading_digit_distribution.png`.

This experiment describes the numerical distribution in the document collection. It does not establish that the data follow Benford's Law, since the collection consists of heterogeneous scientific text rather than a naturally generated numerical dataset.

### 12.5 Generated Analysis Files

The corpus analysis generates:

- `analysis_summary.json`
- `zipf_frequencies.csv`
- `zipf_law.png`
- `heap_law_data.csv`
- `heap_law.png`
- `leading_digit_distribution.csv`
- `leading_digit_distribution.png`

All files are stored under:

`outputs/corpus_analysis/`

## 13. Dependencies

The main project dependencies include:

| Dependency | Purpose |
|---|---|
| Python | Main programming language |
| NumPy | Numerical operations and embedding storage |
| NLTK | Porter stemming |
| Sentence Transformers | Semantic embeddings |
| PyTorch | Model execution |
| Streamlit | Interactive application |
| Matplotlib | Corpus-analysis visualizations |

The dependencies are listed in `requirements.txt`.

## 14. Limitations

Despite implementing multiple retrieval approaches, the current system has several limitations.

### 14.1 English-Oriented Preprocessing

The tokenizer uses an English alphabetic regular expression, the stopword list is the English NFCorpus-provided list, and the Porter Stemmer is designed for English.

The preprocessing pipeline is therefore not suitable for all languages without modification.

### 14.2 Dataset Scope

The system relies on NFCorpus, which is a specific biomedical collection.

Its retrieval performance may differ on larger or more diverse medical collections.

### 14.3 Semantic Model Limitations

The semantic model is a general-purpose sentence embedding model rather than a model specifically fine-tuned for medical information retrieval.

A domain-specific model may improve retrieval effectiveness.

### 14.4 Computational Cost

Semantic retrieval requires embedding generation and similarity calculations.

This introduces additional computational cost compared with traditional lexical retrieval.

### 14.5 Retrieval Evaluation

The reported effectiveness metrics depend on the selected dataset, query split, relevance judgments, and evaluation configuration.

They should not be generalized to all medical information retrieval applications.

## 15. Future Improvements

Several improvements could extend the current system:

1. **Medical Domain Embeddings:** Experiment with biomedical sentence embedding models.
2. **Query Expansion:** Expand queries using medical terminology and synonyms.
3. **Hybrid Retrieval:** Combine lexical and semantic scores to benefit from both approaches.
4. **Relevance Feedback:** Allow users to provide feedback to improve subsequent retrieval.
5. **Performance Optimization:** Introduce caching and more efficient similarity search.
6. **Larger Collections:** Evaluate the system on larger biomedical document collections.
7. **Advanced Ranking:** Investigate learning-to-rank approaches.
8. **Improved Interface:** Add filters, document highlighting, and more detailed ranking explanations.

## 16. Conclusion

MedIR demonstrates the implementation of a modular medical information retrieval system using several traditional and modern retrieval techniques.

The project includes text preprocessing, positional inverted indexing, Boolean retrieval, phrase and proximity searching, TF-IDF, BM25, semantic retrieval, and systematic evaluation.

The updated processed collection contains 3,633 documents, 496,738 tokens, and 16,252 unique terms.

Experimental results show that semantic retrieval achieves the strongest effectiveness across the seven reported evaluation metrics, while TF-IDF provides the fastest execution time.

The project also includes corpus analysis using Zipf's Law, Heap's Law, Bag-of-Words statistics, and leading-digit frequency analysis.

Finally, the automated test suite reports 187 successful tests, providing verification of the implemented components.

Overall, MedIR provides a practical demonstration of information retrieval concepts applied to medical documents and establishes a foundation for further experimentation with hybrid and domain-specific retrieval techniques.