# MedIR — Technical Documentation

## Medical Question-to-Document Retrieval System

---

## 1. Introduction

MedIR is an information retrieval system designed to search medical literature using natural-language queries. It provides several retrieval approaches, including Boolean retrieval, phrase search, proximity search, TF-IDF, BM25, and semantic retrieval.

The project uses the **NFCorpus** dataset, which contains medical and nutritional documents paired with information needs and relevance judgments.

The main objective is to implement and compare different information retrieval techniques, evaluate their effectiveness, and integrate them into an interactive web application.

### 1.1 Main objectives

- Implement a complete text preprocessing pipeline.
- Build a positional inverted index for efficient document retrieval.
- Support Boolean, phrase, and proximity queries.
- Implement and compare TF-IDF and BM25 ranking.
- Integrate semantic retrieval using sentence embeddings.
- Evaluate ranked retrieval models using standard IR metrics.
- Provide an interactive interface through Streamlit.

---

## 2. System Architecture

MedIR is organized into three principal layers:

1. **Data layer:** Stores the original NFCorpus data, processed documents, queries, relevance judgments, and positional index.
2. **Retrieval layer:** Implements preprocessing, indexing, retrieval algorithms, and evaluation.
3. **Application layer:** Provides the Streamlit interface through which users interact with the retrieval system.

### 2.1 Processing workflow

The general workflow is:

1. Load the NFCorpus dataset.
2. Extract documents, queries, and relevance judgments.
3. Preprocess document and query text.
4. Construct the positional inverted index.
5. Initialize the retrieval methods.
6. Process a user's query.
7. Retrieve or rank matching documents.
8. Display the results.
9. Evaluate ranked retrieval methods using the test queries and relevance judgments.

---

## 3. Dataset

### 3.1 NFCorpus

MedIR uses NFCorpus, a publicly available information retrieval dataset containing medical and nutritional documents.

The dataset provides:
- Documents containing titles and abstracts.
- Queries describing information needs.
- Relevance judgments associating queries with relevant documents.

The project uses the `nontopic-titles` query variant.

### 3.2 Processed collection

The processed collection contains:

| Property | Value |
|---|---:|
| Unique documents | 3,633 |
| Training queries | 1,141 |
| Development queries | 144 |
| Test queries | 144 |
| Total processed tokens | 549,592 |
| Vocabulary size | 16,454 |
| Average document length | 151.28 tokens |

The processed documents contain:
- Document ID
- Title
- Abstract
- Preprocessed tokens

### 3.3 Evaluation protocol

The processed document collection is the union of the unique document IDs found across the training, development, and test document sets.

The query and relevance-judgment files remain separated into training, development, and test splits.

Consequently, the evaluation uses the shared collection of 3,633 documents when searching the test queries. The test split refers to the queries and their relevance judgments, not to an independently held-out document collection.

This distinction is important when interpreting the experimental results.

---

## 4. Text Preprocessing

The preprocessing pipeline is implemented in `src/preprocessing.py`.

The same general preprocessing approach is applied to documents and queries to maintain consistency between indexed terms and search terms.

### 4.1 Preprocessing operations

1. **Lowercasing:** Converts text to lowercase.
2. **Tokenization:** Uses the regular expression `[a-z]+` to extract alphabetic tokens.
3. **Stopword removal:** Removes English stopwords using the NLTK stopwords corpus.
4. **Stemming:** Applies the Porter Stemmer to reduce words to their stems.

The default configuration enables stopword removal.

### 4.2 Example

The preprocessing pipeline transforms text into normalized tokens suitable for indexing and retrieval.

The system removes punctuation and numeric characters during tokenization. For example, terms containing numbers may be reduced to their alphabetic components.

### 4.3 NLTK resource

The preprocessing module uses the NLTK English stopwords corpus. If this resource is unavailable locally, the implementation attempts to download it.

An internet connection may therefore be required during the first execution in an environment where the resource has not already been downloaded.

---

## 5. Positional Inverted Index

The positional inverted index is implemented in `src/indexing.py`.

An inverted index maps each vocabulary term to the documents in which it occurs. A positional index additionally records the positions of term occurrences within each document.

### 5.1 Index structure

For each term, the index stores:
- Document identifiers.
- Term positions within each document.
- Document frequency information.

It also maintains document lengths and collection-level statistics.

### 5.2 Term frequency

Term frequency represents the number of occurrences of a term in a document:

\[
TF(t,d)=f_{t,d}
\]

where \(f_{t,d}\) is the number of occurrences of term \(t\) in document \(d\).

### 5.3 Document frequency

Document frequency represents the number of documents containing a term:

\[
DF(t)=|\{d:t\in d\}|
\]

### 5.4 Document length

The document length is the number of processed tokens in that document:

\[
|d|=\text{number of tokens in }d
\]

### 5.5 Index persistence

The positional index can be serialized to JSON and loaded again.

The stored information includes the postings, positions, document lengths, and collection statistics.

This allows the application to reuse a previously constructed index rather than rebuilding it every time.

---

## 6. Retrieval Methods

MedIR implements six retrieval methods.

### 6.1 Boolean Search

Boolean retrieval supports logical operations over document sets.

Supported operators include:

- `AND`
- `OR`
- `NOT`

Parentheses are supported to control the order of evaluation.

Examples:

```text
cancer AND treatment
cancer OR diabetes
cancer AND NOT treatment
(cancer OR diabetes) AND treatment
```

Boolean retrieval returns documents satisfying the logical expression rather than ranking them by a relevance score.

### 6.2 Phrase Search

Phrase search retrieves documents containing an exact sequence of query terms.

The positional inverted index makes it possible to verify whether consecutive terms occur at the required positions.

For example:

```text
breast cancer treatment
```

The phrase search requires the terms to occur consecutively and in the specified order.

### 6.3 Proximity Search

Proximity search retrieves documents in which query terms occur near each other.

Unlike exact phrase search, proximity search allows a specified positional distance between terms.

The positional index is used to verify term positions and their relative ordering.

### 6.4 TF-IDF Retrieval

TF-IDF combines term frequency and inverse document frequency.

The inverse document frequency is calculated as:

\[
IDF(t)=\log\left(\frac{N}{DF(t)}\right)
\]

where:

- \(N\) is the number of documents.
- \(DF(t)\) is the number of documents containing term \(t\).

The document and query representations are compared using cosine similarity:

\[
\operatorname{cosine}(q,d)=
\frac{q\cdot d}{\|q\|\|d\|}
\]

Documents are ranked according to their similarity scores.

### 6.5 BM25 Retrieval

BM25 is a probabilistic ranking function that considers term frequency, inverse document frequency, and document length normalization.

The implementation uses the standard BM25 formulation:

\[
BM25(q,d)=
\sum_{t\in q}
IDF(t)
\frac{f(t,d)(k_1+1)}
{f(t,d)+k_1\left(1-b+b\frac{|d|}{avgdl}\right)}
\]

where:

- \(f(t,d)\) is the frequency of term \(t\) in document \(d\).
- \(|d|\) is the document length.
- \(avgdl\) is the average document length.
- \(k_1\) controls term-frequency saturation.
- \(b\) controls document-length normalization.

BM25 ranks documents according to their calculated relevance scores.

### 6.6 Semantic Retrieval

Semantic retrieval is implemented in `src/semantic_search.py`.

It uses the Sentence Transformers library and the `all-MiniLM-L6-v2` embedding model.

The process consists of:

1. Combining each document's title and abstract.
2. Encoding documents into dense vector representations.
3. Normalizing the resulting embeddings.
4. Encoding the user's query.
5. Calculating cosine similarity through the dot product of normalized vectors.
6. Ranking documents by similarity.

The generated document embeddings are stored in a compressed NPZ file to avoid repeatedly encoding the entire collection.

Semantic retrieval can identify similarity beyond exact keyword overlap, although its effectiveness depends on the embedding model and the characteristics of the dataset.

---

## 7. Evaluation Methodology

The three ranked retrieval models are evaluated using the 144 test queries:

- TF-IDF
- BM25
- Semantic retrieval

The evaluation implementation is located in `src/evaluation.py`.

### 7.1 Precision@k

Precision@k measures the proportion of the top \(k\) retrieved documents that are relevant:

\[
P@k=\frac{\text{Relevant documents in top }k}{k}
\]

### 7.2 Recall@k

Recall@k measures the proportion of all relevant documents retrieved within the first \(k\) results:

\[
R@k=
\frac{\text{Relevant documents in top }k}
{\text{Total relevant documents}}
\]

### 7.3 F1@k

F1 combines precision and recall using their harmonic mean:

\[
F1@k=
2\frac{P@k\cdot R@k}{P@k+R@k}
\]

### 7.4 Mean Average Precision

Average Precision measures the ranking quality by considering precision at the ranks where relevant documents occur.

Mean Average Precision is the mean of Average Precision across evaluated queries:

\[
MAP=\frac{1}{Q}\sum_{q=1}^{Q}AP(q)
\]

### 7.5 Mean Reciprocal Rank

Reciprocal Rank measures the position of the first relevant result:

\[
RR(q)=\frac{1}{rank_q}
\]

Mean Reciprocal Rank averages this value across queries.

### 7.6 Normalized Discounted Cumulative Gain

nDCG evaluates ranking quality while accounting for graded relevance.

The implementation uses exponential gain:

\[
DCG@k=
\sum_{i=1}^{k}
\frac{2^{rel_i}-1}{\log_2(i+1)}
\]

The normalized value is:

\[
nDCG@k=\frac{DCG@k}{IDCG@k}
\]

where \(IDCG@k\) represents the ideal DCG for the query.

---

## 8. Experimental Results

The following results were obtained from the project's saved retrieval comparison output.

All three models were evaluated on the same 144 test queries.

### 8.1 Quantitative comparison

| Metric | TF-IDF | BM25 | Semantic |
|---|---:|---:|---:|
| Precision@5 | 0.259722 | 0.279167 | **0.306944** |
| Precision@10 | 0.202778 | 0.221528 | **0.246528** |
| Recall@10 | 0.140924 | 0.151559 | **0.166649** |
| F1@10 | 0.119206 | 0.129048 | **0.147167** |
| MAP | 0.123952 | 0.137133 | **0.166346** |
| MRR | 0.503246 | 0.532337 | **0.550211** |
| nDCG@10 | 0.265042 | 0.302457 | **0.320016** |

### 8.2 Results interpretation

Semantic retrieval achieved the highest value across all seven reported evaluation metrics.

BM25 outperformed TF-IDF across the same metrics.

These results indicate that semantic representations provided the strongest retrieval effectiveness in this experiment, while BM25 offered an improvement over the traditional TF-IDF approach.

The results should be interpreted within the scope of the selected dataset, preprocessing pipeline, embedding model, and test-query configuration.

### 8.3 Execution time

The saved experiment also recorded the following execution times:

| Method | Recorded time (seconds) |
|---|---:|
| TF-IDF | 0.3792423 |
| BM25 | 0.3990628 |
| Semantic | 2.4973041 |

These are measurements from a particular execution, not universal performance guarantees. Hardware, model loading, caching, and execution conditions can affect the timings.

---

## 9. Streamlit Application

The interactive interface is implemented in:

`app/streamlit_app.py`

The application integrates the six retrieval methods into a single interface.

### 9.1 Main capabilities

- Enter a medical search query.
- Select a retrieval method.
- Configure the number of displayed results.
- View matching documents.
- Inspect document titles and abstracts.
- View relevance scores where applicable.
- See the total number of matching or ranked documents.
- Compare the requested result limit with the displayed result count.

### 9.2 Result-count handling

The application distinguishes between:

- Total matching or ranked documents.
- Number of documents displayed.
- Requested result limit.
- Selected retrieval method.

For ranked methods, the application evaluates the collection and displays the requested number of top results.

For Boolean, phrase, and proximity search, the application displays the number of documents satisfying the corresponding retrieval condition.

For semantic retrieval, the total represents the number of documents ranked by the model. It should not be interpreted as a count of documents exceeding a relevance threshold.

### 9.3 Launching the application

From the project root:

```powershell
python main.py
```

Alternatively:

```powershell
python -m streamlit run app/streamlit_app.py
```

---

## 10. Project Structure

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
│   └── corpus_analysis/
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
│   ├── evaluation.py
│   ├── run_evaluation.py
│   ├── corpus_analysis.py
│   └── ...
│
└── tests/
    ├── __init__.py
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

---

## 11. Automated Testing

The project uses Python's built-in `unittest` framework.

The test suite covers:

- Text preprocessing.
- Dataset loading and validation.
- Positional index construction and persistence.
- Boolean query processing.
- Phrase retrieval.
- Proximity retrieval.
- TF-IDF scoring and ranking.
- BM25 scoring and ranking.
- Semantic embedding and retrieval behavior.
- Evaluation metrics.
- Corpus analysis.

The tests include synthetic test cases, mocked model components, and integration checks against the actual NFCorpus data.

### 11.1 Running the tests

From the project root:

```powershell
python -m unittest discover -s tests -v
```

### 11.2 Verified test results

The complete test suite was executed successfully:

**173 tests passed.**

```text
Ran 173 tests in 2.106s

OK
```

This confirms the behavior covered by the current automated tests. It does not replace testing the application in every possible environment.

---

## 12. Corpus Analysis

The project also includes corpus statistics and analysis implemented in `src/corpus_analysis.py`.

### 12.1 Zipf's Law

Zipf's Law describes the relationship between a term's frequency and its rank in a collection.

The analysis generates term-frequency statistics and a log-log visualization.

### 12.2 Heap's Law

Heap's Law describes vocabulary growth as the collection size increases:

\[
V(T)=K T^\beta
\]

where:

- \(V(T)\) is the vocabulary size.
- \(T\) is the number of tokens.
- \(K\) and \(\beta\) are estimated parameters.

The observed estimates were:

| Parameter | Value |
|---|---:|
| K | 17.621311 |
| β | 0.517318 |

### 12.3 Bag-of-Words statistics

The sparse document-term representation has the following dimensions:

| Property | Value |
|---|---:|
| Documents | 3,633 |
| Vocabulary terms | 16,454 |
| Non-zero entries | 331,558 |
| Matrix density | 0.554655% |

Sparse representation avoids storing the many zero-valued document-term entries.

### 12.4 Leading-digit analysis

The project also analyzes leading digits found in the original document titles and abstracts.

This analysis is descriptive and is not presented as a formal Benford's Law hypothesis test.

### 12.5 Running corpus analysis

```powershell
python -m src.corpus_analysis
```

The generated figures, CSV files, and summary are stored in:

`outputs/corpus_analysis/`

---

## 13. Dependencies

The project uses the following direct Python dependencies:

- NumPy
- NLTK
- Sentence Transformers
- Streamlit
- Matplotlib

Sentence Transformers also installs its required supporting packages through dependency resolution.

The exact dependency specifications are maintained in `requirements.txt`.

---

## 14. Limitations

The current implementation has several limitations:

1. **English-oriented preprocessing:** The tokenizer, stopword list, and Porter Stemmer are designed for English text.
2. **Dataset scope:** Experimental conclusions are based on NFCorpus and the selected query variant.
3. **Semantic model dependency:** Semantic retrieval depends on the selected pretrained embedding model.
4. **Computational cost:** Semantic retrieval requires model inference and is more computationally expensive than the lexical methods in the recorded experiment.
5. **Shared document collection:** The test queries are evaluated against the shared 3,633-document collection rather than an independently held-out document collection.
6. **No relevance threshold:** Semantic results are ranked across the collection without a defined similarity cutoff.
7. **Evaluation coverage:** The quantitative comparison focuses on TF-IDF, BM25, and semantic retrieval. Boolean, phrase, and proximity search are covered by functional tests rather than included in the same ranked-model comparison.

---

## 15. Future Improvements

Potential future improvements include:

- Supporting multilingual and specialized medical preprocessing.
- Evaluating additional sentence embedding models.
- Optimizing semantic retrieval for larger collections.
- Introducing more advanced query expansion techniques.
- Adding filters based on document metadata.
- Improving result explanations and relevance visualization.
- Conducting further experiments on additional medical information retrieval datasets.
- Extending evaluation with more detailed efficiency and scalability measurements.

These are proposed extensions and are not claimed as implemented functionality.

---

## 16. Conclusion

MedIR provides an integrated medical information retrieval system combining classical lexical retrieval, positional search, and semantic retrieval.

The project implements preprocessing, positional indexing, six retrieval approaches, quantitative evaluation, corpus analysis, and an interactive Streamlit application.

Experimental results on the NFCorpus test queries show that semantic retrieval achieved the strongest performance among the three evaluated ranked retrieval models, followed by BM25 and TF-IDF.

The project demonstrates the implementation and comparison of multiple information retrieval techniques within a unified medical document search system.
