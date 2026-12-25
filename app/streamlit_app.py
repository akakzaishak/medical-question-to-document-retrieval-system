
import html
import json
from pathlib import Path

import numpy as np
import streamlit as st

from src.indexing import PositionalInvertedIndex
from src.tfidf import TFIDFRetriever
from src.bm25 import BM25Retriever
from src.boolean_search import BooleanSearcher
from src.phrase_search import PhraseSearcher
from src.proximity_search import ProximitySearcher
from src.semantic_search import SemanticSearcher


# ============================================================
# CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data" / "processed"
OUTPUT_DIR = ROOT_DIR / "outputs"

INDEX_PATH = DATA_DIR / "positional_index.json"
DOCUMENTS_PATH = DATA_DIR / "documents.json"
EMBEDDINGS_PATH = OUTPUT_DIR / "semantic_embeddings.npz"

st.set_page_config(
    page_title="MedIR | Medical Information Retrieval",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# CUSTOM DESIGN
# ============================================================

st.markdown(
    """
    <style>

    @import url(
        'https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap'
    );

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background-color: #f4f7fb;
        color: #172b4d;
    }

    [data-testid="stHeader"] {
        background-color: rgba(244, 247, 251, 0.95);
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1450px;
    }

    /* SIDEBAR */

    [data-testid="stSidebar"] {
        background: #101d35;
        border-right: 1px solid #243653;
    }

    [data-testid="stSidebar"] * {
        color: #e8eef8;
    }

    [data-testid="stSidebar"] .stMarkdown p {
        color: #aebbd0;
    }

    .sidebar-brand {
        padding: 12px 4px 25px 4px;
    }

    .sidebar-logo {
        font-size: 29px;
        font-weight: 800;
        color: #ffffff;
        letter-spacing: -1px;
    }

    .sidebar-logo span {
        color: #2dd4bf;
    }

    .sidebar-subtitle {
        color: #9fb0c9;
        font-size: 12px;
        margin-top: 3px;
    }

    .sidebar-section {
        color: #7185a4;
        font-size: 10px;
        font-weight: 800;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        margin-top: 25px;
        margin-bottom: 10px;
    }

    /* HERO */

    .hero {
        background: linear-gradient(
            120deg,
            #132746 0%,
            #1c4260 65%,
            #116b70 100%
        );
        padding: 35px 38px;
        border-radius: 18px;
        color: white;
        margin-bottom: 27px;
        box-shadow: 0 8px 25px rgba(20, 40, 70, 0.12);
    }

    .hero-label {
        color: #5eead4;
        font-size: 11px;
        font-weight: 800;
        letter-spacing: 2px;
        text-transform: uppercase;
        margin-bottom: 12px;
    }

    .hero h1 {
        font-size: 34px;
        line-height: 1.2;
        font-weight: 800;
        color: white;
        margin: 0 0 12px 0;
        letter-spacing: -1px;
    }

    .hero p {
        color: #d0e0eb;
        font-size: 14px;
        line-height: 1.7;
        max-width: 750px;
        margin: 0;
    }

    /* SECTION HEADERS */

    .section-title {
        font-size: 19px;
        font-weight: 800;
        color: #172b4d;
        margin: 28px 0 5px 0;
    }

    .section-description {
        color: #718096;
        font-size: 13px;
        margin-bottom: 18px;
    }

    /* METRIC CARDS */

    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e5ebf2;
        padding: 18px;
        border-radius: 13px;
        box-shadow: 0 2px 8px rgba(20, 40, 70, 0.035);
    }

    [data-testid="stMetricLabel"] {
        color: #64748b !important;
        font-size: 12px !important;
    }

    [data-testid="stMetricValue"] {
        color: #172b4d !important;
        font-weight: 800 !important;
    }

    /* INPUTS */

    .stTextInput input,
    .stTextArea textarea,
    .stNumberInput input,
    [data-testid="stTextInput"] input,
    [data-testid="stTextArea"] textarea,
    [data-testid="stNumberInput"] input {
        background-color: #ffffff !important;
        color: #172b4d !important;
        -webkit-text-fill-color: #172b4d !important;
        caret-color: #0d9488 !important;
        border: 1px solid #cbd5e1 !important;
        border-radius: 9px !important;
        opacity: 1 !important;
        font-size: 14px !important;
    }

    .stTextInput input::placeholder,
    .stTextArea textarea::placeholder,
    .stNumberInput input::placeholder,
    [data-testid="stTextInput"] input::placeholder,
    [data-testid="stTextArea"] textarea::placeholder {
        color: #94a3b8 !important;
        -webkit-text-fill-color: #94a3b8 !important;
        opacity: 1 !important;
    }

    .stTextInput input:focus,
    .stTextArea textarea:focus,
    .stNumberInput input:focus,
    [data-testid="stTextInput"] input:focus,
    [data-testid="stTextArea"] textarea:focus {
        border-color: #0d9488 !important;
        box-shadow: 0 0 0 2px rgba(13, 148, 136, 0.15) !important;
        outline: none !important;
    }

    /* SELECTBOX */

    [data-testid="stSelectbox"] div[data-baseweb="select"] > div,
    [data-testid="stMultiSelect"] div[data-baseweb="select"] > div {
        background-color: #ffffff !important;
        color: #172b4d !important;
        border-color: #cbd5e1 !important;
        border-radius: 9px !important;
    }

    [data-testid="stSelectbox"] input,
    [data-testid="stMultiSelect"] input {
        color: #172b4d !important;
        -webkit-text-fill-color: #172b4d !important;
    }

    [data-baseweb="select"] span {
        color: #172b4d !important;
    }

    [data-baseweb="popover"],
    [data-baseweb="menu"],
    [role="listbox"] {
        background-color: #ffffff !important;
    }

    [role="option"] {
        background-color: #ffffff !important;
        color: #172b4d !important;
    }

    [role="option"]:hover {
        background-color: #e6f4f2 !important;
    }

    /* WIDGET LABELS */

    [data-testid="stWidgetLabel"] p,
    [data-testid="stWidgetLabel"] label {
        color: #334155 !important;
        font-weight: 600 !important;
        font-size: 13px !important;
    }

    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
        color: #e8eef8 !important;
    }

    /* BUTTONS */

    .stButton button,
    .stFormSubmitButton button {
        background: #0f766e !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 9px !important;
        font-weight: 700 !important;
        transition: all 0.2s ease;
        min-height: 42px;
    }

    .stButton button:hover,
    .stFormSubmitButton button:hover {
        background: #115e59 !important;
        color: #ffffff !important;
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(15, 118, 110, 0.2);
    }

    .stButton button:focus,
    .stFormSubmitButton button:focus {
        color: #ffffff !important;
        box-shadow: 0 0 0 3px rgba(45, 212, 191, 0.25) !important;
    }

    /* SEARCH PANEL */

    [data-testid="stForm"] {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        padding: 23px;
        border-radius: 15px;
        box-shadow: 0 3px 12px rgba(20, 40, 70, 0.035);
    }

    /* RESULT CARDS */

    [data-testid="stVerticalBlockBorderWrapper"] {
        border-color: #e2e8f0 !important;
        border-radius: 12px !important;
        background: #ffffff !important;
    }

    .result-id {
        color: #0f766e;
        font-size: 11px;
        font-weight: 800;
        letter-spacing: 0.5px;
        margin-bottom: 7px;
    }

    .result-title {
        color: #172b4d;
        font-size: 16px;
        font-weight: 800;
        line-height: 1.5;
        margin-bottom: 9px;
    }

    .result-abstract {
        color: #64748b;
        font-size: 13px;
        line-height: 1.7;
    }

    .result-score {
        background: #e6f4f2;
        color: #0f766e;
        padding: 6px 10px;
        border-radius: 7px;
        font-size: 11px;
        font-weight: 800;
        display: inline-block;
    }

    /* DIVIDERS */

    hr {
        border-color: #e5ebf2 !important;
    }

    /* FOOTER */

    .footer {
        text-align: center;
        color: #94a3b8;
        font-size: 11px;
        padding: 25px 0 5px 0;
    }

    /* RESPONSIVE */

    @media (max-width: 768px) {
        .hero {
            padding: 25px 20px;
        }

        .hero h1 {
            font-size: 25px;
        }

        .block-container {
            padding-left: 1rem;
            padding-right: 1rem;
        }
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# DATA LOADING
# ============================================================

@st.cache_resource
def load_index():

    if not INDEX_PATH.exists():
        raise FileNotFoundError(
            f"Index file not found: {INDEX_PATH}"
        )

    index = PositionalInvertedIndex()
    index.load(str(INDEX_PATH))

    return index


@st.cache_data
def load_documents():

    if not DOCUMENTS_PATH.exists():
        raise FileNotFoundError(
            f"Documents file not found: {DOCUMENTS_PATH}"
        )

    with open(DOCUMENTS_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_resource
def load_retrievers():

    index = load_index()

    return {
        "tfidf": TFIDFRetriever(index),
        "bm25": BM25Retriever(index),
        "boolean": BooleanSearcher(index),
        "phrase": PhraseSearcher(index),
        "proximity": ProximitySearcher(index),
    }


@st.cache_resource
def load_semantic_engine():

    if not EMBEDDINGS_PATH.exists():
        raise FileNotFoundError(
            f"Semantic embeddings not found: {EMBEDDINGS_PATH}"
        )

    return SemanticSearcher.load_embeddings(
        str(EMBEDDINGS_PATH)
    )


@st.cache_resource
def load_semantic_model(model_name):

    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


# ============================================================
# RESULT NORMALIZATION
# ============================================================

def normalize_ranked_results(results):

    normalized = []

    for item in results:

        if isinstance(item, dict):

            doc_id = item.get("doc_id", item.get("id"))
            score = item.get("score")

        else:

            doc_id = item[0]
            score = item[1]

        normalized.append(
            {
                "doc_id": str(doc_id),
                "score": (
                    float(score)
                    if score is not None
                    else None
                ),
            }
        )

    return normalized


# ============================================================
# SEARCH ENGINE
# ============================================================

def search_documents(query, method, top_k=10, distance=5):

    """
    Return:
        displayed_results: list of at most top_k documents
        total_matches: total number of matching documents
    """

    query = query.strip()

    if not query:
        return [], 0

    retrievers = load_retrievers()

    # --------------------------------------------------------
    # TOTAL NUMBER OF DOCUMENTS IN THE COLLECTION
    # --------------------------------------------------------

    total_documents = len(
        retrievers["bm25"].index.document_lengths
    )

    # --------------------------------------------------------
    # SEMANTIC SEARCH
    # --------------------------------------------------------

    if method == "Semantic Search":

        semantic_data = load_semantic_engine()

        model_name = semantic_data["model_name"]
        document_ids = semantic_data["document_ids"]
        embeddings = semantic_data["embeddings"]

        model = load_semantic_model(model_name)

        query_embedding = model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )[0]

        scores = np.dot(
            embeddings,
            query_embedding,
        )

        # Rank the complete collection before applying top_k.
        ranked_indices = np.argsort(-scores)

        total_matches = len(ranked_indices)

        displayed_indices = ranked_indices[:top_k]

        displayed_results = [
            {
                "doc_id": str(document_ids[i]),
                "score": float(scores[i]),
            }
            for i in displayed_indices
        ]

        return displayed_results, total_matches

    # --------------------------------------------------------
    # BM25
    # --------------------------------------------------------

    elif method == "BM25":

        # Retrieve all matching candidates, not just top_k.
        results = retrievers["bm25"].search(
            query,
            top_k=total_documents,
        )

        all_results = normalize_ranked_results(results)

    # --------------------------------------------------------
    # TF-IDF
    # --------------------------------------------------------

    elif method == "TF-IDF":

        # Retrieve all matching candidates, not just top_k.
        results = retrievers["tfidf"].search(
            query,
            top_k=total_documents,
        )

        all_results = normalize_ranked_results(results)

    # --------------------------------------------------------
    # BOOLEAN SEARCH
    # --------------------------------------------------------

    elif method == "Boolean Search":

        results = retrievers["boolean"].search(query)

        all_results = [
            {
                "doc_id": str(doc_id),
                "score": None,
            }
            for doc_id in sorted(results)
        ]

    # --------------------------------------------------------
    # PHRASE SEARCH
    # --------------------------------------------------------

    elif method == "Phrase Search":

        results = retrievers["phrase"].search(query)

        all_results = [
            {
                "doc_id": str(doc_id),
                "score": None,
            }
            for doc_id in sorted(results)
        ]

    # --------------------------------------------------------
    # PROXIMITY SEARCH
    # --------------------------------------------------------

    elif method == "Proximity Search":

        results = retrievers["proximity"].search(
            query,
            max_distance=distance,
        )

        all_results = [
            {
                "doc_id": str(doc_id),
                "score": None,
            }
            for doc_id in sorted(results)
        ]

    else:

        return [], 0

    # --------------------------------------------------------
    # COUNT ALL MATCHES BEFORE LIMITING DISPLAY
    # --------------------------------------------------------

    total_matches = len(all_results)

    displayed_results = all_results[:top_k]

    return displayed_results, total_matches


# ============================================================
# DISPLAY HELPERS
# ============================================================

def get_document_content(documents, doc_id):

    document = documents.get(str(doc_id), {})

    title = document.get(
        "title",
        "Untitled medical document",
    )

    abstract = document.get(
        "abstract",
        "",
    )

    if not title:
        title = "Untitled medical document"

    if not abstract:
        abstract = "No abstract available."

    return title, abstract


def display_result(result, documents, rank):

    doc_id = result["doc_id"]
    score = result["score"]

    title, abstract = get_document_content(
        documents,
        doc_id,
    )

    safe_id = html.escape(str(doc_id))
    safe_title = html.escape(str(title))
    safe_abstract = html.escape(str(abstract))

    with st.container(border=True):

        col1, col2 = st.columns([5, 1])

        with col1:

            st.markdown(
                f'<div class="result-id">DOCUMENT {rank:02d} '
                f'&nbsp;·&nbsp; {safe_id}</div>',
                unsafe_allow_html=True,
            )

            st.markdown(
                f'<div class="result-title">{safe_title}</div>',
                unsafe_allow_html=True,
            )

        with col2:

            if score is not None:

                st.markdown(
                    f'<div class="result-score">'
                    f'{score:.4f}</div>',
                    unsafe_allow_html=True,
                )

            else:

                st.markdown(
                    '<div class="result-score">MATCHED</div>',
                    unsafe_allow_html=True,
                )

        st.markdown(
            f'<div class="result-abstract">'
            f'{safe_abstract}</div>',
            unsafe_allow_html=True,
        )


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-logo">Med<span>IR</span></div>
            <div class="sidebar-subtitle">
                Medical Information Retrieval System
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="sidebar-section">Search configuration</div>',
        unsafe_allow_html=True,
    )

    method = st.selectbox(
        "Retrieval method",
        [
            "Semantic Search",
            "BM25",
            "TF-IDF",
            "Boolean Search",
            "Phrase Search",
            "Proximity Search",
        ],
        index=0,
        help="Choose the retrieval algorithm.",
    )

    top_k = st.slider(
        "Number of results",
        min_value=1,
        max_value=50,
        value=10,
    )

    distance = 5

    if method == "Proximity Search":

        distance = st.slider(
            "Maximum proximity distance",
            min_value=1,
            max_value=20,
            value=5,
        )

    st.markdown("---")

    st.markdown(
        '<div class="sidebar-section">About the project</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        This academic project explores medical information
        retrieval using classical and semantic retrieval models.

        **Implemented methods**

        - Positional inverted index
        - Boolean retrieval
        - Phrase retrieval
        - Proximity retrieval
        - TF-IDF
        - BM25
        - Semantic embeddings
        """,
    )

    st.markdown("---")

    st.caption("Academic Information Retrieval Project")
    st.caption("2026–2027")


# ============================================================
# MAIN PAGE
# ============================================================

st.markdown(
    """
    <div class="hero">
        <div class="hero-label">MEDICAL INFORMATION RETRIEVAL</div>
        <h1>Find medical knowledge.<br>Discover relevant research.</h1>
        <p>
            An intelligent medical document retrieval platform
            combining classical information retrieval algorithms
            with modern semantic search techniques.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# LOAD PROJECT DATA
# ============================================================

try:

    index = load_index()
    documents = load_documents()
    statistics = index.get_statistics()

except Exception as error:

    st.error(f"Unable to initialize MedIR: {error}")

    st.info(
        "Check that the processed dataset and positional index "
        "have been generated correctly."
    )

    st.stop()


# ============================================================
# COLLECTION STATISTICS
# ============================================================

st.markdown(
    '<div class="section-title">Collection overview</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="section-description">'
    'Statistics describing the indexed medical document collection.'
    '</div>',
    unsafe_allow_html=True,
)

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.metric(
        "Medical documents",
        f'{statistics["total_documents"]:,}',
    )

with col2:

    st.metric(
        "Vocabulary size",
        f'{statistics["vocabulary_size"]:,}',
    )

with col3:

    st.metric(
        "Total tokens",
        f'{statistics["total_tokens"]:,}',
    )

with col4:

    st.metric(
        "Average document length",
        f'{statistics["average_document_length"]:.1f}',
    )


# ============================================================
# SEARCH INTERFACE
# ============================================================

st.markdown(
    '<div class="section-title">Search medical literature</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="section-description">'
    'Enter a medical query to retrieve relevant documents '
    'from the NFCorpus collection.'
    '</div>',
    unsafe_allow_html=True,
)

with st.form("medical_search_form"):

    query = st.text_input(
        "Your medical query",
        placeholder=(
            "Example: What treatments are available for breast cancer?"
        ),
        help="Enter a medical question or a set of medical keywords.",
    )

    submitted = st.form_submit_button(
        "Search medical documents",
        use_container_width=True,
    )


# ============================================================
# SEARCH RESULTS
# ============================================================

if submitted:

    if not query.strip():

        st.warning(
            "Please enter a medical query before searching."
        )

    else:

        try:

            with st.spinner(
                f"Searching using {method}..."
            ):

                results, total_matches = search_documents(
                    query=query,
                    method=method,
                    top_k=top_k,
                    distance=distance,
                )

            displayed_count = len(results)

            st.markdown("---")

            st.markdown(
                '<div class="section-title">Search results</div>',
                unsafe_allow_html=True,
            )

            # ------------------------------------------------
            # SEARCH STATISTICS
            # ------------------------------------------------

            col1, col2, col3, col4 = st.columns(4)

            with col1:

                st.metric(
                    "Total matching documents",
                    f"{total_matches:,}",
                )

            with col2:

                st.metric(
                    "Displayed results",
                    f"{displayed_count:,}",
                )

            with col3:

                st.metric(
                    "Requested limit",
                    top_k,
                )

            with col4:

                st.metric(
                    "Retrieval method",
                    method,
                )

            # ------------------------------------------------
            # NO RESULTS
            # ------------------------------------------------

            if total_matches == 0:

                st.warning(
                    "No matching documents were found. "
                    "Try different keywords or another retrieval method."
                )

            else:

                st.caption(
                    f"Displaying {displayed_count} of "
                    f"{total_matches:,} matching documents."
                )

                # --------------------------------------------
                # DISPLAY ONLY THE REQUESTED NUMBER
                # --------------------------------------------

                for rank, result in enumerate(
                    results,
                    start=1,
                ):

                    display_result(
                        result,
                        documents,
                        rank,
                    )

        except Exception as error:

            st.error(
                f"An error occurred during retrieval: {error}"
            )

            with st.expander("Technical details"):

                st.exception(error)


# ============================================================
# INITIAL STATE
# ============================================================

else:

    st.markdown("---")

    st.markdown(
        """
        <div style="
            background:#ffffff;
            border:1px solid #e5ebf2;
            border-radius:14px;
            padding:27px;
            text-align:center;
        ">
            <div style="font-size:35px;">🔎</div>
            <div style="
                color:#172b4d;
                font-size:17px;
                font-weight:800;
                margin-top:10px;
            ">
                Ready to explore medical literature?
            </div>
            <div style="
                color:#718096;
                font-size:13px;
                margin-top:7px;
            ">
                Enter a query above and choose your preferred
                retrieval method to begin.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    """
    <div class="footer">
        MedIR — Medical Question-to-Document Retrieval System
        <br>
        Built for the Information Retrieval course · 2026–2027
    </div>
    """,
    unsafe_allow_html=True,
)
