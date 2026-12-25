
import streamlit as st
import pandas as pd
import numpy as np
import re

from rank_bm25 import BM25Okapi
from sklearn.metrics.pairwise import cosine_similarity

from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory


# ==========================================
# KONFIGURASI
# ==========================================

st.set_page_config(
    page_title="Disaster News Search",
    page_icon="🌋",
    layout="wide"
)

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
RRF_K = 60
TOP_K = 5


# ==========================================
# PREPROCESSING QUERY BM25
# ==========================================

stemmer = StemmerFactory().create_stemmer()

stopwords = set(
    StopWordRemoverFactory().get_stop_words()
)

custom_stopwords = {
    "detik", "detikcom", "detiknews", "com",
    "rp", "ribu", "juta", "wib", "wita", "wit",
    "per", "kata", "ujar", "tutur", "jelas",
    "menurut", "mengatakan", "dikutip"
}

stopwords = stopwords.union(custom_stopwords)
stopwords.discard("dini")


def preprocess_query(text):

    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)

    tokens = text.split()

    tokens = [
        token for token in tokens
        if len(token) >= 2 and token not in stopwords
    ]

    tokens = [stemmer.stem(token) for token in tokens]

    tokens = [
        token for token in tokens
        if len(token) >= 2 and token not in stopwords
    ]

    return tokens


# ==========================================
# MEMUAT DATASET
# ==========================================

@st.cache_resource
def load_data():

    documents = pd.read_csv("documents_semantic.csv")
    corpus_df = pd.read_csv("bm25_corpus.csv")

    # Memuat embedding yang sudah dibuat di Colab
    embeddings = np.load("document_embeddings.npy")

    if len(documents) != len(embeddings):
        raise ValueError(
            "Jumlah dokumen dan embedding tidak sama."
        )

    if len(documents) != len(corpus_df):
        raise ValueError(
            "Jumlah dokumen dan corpus BM25 tidak sama."
        )

    if not documents["doc_id"].astype(str).reset_index(drop=True).equals(
        corpus_df["doc_id"].astype(str).reset_index(drop=True)
    ):
        raise ValueError(
            "Urutan ID dokumen dan corpus BM25 tidak sama."
        )

    corpus_tokens = [
        str(text).split() if pd.notna(text) else []
        for text in corpus_df["tokens"]
    ]

    bm25 = BM25Okapi(corpus_tokens)

    return documents, corpus_df, embeddings, bm25


# ==========================================
# MEMUAT MODEL SAAT DIBUTUHKAN
# ==========================================

@st.cache_resource
def load_model():

    import torch

    # Membatasi thread CPU
    torch.set_num_threads(2)

    model = SentenceTransformer(
        MODEL_NAME,
        device="cpu"
    )

    return model


# Memuat dataset tanpa memuat Transformer
try:

    documents, corpus_df, embeddings, bm25 = load_data()

except Exception as e:

    st.error(f"Gagal memuat dataset: {e}")
    st.stop()


# ==========================================
# BM25 SEARCH
# ==========================================

def search_bm25(query, top_k=TOP_K):

    query_tokens = preprocess_query(query)

    if not query_tokens:
        return []

    scores = bm25.get_scores(query_tokens)

    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []

    for idx in top_indices:

        results.append({
            "doc_id": corpus_df.iloc[idx]["doc_id"],
            "score": float(scores[idx])
        })

    return results


# ==========================================
# SEMANTIC SEARCH
# ==========================================

def search_semantic(query, top_k=TOP_K):

    model = load_model()

    query_embedding = model.encode(
        [query],
        normalize_embeddings=True,
        show_progress_bar=False
    )

    scores = cosine_similarity(
        query_embedding,
        embeddings
    )[0]

    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []

    for idx in top_indices:

        results.append({
            "doc_id": documents.iloc[idx]["doc_id"],
            "score": float(scores[idx])
        })

    return results


# ==========================================
# HYBRID SEARCH (RECIPROCAL RANK FUSION)
# ==========================================

def search_hybrid(query, top_k=TOP_K):

    # Mengambil seluruh ranking dari kedua metode
    bm25_results = search_bm25(
        query,
        top_k=len(documents)
    )

    semantic_results = search_semantic(
        query,
        top_k=len(documents)
    )

    rrf_scores = {}

    # Ranking BM25
    for rank, item in enumerate(bm25_results, start=1):

        doc_id = item["doc_id"]

        rrf_scores[doc_id] = (
            rrf_scores.get(doc_id, 0)
            + 1 / (RRF_K + rank)
        )

    # Ranking Semantic
    for rank, item in enumerate(semantic_results, start=1):

        doc_id = item["doc_id"]

        rrf_scores[doc_id] = (
            rrf_scores.get(doc_id, 0)
            + 1 / (RRF_K + rank)
        )

    sorted_results = sorted(
        rrf_scores.items(),
        key=lambda x: x[1],
        reverse=True
    )[:top_k]

    return [
        {
            "doc_id": doc_id,
            "score": float(score)
        }
        for doc_id, score in sorted_results
    ]


# ==========================================
# HEADER APLIKASI
# ==========================================

st.title("🌋 Disaster News Search")

st.write(
    "Sistem pencarian berita bencana alam Indonesia "
    "menggunakan metode Modern Information Retrieval."
)

st.caption(
    "BM25 | Semantic Search | Hybrid Search (RRF)"
)

st.divider()


# ==========================================
# INFORMASI DATASET
# ==========================================

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Total Dokumen",
        len(documents)
    )

with col2:
    st.metric(
        "Dimensi Embedding",
        embeddings.shape[1]
    )

with col3:
    st.metric(
        "Metode Pencarian",
        "3 Metode"
    )

st.divider()


# ==========================================
# INPUT PENCARIAN
# ==========================================

query = st.text_input(
    "Masukkan kata kunci pencarian",
    placeholder="Contoh: banjir bandang korban"
)

method = st.selectbox(
    "Pilih metode pencarian",
    [
        "BM25",
        "Semantic Search",
        "Hybrid Search"
    ]
)

search_button = st.button(
    "🔎 Cari Berita",
    type="primary",
    use_container_width=True
)


# ==========================================
# PROSES PENCARIAN
# ==========================================

if search_button:

    if not query.strip():

        st.warning(
            "Masukkan kata kunci terlebih dahulu."
        )

    else:

        try:

            with st.spinner(
                "Sedang mencari berita..."
            ):

                if method == "BM25":

                    results = search_bm25(query)

                elif method == "Semantic Search":

                    results = search_semantic(query)

                else:

                    results = search_hybrid(query)

            if not results:

                st.warning(
                    "Tidak ditemukan hasil pencarian."
                )

            else:

                st.success(
                    f"Ditemukan {len(results)} hasil menggunakan {method}."
                )

                st.subheader("Top 5 Hasil Pencarian")

                for rank, result in enumerate(results, start=1):

                    doc_id = result["doc_id"]

                    document = documents[
                        documents["doc_id"].astype(str)
                        == str(doc_id)
                    ]

                    if document.empty:
                        continue

                    doc = document.iloc[0]

                    with st.container(border=True):

                        st.markdown(
                            f"### {rank}. {doc['title']}"
                        )

                        st.caption(
                            f"ID Dokumen: {doc_id}"
                        )

                        st.write(
                            f"**Skor:** {result['score']:.6f}"
                        )

                        if (
                            "source" in doc.index
                            and pd.notna(doc["source"])
                        ):

                            st.caption(
                                f"Sumber: {doc['source']}"
                            )

                        if (
                            "publish_date" in doc.index
                            and pd.notna(doc["publish_date"])
                        ):

                            st.caption(
                                f"Tanggal Publikasi: {doc['publish_date']}"
                            )

                        if (
                            "content" in doc.index
                            and pd.notna(doc["content"])
                        ):

                            content = str(doc["content"])

                            st.write(
                                content[:500]
                                + ("..." if len(content) > 500 else "")
                            )

                        elif (
                            "text_cleaned" in doc.index
                            and pd.notna(doc["text_cleaned"])
                        ):

                            content = str(doc["text_cleaned"])

                            st.write(
                                content[:500]
                                + ("..." if len(content) > 500 else "")
                            )

                        if (
                            "url" in doc.index
                            and pd.notna(doc["url"])
                        ):

                            st.markdown(
                                f"[Baca berita asli]({doc['url']})"
                            )

        except Exception as e:

            st.error(
                f"Terjadi kesalahan saat pencarian: {e}"
            )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Disaster News Search | Modern Information Retrieval | 2026"
)
