"""
Embeddings Module
- Chunks text using LangChain splitter
- Generates embeddings via sentence-transformers
- Stores / loads FAISS vector index
"""

import os
import json
import logging
import pickle
from pathlib import Path
from typing import List, Tuple

import numpy as np

logger = logging.getLogger(__name__)

VECTOR_STORE_DIR = Path("vector_store")
VECTOR_STORE_DIR.mkdir(exist_ok=True)

EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# Lazy-loaded globals
_embed_model = None
_faiss_index = None
_chunk_store: List[dict] = []   # [{text, doc_id, chunk_id}]


# ──────────────────────────────────────────────
# Embedding Model
# ──────────────────────────────────────────────

def get_embed_model():
    global _embed_model
    if _embed_model is None:
        from sentence_transformers import SentenceTransformer
        logger.info(f"Loading embedding model: {EMBED_MODEL_NAME}")
        _embed_model = SentenceTransformer(EMBED_MODEL_NAME)
    return _embed_model


def embed_texts(texts: List[str]) -> np.ndarray:
    model = get_embed_model()
    vectors = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    return vectors.astype("float32")


# ──────────────────────────────────────────────
# Text Chunking
# ──────────────────────────────────────────────

def chunk_text(text: str) -> List[str]:
    """Split text into overlapping chunks using LangChain."""
    try:
        from langchain.text_splitter import RecursiveCharacterTextSplitter
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        chunks = splitter.split_text(text)
    except ImportError:
        # Fallback: simple sliding-window split
        chunks = _simple_chunk(text, CHUNK_SIZE, CHUNK_OVERLAP)

    logger.info(f"Text split into {len(chunks)} chunks.")
    return [c.strip() for c in chunks if c.strip()]


def _simple_chunk(text: str, size: int, overlap: int) -> List[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append(text[start:end])
        start += size - overlap
    return chunks


# ──────────────────────────────────────────────
# FAISS Index Management
# ──────────────────────────────────────────────

def _index_path() -> Path:
    return VECTOR_STORE_DIR / "faiss.index"


def _meta_path() -> Path:
    return VECTOR_STORE_DIR / "chunks.pkl"


def _load_index():
    global _faiss_index, _chunk_store
    if _index_path().exists() and _meta_path().exists():
        import faiss
        _faiss_index = faiss.read_index(str(_index_path()))
        with open(_meta_path(), "rb") as f:
            _chunk_store = pickle.load(f)
        logger.info(f"FAISS index loaded ({_faiss_index.ntotal} vectors).")
    else:
        _faiss_index = None
        _chunk_store = []


def _save_index():
    import faiss
    faiss.write_index(_faiss_index, str(_index_path()))
    with open(_meta_path(), "wb") as f:
        pickle.dump(_chunk_store, f)
    logger.info("FAISS index saved.")


def add_document(doc_id: str, text: str):
    """Chunk, embed, and add a document to the FAISS index."""
    global _faiss_index, _chunk_store
    import faiss

    chunks = chunk_text(text)
    if not chunks:
        raise ValueError("No text chunks produced from document.")

    vectors = embed_texts(chunks)
    dim = vectors.shape[1]

    # Initialize or load existing index
    _load_index()
    if _faiss_index is None:
        _faiss_index = faiss.IndexFlatL2(dim)

    # Remove old chunks for this doc_id if re-uploading
    if any(c["doc_id"] == doc_id for c in _chunk_store):
        logger.info(f"Re-indexing document: {doc_id}")
        _rebuild_index_without(doc_id)

    start_idx = len(_chunk_store)
    for i, (chunk, vec) in enumerate(zip(chunks, vectors)):
        _chunk_store.append({"text": chunk, "doc_id": doc_id, "chunk_id": start_idx + i})

    _faiss_index.add(vectors)
    _save_index()
    logger.info(f"Added {len(chunks)} chunks for doc '{doc_id}'.")
    return len(chunks)


def _rebuild_index_without(exclude_doc_id: str):
    """Remove all chunks belonging to exclude_doc_id and rebuild index."""
    global _faiss_index, _chunk_store
    import faiss

    remaining = [c for c in _chunk_store if c["doc_id"] != exclude_doc_id]
    if not remaining:
        _chunk_store = []
        _faiss_index = None
        return

    texts = [c["text"] for c in remaining]
    vectors = embed_texts(texts)
    dim = vectors.shape[1]
    new_index = faiss.IndexFlatL2(dim)
    new_index.add(vectors)

    for i, chunk in enumerate(remaining):
        chunk["chunk_id"] = i

    _faiss_index = new_index
    _chunk_store = remaining


def search_similar(query: str, top_k: int = 5) -> List[dict]:
    """Return top-k most similar chunks for a query."""
    global _faiss_index, _chunk_store

    _load_index()
    if _faiss_index is None or _faiss_index.ntotal == 0:
        return []

    q_vec = embed_texts([query])
    distances, indices = _faiss_index.search(q_vec, min(top_k, _faiss_index.ntotal))

    results = []
    for dist, idx in zip(distances[0], indices[0]):
        if idx == -1:
            continue
        chunk = _chunk_store[idx].copy()
        chunk["score"] = float(dist)
        results.append(chunk)

    return results


def clear_index():
    global _faiss_index, _chunk_store
    _faiss_index = None
    _chunk_store = []
    if _index_path().exists():
        _index_path().unlink()
    if _meta_path().exists():
        _meta_path().unlink()
    logger.info("Vector index cleared.")


def get_index_stats() -> dict:
    _load_index()
    doc_ids = list({c["doc_id"] for c in _chunk_store})
    return {
        "total_chunks": len(_chunk_store),
        "total_vectors": _faiss_index.ntotal if _faiss_index else 0,
        "documents": doc_ids,
    }
