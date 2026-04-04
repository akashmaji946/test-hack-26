"""
FAISS-based retriever for legal and scheme documents.
Supports act-specific filtering and IPC→BNS pre-seeded retrieval.
"""

import logging
import pickle
from pathlib import Path
from typing import Optional

import numpy as np

from core.config import FAISS_LEGAL_INDEX_PATH, FAISS_SCHEME_INDEX_PATH, TOP_K_RETRIEVAL
from models.embeddings.embedder import embed_query

logger = logging.getLogger(__name__)

_legal_index = None
_scheme_index = None
_legal_metadata = None
_scheme_metadata = None


def _load_faiss():
    """Import faiss; raise helpful error if missing."""
    try:
        import faiss
        return faiss
    except ImportError as exc:
        raise ImportError("faiss-cpu is required. pip install faiss-cpu") from exc


def load_legal_index():
    """Load the legal FAISS index + metadata from disk."""
    global _legal_index, _legal_metadata
    if _legal_index is not None:
        return _legal_index, _legal_metadata

    faiss = _load_faiss()
    index_path = Path(FAISS_LEGAL_INDEX_PATH)
    meta_path = index_path.with_suffix(".meta.pkl")

    if not index_path.exists():
        logger.warning("Legal FAISS index not found at %s", index_path)
        return None, None

    _legal_index = faiss.read_index(str(index_path))
    if meta_path.exists():
        with open(meta_path, "rb") as f:
            _legal_metadata = pickle.load(f)
    else:
        _legal_metadata = []
    logger.info("Legal index loaded: %d vectors", _legal_index.ntotal)
    return _legal_index, _legal_metadata


def load_scheme_index():
    """Load the scheme FAISS index + metadata from disk."""
    global _scheme_index, _scheme_metadata
    if _scheme_index is not None:
        return _scheme_index, _scheme_metadata

    faiss = _load_faiss()
    index_path = Path(FAISS_SCHEME_INDEX_PATH)
    meta_path = index_path.with_suffix(".meta.pkl")

    if not index_path.exists():
        logger.warning("Scheme FAISS index not found at %s", index_path)
        return None, None

    _scheme_index = faiss.read_index(str(index_path))
    if meta_path.exists():
        with open(meta_path, "rb") as f:
            _scheme_metadata = pickle.load(f)
    else:
        _scheme_metadata = []
    logger.info("Scheme index loaded: %d vectors", _scheme_index.ntotal)
    return _scheme_index, _scheme_metadata


def search_legal(
    query: str,
    top_k: int = TOP_K_RETRIEVAL,
    act_filter: Optional[str] = None,
) -> list[dict]:
    """
    Search the legal FAISS index.

    Parameters
    ----------
    query : str
        The user query (in canonical language).
    top_k : int
        Number of results to return.
    act_filter : str or None
        If set (e.g., "BNS"), only return chunks matching that act code.

    Returns
    -------
    list[dict]  Each dict has keys: chunk_id, code, section_no, text, score
    """
    index, metadata = load_legal_index()
    if index is None:
        logger.warning("Legal index not available, returning empty results")
        return []

    query_vec = embed_query(query)
    # Search more if filtering, to compensate for filtered-out results
    search_k = top_k * 5 if act_filter else top_k
    distances, indices = index.search(query_vec, search_k)

    results = []
    for dist, idx in zip(distances[0], indices[0]):
        if idx < 0 or idx >= len(metadata):
            continue
        meta = metadata[idx]
        if act_filter and act_filter != "ALL" and meta.get("code") != act_filter:
            continue
        results.append({
            "chunk_id": meta.get("chunk_id", idx),
            "code": meta.get("code", ""),
            "section_no": meta.get("section_no", ""),
            "title": meta.get("title", ""),
            "text": meta.get("text", ""),
            "score": float(dist),
        })
        if len(results) >= top_k:
            break

    return results


def search_schemes(query: str, top_k: int = TOP_K_RETRIEVAL) -> list[dict]:
    """
    Search the scheme FAISS index.

    Returns
    -------
    list[dict]  Each dict has keys: scheme_id, name, description, eligibility, score
    """
    index, metadata = load_scheme_index()
    if index is None:
        logger.warning("Scheme index not available, returning empty results")
        return []

    query_vec = embed_query(query)
    distances, indices = index.search(query_vec, top_k)

    results = []
    for dist, idx in zip(distances[0], indices[0]):
        if idx < 0 or idx >= len(metadata):
            continue
        meta = metadata[idx]
        results.append({
            "scheme_id": meta.get("scheme_id", idx),
            "name": meta.get("name", ""),
            "description": meta.get("description", ""),
            "eligibility": meta.get("eligibility_text", ""),
            "benefits": meta.get("benefits_text", ""),
            "apply_url": meta.get("apply_url", ""),
            "score": float(dist),
        })

    return results


def format_legal_context(results: list[dict]) -> str:
    """Format retrieved legal chunks into a context string for the prompt."""
    if not results:
        return "No relevant legal sections found."

    parts = []
    for i, r in enumerate(results, 1):
        parts.append(
            f"[{i}] {r['code']} Section {r['section_no']}"
            f"{(' – ' + r['title']) if r.get('title') else ''}\n"
            f"{r['text']}"
        )
    return "\n\n".join(parts)


def format_scheme_context(results: list[dict]) -> str:
    """Format retrieved schemes into a context string for the prompt."""
    if not results:
        return "No relevant schemes found."

    parts = []
    for i, r in enumerate(results, 1):
        parts.append(
            f"[{i}] {r['name']}\n"
            f"Description: {r['description']}\n"
            f"Eligibility: {r['eligibility']}\n"
            f"Benefits: {r.get('benefits', 'N/A')}\n"
            f"Apply: {r.get('apply_url', 'N/A')}"
        )
    return "\n\n".join(parts)
