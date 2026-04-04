"""
Retriever layer — smart query parsing + vector DB search.

Key features:
  - Extracts section numbers from the query (e.g. "section 300" → 300)
  - Auto-detects act names from the query (e.g. "bns" → BNS filter)
  - Combines exact metadata lookup with semantic search for best results
  - Deduplicates and ranks by score

Backends (set VECTOR_DB in .env):
  chroma_local  – ChromaDB persistent on disk (default)
  chroma_remote – ChromaDB client→server over HTTP
  faiss         – FAISS flat files (no server needed)
"""

import re
import logging
from typing import Optional

from core.config import ACTS, TOP_K_RETRIEVAL, VECTOR_DB
from models.embeddings.embedder import embed_texts, embed_query
from rag.vector_db import (
    upsert_act, search_act, search_acts, get_section,
    get_available_acts, get_db_info,
    # FAISS-specific (still exposed for notebooks that call them directly)
    faiss_build, faiss_save, faiss_load, faiss_search, faiss_exists,
)

logger = logging.getLogger(__name__)

# Pattern to extract section numbers from queries
_SECTION_RE = re.compile(
    r'(?:section|sec\.?|§)\s*(\d+[a-zA-Z]?)'   # "section 300", "sec 300", "§300"
    r'|'
    r'\b(\d{1,4})\s*(?:of|in|under)\b',          # "300 of BNS"
    re.IGNORECASE,
)

# Act name patterns for auto-detection
_ACT_PATTERNS = {
    "BNS": re.compile(r'\b(?:bns|bharatiya\s*nyaya\s*sanhita|nyaya\s*sanhita)\b', re.IGNORECASE),
    "BNSS": re.compile(r'\b(?:bnss|bharatiya\s*nagarik\s*suraksha|nagarik\s*suraksha)\b', re.IGNORECASE),
    "BSA": re.compile(r'\b(?:bsa|bharatiya\s*sakshya|sakshya\s*adhiniyam)\b', re.IGNORECASE),
}


def _extract_section_numbers(query: str) -> list[str]:
    """Extract all section numbers mentioned in the query."""
    nums = set()
    for m in _SECTION_RE.finditer(query):
        num = m.group(1) or m.group(2)
        if num:
            nums.add(num)
    # Also check for bare numbers in context like "bns 300"
    bare = re.findall(r'\b(?:bns|bnss|bsa)\s+(\d+)\b', query, re.IGNORECASE)
    nums.update(bare)
    return list(nums)


def _detect_acts(query: str) -> list[str]:
    """Auto-detect which act(s) the query is about."""
    detected = []
    for code, pattern in _ACT_PATTERNS.items():
        if pattern.search(query):
            detected.append(code)
    return detected


# ---------------------------------------------------------------------------
# Build & save
# ---------------------------------------------------------------------------

def build_index(chunks: list[dict], act_code: str):
    """
    Embed chunks and upsert into the configured vector DB.

    Parameters
    ----------
    chunks : list[dict]  — each must have 'text' key
    act_code : str       — BNS, BNSS, BSA
    """
    texts = [c["text"] for c in chunks]
    logger.info("Embedding %d chunks for %s...", len(texts), act_code)
    embeddings = embed_texts(texts, show_progress=True)

    upsert_act(act_code, chunks, embeddings)
    logger.info("Indexed %d chunks for %s (backend=%s)", len(chunks), act_code, VECTOR_DB)
    return embeddings


def save_index(act_code: str):
    """
    Explicit save — only needed for FAISS backend.
    ChromaDB persists automatically.
    """
    if VECTOR_DB == "faiss":
        faiss_save(act_code)
    else:
        logger.debug("save_index is a no-op for %s backend (auto-persisted)", VECTOR_DB)


# ---------------------------------------------------------------------------
# Query
# ---------------------------------------------------------------------------

def get_loaded_acts() -> list[str]:
    """Return act codes that have vectors in the configured DB."""
    return get_available_acts()


def search(act_code: str, query: str, top_k: int = TOP_K_RETRIEVAL) -> list[dict]:
    """Search a single act. Returns list of dicts with 'score'."""
    q_vec = embed_query(query)
    return search_act(act_code, q_vec, top_k)


def search_multiple(act_codes: list[str], query: str, top_k: int = TOP_K_RETRIEVAL) -> list[dict]:
    """Search multiple acts and return merged top-k."""
    q_vec = embed_query(query)
    return search_acts(act_codes, q_vec, top_k)


def _dedupe(results: list[dict]) -> list[dict]:
    """Remove duplicate chunks by chunk_id, keeping highest score."""
    seen = {}
    for r in results:
        cid = r.get("chunk_id", id(r))
        if cid not in seen or r.get("score", 0) > seen[cid].get("score", 0):
            seen[cid] = r
    return list(seen.values())


def search_legal(query: str, top_k: int = TOP_K_RETRIEVAL, act_filter: Optional[str] = None) -> list[dict]:
    """
    Smart legal search — combines section lookup + semantic search.

    1. Extract section numbers from query → exact metadata lookup
    2. Auto-detect act from query if no filter set
    3. Semantic vector search
    4. Merge, dedupe, rank by score
    """
    available = get_loaded_acts()
    if not available:
        logger.warning("No indexes available in %s", VECTOR_DB)
        return []

    # Auto-detect act from query if no explicit filter
    if not act_filter or act_filter == "ALL":
        detected = _detect_acts(query)
        if detected:
            act_filter = detected[0] if len(detected) == 1 else None
            logger.info("Auto-detected act(s) from query: %s → filter=%s", detected, act_filter)

    # Determine which acts to search
    if act_filter and act_filter != "ALL" and act_filter in available:
        target_acts = [act_filter]
    else:
        target_acts = available

    all_results = []

    # Step 1: Extract section numbers and do exact metadata lookup
    section_nums = _extract_section_numbers(query)
    if section_nums:
        logger.info("Extracted section number(s) from query: %s", section_nums)
        for sec_num in section_nums:
            for act_code in target_acts:
                exact = get_section(act_code, sec_num)
                if exact:
                    logger.info("Exact match: %s section %s → %d chunks", act_code, sec_num, len(exact))
                    all_results.extend(exact)

    # Step 2: Semantic search
    semantic = search_multiple(target_acts, query, top_k=top_k)
    all_results.extend(semantic)

    # Step 3: Deduplicate and sort by score
    all_results = _dedupe(all_results)
    all_results.sort(key=lambda x: x.get("score", 0), reverse=True)
    return all_results[:top_k]


def format_legal_context(results: list[dict]) -> str:
    """Format retrieved chunks into a context string for the prompt."""
    if not results:
        return "No relevant legal sections found."
    parts = []
    for i, r in enumerate(results, 1):
        act = r.get("act", r.get("code", "?"))
        sec = r.get("section_number", r.get("section_no", "?"))
        title = r.get("title", "")
        text = r.get("text", "")
        score = r.get("score", 0)
        header = f"[{i}] {act} Section {sec}"
        if title:
            header += f" – {title}"
        header += f"  (relevance: {score:.2f})"
        parts.append(f"{header}\n{text}")
    return "\n\n".join(parts)
