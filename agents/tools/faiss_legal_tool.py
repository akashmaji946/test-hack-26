"""
Agentic tool: performs similarity search on the local FAISS index
stored on DBFS for legal document retrieval.
"""

import logging
from typing import Optional

from rag.retriever import search_legal, search_schemes, format_legal_context, format_scheme_context

logger = logging.getLogger(__name__)


def search_legal_docs(
    query: str,
    act_filter: Optional[str] = None,
    top_k: int = 5,
) -> dict:
    """
    Tool interface for the orchestrator to call legal FAISS search.

    Returns
    -------
    dict with keys: results (list[dict]), context_str (formatted for prompt)
    """
    results = search_legal(query, top_k=top_k, act_filter=act_filter)
    context_str = format_legal_context(results)
    return {"results": results, "context_str": context_str}


def search_scheme_docs(query: str, top_k: int = 5) -> dict:
    """
    Tool interface for the orchestrator to call scheme FAISS search.

    Returns
    -------
    dict with keys: results (list[dict]), context_str (formatted for prompt)
    """
    results = search_schemes(query, top_k=top_k)
    context_str = format_scheme_context(results)
    return {"results": results, "context_str": context_str}


def lookup_ipc_bns_mapping(ipc_section: str, mapping_data: list[dict]) -> list[dict]:
    """
    Look up BNS equivalents for an IPC section number from the mapping table.

    Parameters
    ----------
    ipc_section : str
        IPC section number (e.g., "302", "420").
    mapping_data : list[dict]
        Loaded ipc_bns_map records (from Delta table or local JSON).

    Returns
    -------
    list[dict]  Matching mapping rows with ipc_section, bns_section, change_type, notes.
    """
    matches = [
        row for row in mapping_data
        if str(row.get("ipc_section", "")).strip() == ipc_section.strip()
    ]
    if not matches:
        logger.info("No IPC→BNS mapping found for IPC %s", ipc_section)
    return matches
