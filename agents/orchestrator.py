"""
Orchestrator Agent – core routing agent that classifies intent,
detects target acts, and delegates to the legal agent.
Single entry point called by the UI layer.

Supports two calling conventions:
  1. handle(question: str, ...) — simple string-based (used by Streamlit UI)
  2. handle_query(query: UserQuery) — Pydantic model-based
"""

import logging
from typing import Optional

from core.data_models import (
    UserQuery, OrchestratorResponse, Intent, LegalAnswer,
)
from models.nlp_classifier.intent_classifier import classify
from agents.legal_agent import handle as legal_handle
from rag.retriever import get_loaded_acts

logger = logging.getLogger(__name__)

DISCLAIMER = (
    "⚠️ **Disclaimer**: This is for informational purposes only and does NOT "
    "constitute legal advice. Please consult a qualified advocate for specific cases."
)


def handle(
    question: str,
    act_filter: Optional[str] = None,
    persona: Optional[str] = None,
    top_k: int = 5,
) -> dict:
    """
    Simple string-based entry point (used by Streamlit UI).

    Parameters
    ----------
    question : str
        Raw user question.
    act_filter : str or None
        "BNS", "BNSS", "BSA", "ALL", or None (auto-detect).
    persona : str or None
        "citizen" or "junior_lawyer".
    top_k : int
        Number of chunks to retrieve.

    Returns
    -------
    dict with keys: question, answer, results, detected_acts, persona,
                    disclaimer, citations, confidence, model_id
    """
    if persona is None:
        persona = "citizen"

    # Check which indexes are available
    available = get_loaded_acts()
    if not available:
        return {
            "question": question,
            "answer": (
                "❌ No FAISS indexes found. Please build them first.\n\n"
                "Run: `python build_indexes.py`\n"
                "Or run notebooks 01-03."
            ),
            "results": [],
            "detected_acts": [],
            "persona": persona,
            "disclaimer": DISCLAIMER,
            "citations": [],
            "confidence": "low",
            "model_id": "none",
        }

    # Determine act filter
    af = act_filter if act_filter and act_filter != "ALL" else "ALL"

    # Route to legal agent
    legal_answer: LegalAnswer = legal_handle(
        query=question,
        persona=persona,
        act_filter=af,
        canonical_lang="en",
        top_k=top_k,
    )

    # Build result dict
    results = []
    for c in legal_answer.citations:
        results.append({
            "act": c.code or "?",
            "section_number": c.section_no or "?",
            "title": c.title or "",
            "text": c.snippet or "",
            "score": c.similarity_score or 0,
        })

    return {
        "question": question,
        "answer": legal_answer.answer_text,
        "results": results,
        "detected_acts": [af] if af != "ALL" else available,
        "persona": persona,
        "disclaimer": DISCLAIMER,
        "citations": legal_answer.citations,
        "confidence": legal_answer.confidence,
        "model_id": legal_answer.model_id,
    }


def handle_query(query: UserQuery) -> OrchestratorResponse:
    """Pydantic model-based entry point (for advanced use)."""
    intent = classify(query.text)
    logger.info("Classified intent: %s", intent)

    legal_answer: LegalAnswer = legal_handle(
        query=query.text,
        persona=query.persona.value,
        act_filter=query.act_filter.value,
        canonical_lang=query.user_lang,
    )

    return OrchestratorResponse(
        answer_text=legal_answer.answer_text,
        intent=intent,
        citations=legal_answer.citations,
        confidence=legal_answer.confidence,
        model_ids_used=[legal_answer.model_id],
        disclaimer=DISCLAIMER,
        original_lang=query.user_lang,
    )
