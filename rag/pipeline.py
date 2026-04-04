"""
End-to-end RAG pipeline: retrieve → build prompt → generate → structure answer.
"""

import logging
from typing import Optional

from core.data_models import LegalAnswer, Citation, ActFilter, Persona
from models.llm.router import select_model, run_model
from rag.retriever import search_legal, search_schemes, format_legal_context, format_scheme_context
from rag.prompts import build_legal_prompt, build_welfare_prompt, build_ipc_bns_prompt

logger = logging.getLogger(__name__)


def run_legal_rag(
    question: str,
    persona: str = "citizen",
    act_filter: str = "ALL",
    canonical_lang: str = "en",
    model_id: Optional[str] = None,
) -> LegalAnswer:
    """
    Full legal RAG: retrieve chunks → build prompt → generate answer.

    Parameters
    ----------
    question : str
        Canonical (English) question text.
    persona : str
        "citizen" or "junior_lawyer".
    act_filter : str
        Act code to filter by, or "ALL".
    canonical_lang : str
        Language of the canonical question.
    model_id : str or None
        Force a specific model; if None, uses the router.

    Returns
    -------
    LegalAnswer
    """
    # 1. Retrieve
    results = search_legal(question, act_filter=act_filter if act_filter != "ALL" else None)

    # 2. Build prompt
    context = format_legal_context(results)
    prompt = build_legal_prompt(question, context, persona)

    # 3. Select model and generate
    if model_id is None:
        model_id = select_model(canonical_lang, persona)
    gen_output = run_model(model_id, prompt)

    # 4. Build citations
    citations = [
        Citation(
            code=r.get("code"),
            section_no=r.get("section_no"),
            title=r.get("title"),
            snippet=r.get("text", "")[:200],
            similarity_score=r.get("score"),
        )
        for r in results
    ]

    # 5. Compute confidence from retrieval scores
    if results:
        max_score = max(r.get("score", 0) for r in results)
        confidence = "high" if max_score > 0.8 else "medium" if max_score > 0.5 else "low"
    else:
        confidence = "low"

    return LegalAnswer(
        answer_text=gen_output["text"],
        citations=citations,
        confidence=confidence,
        model_id=gen_output.get("model_id", model_id),
    )


def run_welfare_rag(
    question: str,
    user_profile_str: str = "Not provided",
    canonical_lang: str = "en",
    model_id: Optional[str] = None,
) -> dict:
    """
    Full welfare RAG: retrieve schemes → build prompt → generate answer.

    Returns
    -------
    dict with keys: answer_text, schemes, model_id
    """
    results = search_schemes(question)
    context = format_scheme_context(results)
    prompt = build_welfare_prompt(question, context, user_profile_str)

    if model_id is None:
        model_id = select_model(canonical_lang, "citizen")
    gen_output = run_model(model_id, prompt)

    return {
        "answer_text": gen_output["text"],
        "schemes": results,
        "model_id": gen_output.get("model_id", model_id),
    }
