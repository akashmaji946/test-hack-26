"""
End-to-end RAG pipeline: retrieve → build prompt → generate → structure answer.
Works with OpenAI, local GGUF, or no LLM (returns context-only).
"""

import logging
from typing import Optional

from core.data_models import LegalAnswer, Citation
from models.llm.router import select_model, run_model
from rag.retriever import search_legal, format_legal_context
from rag.prompts import build_legal_prompt

logger = logging.getLogger(__name__)


def run_legal_rag(
    question: str,
    persona: str = "citizen",
    act_filter: str = "ALL",
    canonical_lang: str = "en",
    model_id: Optional[str] = None,
    top_k: int = 5,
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
        Act code to filter by (BNS, BNSS, BSA), or "ALL".
    canonical_lang : str
        Language of the canonical question.
    model_id : str or None
        Force a specific model; if None, uses the router.
    top_k : int
        Number of chunks to retrieve.

    Returns
    -------
    LegalAnswer
    """
    # 1. Retrieve from vector DB (smart: section lookup + semantic search)
    results = search_legal(question, top_k=top_k, act_filter=act_filter if act_filter != "ALL" else None)

    # 2. Build prompt
    context = format_legal_context(results)
    prompt = build_legal_prompt(question, context, persona)

    # 3. Select model and generate
    if model_id is None:
        model_id = select_model(canonical_lang, persona)
    gen_output = run_model(model_id, prompt)

    # 4. If no LLM generated text, return the retrieved context as the answer
    answer_text = gen_output.get("text", "")
    if not answer_text.strip():
        answer_text = (
            "**Retrieved Legal Sections** (no LLM configured — showing raw context):\n\n"
            + context
        )

    # 5. Build citations
    citations = [
        Citation(
            code=r.get("act", r.get("code", "")),
            section_no=r.get("section_number", r.get("section_no", "")),
            title=r.get("title", ""),
            snippet=r.get("text", "")[:200],
            similarity_score=r.get("score"),
        )
        for r in results
    ]

    # 6. Compute confidence from retrieval scores
    if results:
        max_score = max(r.get("score", 0) for r in results)
        confidence = "high" if max_score > 0.8 else "medium" if max_score > 0.5 else "low"
    else:
        confidence = "low"

    return LegalAnswer(
        answer_text=answer_text,
        citations=citations,
        confidence=confidence,
        model_id=gen_output.get("model_id", model_id or "none"),
    )
