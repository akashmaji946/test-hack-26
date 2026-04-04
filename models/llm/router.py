"""
Model router – selects LLM provider and dispatches generation.
Supports: OpenAI (primary), local GGUF via llama-cpp-python (fallback).
All inference is CPU-only.
"""

import logging

from core.config import LLM_PROVIDER, OPENAI_API_KEY, LOCAL_LLM_PATH

logger = logging.getLogger(__name__)


def select_model(canonical_lang: str = "en", persona: str = "citizen", **kwargs) -> str:
    """
    Return a model identifier string based on configured provider.

    Priority:
      1. OpenAI (if OPENAI_API_KEY is set and LLM_PROVIDER == "openai")
      2. Local GGUF (if LOCAL_LLM_PATH is set)
      3. "none" — pipeline returns retrieved context without LLM generation
    """
    if LLM_PROVIDER == "openai" and OPENAI_API_KEY:
        logger.info("Router selected: openai")
        return "openai"
    if LLM_PROVIDER == "local" and LOCAL_LLM_PATH:
        logger.info("Router selected: local")
        return "local"
    # Auto-detect
    if OPENAI_API_KEY:
        logger.info("Router auto-selected: openai (API key found)")
        return "openai"
    if LOCAL_LLM_PATH:
        logger.info("Router auto-selected: local (model path found)")
        return "local"
    logger.warning("No LLM configured. Set OPENAI_API_KEY or LOCAL_LLM_PATH in .env")
    return "none"


def run_model(model_id: str, prompt: str, **kwargs) -> dict:
    """Dispatch generation to the appropriate runner."""
    if model_id == "openai":
        from models.llm.openai_runner import generate
        return generate(prompt, **kwargs)

    elif model_id == "local":
        from models.llm.local_runner import generate
        return generate(prompt, **kwargs)

    elif model_id == "none":
        return {"text": "", "model_id": "none", "tokens_used": 0}

    else:
        raise ValueError(f"Unknown model_id: {model_id}")
