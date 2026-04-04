"""
Model router – selects which LLM to use based on language, persona, and complexity.
"""

import logging
from typing import Optional

logger = logging.getLogger(__name__)


def select_model(
    canonical_lang: str = "en",
    persona: str = "citizen",
    complexity: str = "normal",
) -> str:
    """
    Return a model identifier string.

    Rules
    -----
    - Default: param1
    - Hindi + citizen persona: airavata (if available), else param1
    - Future: pluggable for more models
    """
    if canonical_lang == "hi" and persona == "citizen":
        try:
            from models.llm.airavata_runner import get_model as _check
            _check()
            logger.info("Router selected: airavata (Hindi citizen)")
            return "airavata"
        except Exception:
            logger.info("Airavata not available, falling back to param1")
            return "param1"

    logger.info("Router selected: param1 (default)")
    return "param1"


def run_model(model_id: str, prompt: str, **kwargs) -> dict:
    """Dispatch generation to the appropriate runner."""
    if model_id == "param1":
        from models.llm.param1_runner import generate
        return generate(prompt, **kwargs)
    elif model_id == "airavata":
        try:
            from models.llm.airavata_runner import generate
            return generate(prompt, **kwargs)
        except ImportError:
            logger.warning("Airavata runner not found, falling back to param1")
            from models.llm.param1_runner import generate
            return generate(prompt, **kwargs)
    else:
        raise ValueError(f"Unknown model_id: {model_id}")
