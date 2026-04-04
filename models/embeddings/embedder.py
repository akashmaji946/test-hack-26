"""
Embedding generator — supports two backends:

  openai      → OpenAI Embeddings API (text-embedding-3-small, etc.)
  huggingface → Local sentence-transformers on CPU (needs HF_TOKEN for gated models)

Set EMBEDDING_PROVIDER in .env to choose.
"""

import logging
from typing import Optional

import numpy as np

from core.config import (
    EMBEDDING_PROVIDER,
    OPENAI_API_KEY, OPENAI_EMBEDDING_MODEL, OPENAI_BASE_URL,
    HF_EMBEDDING_MODEL, HF_TOKEN,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# HuggingFace (local, CPU-only) backend
# ---------------------------------------------------------------------------

_hf_model = None


def _get_hf_model():
    """Lazy-load the sentence-transformer model."""
    global _hf_model
    if _hf_model is not None:
        return _hf_model
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ImportError(
            "sentence-transformers is required for huggingface embeddings. "
            "pip install sentence-transformers"
        ) from exc

    kwargs = {"device": "cpu"}
    if HF_TOKEN:
        kwargs["token"] = HF_TOKEN

    logger.info("Loading HuggingFace embedding model: %s", HF_EMBEDDING_MODEL)
    _hf_model = SentenceTransformer(HF_EMBEDDING_MODEL, **kwargs)
    logger.info("HuggingFace embedding model loaded (dim=%d).", _hf_model.get_sentence_embedding_dimension())
    return _hf_model


def _embed_hf(texts: list[str], batch_size: int = 64, show_progress: bool = False) -> np.ndarray:
    model = _get_hf_model()
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=show_progress,
        normalize_embeddings=True,
    )
    return np.array(embeddings, dtype=np.float32)


def _hf_dim() -> int:
    return _get_hf_model().get_sentence_embedding_dimension()


# ---------------------------------------------------------------------------
# OpenAI backend
# ---------------------------------------------------------------------------

_openai_client = None


def _get_openai_client():
    global _openai_client
    if _openai_client is not None:
        return _openai_client
    try:
        import openai
    except ImportError as exc:
        raise ImportError("openai is required. pip install openai") from exc

    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY is required for OpenAI embeddings. Set it in .env")

    kwargs = {"api_key": OPENAI_API_KEY}
    if OPENAI_BASE_URL:
        kwargs["base_url"] = OPENAI_BASE_URL

    _openai_client = openai.OpenAI(**kwargs)
    logger.info("OpenAI embedding client ready (model=%s)", OPENAI_EMBEDDING_MODEL)
    return _openai_client


def _embed_openai(texts: list[str], batch_size: int = 2048, show_progress: bool = False) -> np.ndarray:
    """Call OpenAI Embeddings API in batches."""
    client = _get_openai_client()
    all_embeddings = []

    # OpenAI allows up to 2048 inputs per request
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        if show_progress:
            logger.info("OpenAI embedding batch %d/%d (%d texts)",
                        i // batch_size + 1,
                        (len(texts) + batch_size - 1) // batch_size,
                        len(batch))
        response = client.embeddings.create(
            model=OPENAI_EMBEDDING_MODEL,
            input=batch,
        )
        batch_emb = [item.embedding for item in response.data]
        all_embeddings.extend(batch_emb)

    emb = np.array(all_embeddings, dtype=np.float32)
    # Normalize for cosine similarity
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    emb = emb / norms
    return emb


def _openai_dim() -> int:
    """Get embedding dimension by embedding a test string."""
    emb = _embed_openai(["test"])
    return emb.shape[1]


# ---------------------------------------------------------------------------
# Unified public API
# ---------------------------------------------------------------------------

def embed_texts(texts: list[str], batch_size: int = 64, show_progress: bool = False) -> np.ndarray:
    """
    Embed a list of texts into dense vectors using the configured provider.

    Returns
    -------
    np.ndarray of shape (len(texts), embedding_dim)
    """
    if EMBEDDING_PROVIDER == "openai":
        return _embed_openai(texts, batch_size=min(batch_size, 2048), show_progress=show_progress)
    elif EMBEDDING_PROVIDER == "huggingface":
        return _embed_hf(texts, batch_size=batch_size, show_progress=show_progress)
    else:
        raise ValueError(
            f"Unknown EMBEDDING_PROVIDER: {EMBEDDING_PROVIDER}. "
            "Use 'openai' or 'huggingface'"
        )


def embed_query(query: str) -> np.ndarray:
    """Embed a single query string. Returns shape (1, dim)."""
    return embed_texts([query])


def get_embedding_dim() -> int:
    """Return the dimensionality of the current embedding model."""
    if EMBEDDING_PROVIDER == "openai":
        return _openai_dim()
    elif EMBEDDING_PROVIDER == "huggingface":
        return _hf_dim()
    else:
        raise ValueError(f"Unknown EMBEDDING_PROVIDER: {EMBEDDING_PROVIDER}")
