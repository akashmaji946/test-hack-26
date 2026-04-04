"""
Lightweight sentence embedding generator for building and querying FAISS indexes.
Uses sentence-transformers on CPU.
"""

import logging
from typing import Optional

import numpy as np

from core.config import EMBEDDING_MODEL_NAME

logger = logging.getLogger(__name__)

_model = None


def get_model():
    """Lazy-load the sentence-transformer model."""
    global _model
    if _model is None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is required. "
                "pip install sentence-transformers"
            ) from exc
        logger.info("Loading embedding model: %s", EMBEDDING_MODEL_NAME)
        _model = SentenceTransformer(EMBEDDING_MODEL_NAME, device="cpu")
        logger.info("Embedding model loaded.")
    return _model


def embed_texts(texts: list[str], batch_size: int = 64, show_progress: bool = False) -> np.ndarray:
    """
    Embed a list of texts into dense vectors.

    Returns
    -------
    np.ndarray of shape (len(texts), embedding_dim)
    """
    model = get_model()
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=show_progress,
        normalize_embeddings=True,
    )
    return np.array(embeddings, dtype=np.float32)


def embed_query(query: str) -> np.ndarray:
    """Embed a single query string. Returns shape (1, dim)."""
    return embed_texts([query])


def get_embedding_dim() -> int:
    """Return the dimensionality of the embedding model."""
    model = get_model()
    return model.get_sentence_embedding_dimension()
