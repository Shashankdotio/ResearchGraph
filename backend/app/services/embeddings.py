
from functools import lru_cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIMENSIONS = 384


def _detect_device() -> str:
    """Return "mps" when Apple's GPU backend is available, else "cpu"."""
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"


@lru_cache(maxsize=1)
def get_embedding_model() -> "SentenceTransformer":
    """Load and cache the local BGE embedding model."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        MODEL_NAME,
        device=_detect_device(),
    )


def generate_passage_embedding(text: str) -> list[float]:
    """Generate a normalized embedding for a research passage."""
    if not text or not text.strip():
        raise ValueError("Text cannot be empty.")

    model = get_embedding_model()

    embedding = model.encode(
        text,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )

    if len(embedding) != EMBEDDING_DIMENSIONS:
        raise ValueError("Unexpected embedding dimensions.")

    return embedding.tolist()


def generate_query_embedding(text: str) -> list[float]:
    """Generate an embedding optimized for searching passages."""
    if not text or not text.strip():
        raise ValueError("Query cannot be empty.")

    query = (
        "Represent this sentence for searching relevant passages: "
        + text.strip()
    )

    return generate_passage_embedding(query)


def generate_passage_embeddings(
    texts: list[str],
    batch_size: int = 32,
) -> list[list[float]]:
    """Generate normalized embeddings for multiple research passages."""

    if batch_size <= 0:
        raise ValueError("Batch size must be positive.")

    if not texts:
        return []

    if any(not text or not text.strip() for text in texts):
        raise ValueError("All passages must contain non-empty text.")

    model = get_embedding_model()

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )

    if embeddings.shape != (len(texts), EMBEDDING_DIMENSIONS):
        raise ValueError("Unexpected embedding dimensions.")

    return embeddings.tolist()
