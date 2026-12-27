
import numpy as np
import pytest

from app.services import embeddings


class FakeEmbeddingModel:
    def encode(self, texts, **kwargs):
        return np.ones((len(texts), 384), dtype=np.float32)


def test_generate_passage_embeddings_returns_correct_dimensions(monkeypatch):
    monkeypatch.setattr(
        embeddings,
        "get_embedding_model",
        lambda: FakeEmbeddingModel(),
    )

    result = embeddings.generate_passage_embeddings(
        ["Transformer architecture", "Neural network training"]
    )

    assert len(result) == 2
    assert len(result[0]) == 384
    assert len(result[1]) == 384


def test_generate_passage_embeddings_returns_empty_list():
    assert embeddings.generate_passage_embeddings([]) == []


def test_generate_passage_embeddings_rejects_empty_text(monkeypatch):
    monkeypatch.setattr(
        embeddings,
        "get_embedding_model",
        lambda: FakeEmbeddingModel(),
    )

    with pytest.raises(ValueError):
        embeddings.generate_passage_embeddings(["Valid text", " "])


def test_generate_passage_embeddings_rejects_invalid_batch_size():
    with pytest.raises(ValueError):
        embeddings.generate_passage_embeddings(
            ["Research paper passage"],
            batch_size=0,
        )
