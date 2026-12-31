"""Sparse retrieval tests with a fake encoder. No model is downloaded."""

from unittest.mock import patch

import pytest
import torch

from app.services import sparse_search
from app.services.sparse_search import (
    Passage,
    SparseConfig,
    SparseRetrievalError,
    SparseRetriever,
)

VOCABULARY = ["sparse", "retrieval", "fall", "detection", "forecasting", "lstm"]


class FakeTokenizer:
    def __call__(self, texts, truncation=False, verbose=False):
        return {"input_ids": [text.split() for text in texts]}


class FakeEncoder:
    """Term-count "embeddings" returned as real torch sparse tensors."""

    tokenizer = FakeTokenizer()

    def __init__(self, fail_with=None):
        self.fail_with = fail_with
        self.calls = []

    def _encode(self, method, texts, **kwargs):
        self.calls.append((method, list(texts), kwargs))

        if self.fail_with:
            raise self.fail_with

        dense = torch.tensor(
            [[float(text.lower().split().count(term)) for term in VOCABULARY]
             for text in texts]
        )
        return dense.to_sparse()

    def encode_document(self, texts, **kwargs):
        return self._encode("encode_document", texts, **kwargs)

    def encode_query(self, texts, **kwargs):
        return self._encode("encode_query", texts, **kwargs)


class Loader:
    def __init__(self, *models):
        self.models = list(models) or [FakeEncoder()]
        self.devices = []

    def __call__(self, config, device):
        self.devices.append(device)
        model = self.models[min(len(self.devices), len(self.models)) - 1]

        if isinstance(model, Exception):
            raise model

        return model


CORPUS = [
    Passage(1, "sparse retrieval sparse"),
    Passage(2, "fall detection"),
    Passage(3, "retrieval"),
    Passage(4, "forecasting lstm"),
]


def build(passages=CORPUS, loader=None, **config):
    config.setdefault("device", "cpu")
    retriever = SparseRetriever(SparseConfig(**config), model_loader=loader or Loader())
    retriever.index(passages)
    return retriever


# ----- model loading ---------------------------------------------------------


def test_model_is_loaded_lazily_and_once():
    loader = Loader()
    retriever = SparseRetriever(SparseConfig(device="cpu"), model_loader=loader)
    assert loader.devices == []

    retriever.index(CORPUS)
    retriever.search("sparse")
    retriever.search("fall")

    assert loader.devices == ["cpu"]


def test_real_loader_passes_configuration_to_sparse_encoder():
    config = SparseConfig(device="cpu", max_seq_length=256, local_files_only=True)

    with patch("sentence_transformers.SparseEncoder") as encoder:
        model = sparse_search._load_sparse_encoder(config, "cpu")

    args, kwargs = encoder.call_args
    assert args == (sparse_search.MODEL_NAME,)
    assert kwargs["revision"] == sparse_search.MODEL_REVISION
    assert kwargs["device"] == "cpu"
    assert kwargs["local_files_only"] is True
    assert kwargs["model_kwargs"] == {"dtype": torch.float32, "use_safetensors": True}
    assert model.max_seq_length == 256


def test_documents_and_queries_use_their_own_encoding_and_caps():
    model = FakeEncoder()
    retriever = build(loader=Loader(model))
    retriever.search("  sparse  ")

    (doc_method, _, doc_kwargs), (query_method, query_texts, query_kwargs) = model.calls
    assert (doc_method, query_method) == ("encode_document", "encode_query")
    assert doc_kwargs["max_active_dims"] == 192
    assert query_kwargs["max_active_dims"] == 50
    assert doc_kwargs["convert_to_sparse_tensor"] is True
    assert query_texts == ["sparse"]


def test_auto_device_prefers_mps():
    loader = Loader()
    with patch.object(sparse_search, "_device_available", return_value=True):
        build(loader=loader, device=None)

    assert loader.devices == ["mps"]


def test_unavailable_device_falls_back_to_cpu():
    loader = Loader()
    with patch.object(sparse_search, "_device_available", return_value=False):
        retriever = build(loader=loader, device="mps")

    assert loader.devices == ["cpu"]
    assert "not available" in retriever.metadata()["device_fallback_reason"]


def test_load_failure_on_accelerator_falls_back_to_cpu():
    loader = Loader(RuntimeError("mps broke"), FakeEncoder())
    with patch.object(sparse_search, "_device_available", return_value=True):
        retriever = build(loader=loader, device="mps")

    assert loader.devices == ["mps", "cpu"]
    assert retriever.metadata()["device_used"] == "cpu"


def test_encoding_failure_on_accelerator_falls_back_to_cpu():
    loader = Loader(FakeEncoder(fail_with=NotImplementedError("no op")), FakeEncoder())
    with patch.object(sparse_search, "_device_available", return_value=True):
        retriever = build(loader=loader, device="mps")

    assert loader.devices == ["mps", "cpu"]
    assert retriever.metadata()["corpus_device"] == "cpu"
    assert retriever.search("fall")[0].passage_id == 2


def test_load_failure_on_cpu_raises_clear_error():
    with pytest.raises(SparseRetrievalError, match="Could not load"):
        build(loader=Loader(OSError("no network")))


def test_encoding_failure_on_cpu_raises_clear_error():
    with pytest.raises(SparseRetrievalError, match="encoding failed"):
        build(loader=Loader(FakeEncoder(fail_with=RuntimeError("boom"))))


# ----- representation and scoring -------------------------------------------


def test_passage_matrix_stays_sparse_without_densifying_it():
    retriever = build()

    assert retriever._matrix.is_sparse
    assert retriever._matrix.shape == (4, len(VOCABULARY))

    original = torch.Tensor.to_dense
    densified = []

    def spy(tensor, *args, **kwargs):
        densified.append(tuple(tensor.shape))
        return original(tensor, *args, **kwargs)

    with patch.object(torch.Tensor, "to_dense", spy):
        retriever.search("sparse retrieval")

    assert all(shape == (4, 1) for shape in densified)


def test_dense_encoder_output_is_rejected():
    class DenseEncoder(FakeEncoder):
        def encode_document(self, texts, **kwargs):
            return torch.ones(len(texts), len(VOCABULARY))

    with pytest.raises(SparseRetrievalError, match="dense"):
        build(loader=Loader(DenseEncoder()))


def test_scores_are_dot_products_and_ranking_is_correct():
    results = build().search("sparse retrieval")

    assert [(r.passage_id, r.score, r.rank) for r in results] == [
        (1, 3.0, 1),
        (3, 1.0, 2),
    ]


def test_passages_without_shared_terms_are_not_returned():
    assert build().search("unknownterm") == []


def test_ties_are_broken_by_passage_id():
    passages = [Passage("b", "fall"), Passage("c", "fall"), Passage("a", "fall")]
    results = build(passages).search("fall", top_k=2)

    assert [r.passage_id for r in results] == ["a", "b"]


# ----- top-k, empty input and errors ----------------------------------------


def test_top_k_limits_results():
    retriever = build()

    assert len(retriever.search("retrieval", top_k=1)) == 1
    assert len(retriever.search("retrieval", top_k=50)) == 2


@pytest.mark.parametrize("top_k", [0, -1])
def test_invalid_top_k_is_rejected(top_k):
    with pytest.raises(ValueError, match="limit must be positive"):
        build().search("fall", top_k=top_k)


@pytest.mark.parametrize("query", ["", "   "])
def test_empty_query_is_rejected(query):
    with pytest.raises(ValueError, match="query cannot be empty"):
        build().search(query)


def test_empty_corpus_returns_nothing_without_loading_the_model():
    loader = Loader()
    retriever = build([], loader=loader)

    assert retriever.search("fall") == []
    assert loader.devices == []


def test_search_before_indexing_is_an_error():
    with pytest.raises(SparseRetrievalError, match="Index passages"):
        SparseRetriever(model_loader=Loader()).search("fall")


@pytest.mark.parametrize(
    "passages, message",
    [
        ([Passage(1, "fall"), Passage(1, "lstm")], "unique"),
        ([Passage(1, "fall"), Passage("2", "lstm")], "same type"),
        ([Passage(1, "  ")], "non-empty"),
    ],
)
def test_invalid_corpus_is_rejected(passages, message):
    with pytest.raises(ValueError, match=message):
        build(passages)


@pytest.mark.parametrize(
    "setting", [{"device": "tpu"}, {"batch_size": 0}, {"max_seq_length": -1}]
)
def test_invalid_configuration_is_rejected(setting):
    with pytest.raises(ValueError):
        SparseConfig(**setting)


def test_metadata_records_model_configuration_and_index_statistics():
    metadata = build(max_seq_length=2).metadata()

    assert metadata["config"]["model_name"] == sparse_search.MODEL_NAME
    assert metadata["config"]["revision"] == sparse_search.MODEL_REVISION
    assert metadata["device_used"] == "cpu"
    assert metadata["index"]["passages"] == 4
    assert metadata["index"]["dimensions"] == len(VOCABULARY)
    assert metadata["index"]["nonzeros_max"] == 2
    assert metadata["index"]["nonzeros_mean"] == pytest.approx(1.75)
    assert metadata["index"]["truncated_passages"] == 1
