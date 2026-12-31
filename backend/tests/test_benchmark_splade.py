"""SPLADE in the benchmark, with a fake encoder. No model is downloaded.

Everything is invented. The fake "embedding" counts words from a small
vocabulary, so every score can be worked out by hand.
"""

import re
from dataclasses import replace

import pytest
import torch

from app.services import sparse_search
from app.services.sparse_search import SparseConfig, SparseRetrievalError
from benchmark import adapters, runner
from benchmark.adapters import (
    PROFILES,
    AdapterError,
    Profile,
    SpladeRetriever,
    build_system,
    memory_store,
)
from benchmark.passages import Passage, text_sha256
from test_benchmark import A1, A2, B1, B2, C1, C2, Fixture
from test_benchmark_metrics import make_corpus
from test_benchmark_runner import (
    Fixed,
    Workspace,
    fake_encoder,  # noqa: F401  (fixture)
    fake_reranker,  # noqa: F401  (fixture)
    read,
)

VOCABULARY = [
    "alpha", "beta", "gamma", "gates", "attention", "trees", "shared",
    "header", "method", "gate",
]
TOP = Profile("top1", 1)


class FakeSparseModel:
    def __init__(self):
        self.calls = []
        self.tokenizer = lambda texts, **kwargs: {
            "input_ids": [t.split() for t in texts]
        }

    def _encode(self, method, texts, **kwargs):
        self.calls.append((method, len(texts), kwargs["max_active_dims"]))
        rows = [re.findall(r"\w+", t.lower()) for t in texts]
        return torch.tensor(
            [[float(row.count(term)) for term in VOCABULARY] for row in rows]
        ).to_sparse()

    def encode_document(self, texts, **kwargs):
        return self._encode("encode_document", texts, **kwargs)

    def encode_query(self, texts, **kwargs):
        return self._encode("encode_query", texts, **kwargs)


@pytest.fixture
def model(monkeypatch):
    """Replace the real loader, for adapters and for the command line."""
    fake = FakeSparseModel()
    fake.loads = []

    def load(config, device):
        fake.loads.append((config.revision, device))
        return fake

    monkeypatch.setattr(sparse_search, "_load_sparse_encoder", load)
    return fake


@pytest.fixture
def corpus(tmp_path):
    return Fixture(tmp_path).corpus()


def splade(store):
    return SpladeRetriever(store, SparseConfig(device="cpu"))


def system(system_id, corpus, **extra):
    store = memory_store(corpus)
    built = build_system(
        system_id, store, extra={"splade": splade(store), **extra}
    )
    built.retriever.prepare()
    return built


def pairs(results):
    return [(r.passage_id, r.score) for r in results]


# ----- standalone -------------------------------------------------------------


def test_scores_are_sparse_dot_products(corpus, model):
    results = system("splade", corpus).retrieve("gamma trees", PROFILES["standard"])

    # C1 has both words, C2 only "gamma". The other four share no term.
    assert pairs(results) == [(C1.passage_id, 2.0), (C2.passage_id, 1.0)]
    assert [(r.paper_id, r.rank, r.stage) for r in results] == [
        ("paper-c", 1, "splade"), ("paper-c", 2, "splade"),
    ]


def test_documents_and_queries_are_encoded_separately_and_model_is_lazy(corpus, model):
    store = memory_store(corpus)
    built = build_system("splade", store, extra={"splade": splade(store)})
    assert model.loads == []

    built.retriever.prepare()
    built.retrieve("gates", TOP)

    assert model.calls == [
        ("encode_document", 6, 192), ("encode_query", 1, 50),
    ]
    assert model.loads == [(sparse_search.MODEL_REVISION, "cpu")]


def test_ties_and_top_k(corpus, model):
    built = system("splade", corpus)

    assert pairs(built.retrieve("shared header", PROFILES["standard"])) == [
        (A2.passage_id, 2.0), (B2.passage_id, 2.0),
    ]
    assert pairs(built.retrieve("shared header", TOP)) == [(A2.passage_id, 2.0)]


@pytest.mark.parametrize("profile, depth", [("standard", 100), ("api_parity", 20)])
def test_profile_depth_keeps_the_lowest_ids_among_ties(model, profile, depth):
    base = make_corpus(["p01-000"])
    passages = {
        f"p01-{n:03}": Passage(
            f"p01-{n:03}", "p01", "0" * 64, 1, 0, 1, text_sha256("gate"), "gate"
        )
        for n in range(130)
    }
    results = system("splade", replace(base, passages=passages)).retrieve(
        "gate", PROFILES[profile]
    )

    assert [r.passage_id for r in results] == [f"p01-{n:03}" for n in range(depth)]


def test_empty_inputs(corpus, model):
    built = system("splade", corpus)

    assert built.retrieve("nothing matches this", TOP) == []
    with pytest.raises(ValueError, match="empty"):
        built.retrieve("   ", TOP)


def test_search_needs_prepare(corpus, model):
    with pytest.raises(SparseRetrievalError, match="Index passages"):
        splade(memory_store(corpus)).rank("gates", 1, {})


def test_model_loading_error(corpus, monkeypatch):
    def fail(config, device):
        raise OSError("weights are not cached")

    monkeypatch.setattr(sparse_search, "_load_sparse_encoder", fail)

    with pytest.raises(SparseRetrievalError, match="weights are not cached"):
        splade(memory_store(corpus)).prepare()


def test_the_corpus_matrix_is_never_densified(corpus, model, monkeypatch):
    densified = []
    original = torch.Tensor.to_dense

    def spy(tensor, *args, **kwargs):
        densified.append(tuple(tensor.shape))
        return original(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to_dense", spy)
    built = system("splade", corpus)
    built.retrieve("gamma trees", PROFILES["standard"])
    built.retriever.settings(), built.retriever.statistics()

    assert built.retriever.sparse._matrix.is_sparse
    # Only the one-column score vector may become dense.
    assert all(shape[1] == 1 for shape in densified)


def test_systems_that_need_splade_refuse_without_it(corpus):
    for system_id in ("splade", "bge_splade", "bm25_bge_splade+ce"):
        with pytest.raises(AdapterError, match="splade"):
            build_system(system_id, memory_store(corpus))


# ----- fusion and reranking ---------------------------------------------------


def test_bge_splade_fusion(corpus, model, fake_encoder):
    # Dense order: A1, B1, A2, B2, C2, C1. SPLADE: C1, C2.
    results = system("bge_splade", corpus).retrieve("gamma trees", PROFILES["standard"])

    scores = dict(pairs(results))
    assert scores[C1.passage_id] == pytest.approx(1 / 66 + 1 / 61)
    assert scores[C2.passage_id] == pytest.approx(1 / 65 + 1 / 62)
    assert scores[A1.passage_id] == pytest.approx(1 / 61)
    assert [r.passage_id for r in results][:3] == [
        C1.passage_id, C2.passage_id, A1.passage_id,
    ]


def three_way(corpus, semantic, keyword, sparse):
    built = build_system(
        "bm25_bge_splade", memory_store(corpus), extra={"splade": sparse}
    )
    built.retriever.semantic, built.retriever.keyword = semantic, keyword
    return built


def fixed(*passages):
    return Fixed(*[(p.passage_id, 10.0 - n) for n, p in enumerate(passages)])


def test_three_way_fusion_sums_all_three_lists(corpus):
    built = three_way(corpus, fixed(A1, B1), fixed(B1), fixed(C1, B1))

    assert pairs(built.retrieve("q", PROFILES["standard"])) == [
        (B1.passage_id, pytest.approx(1 / 62 + 1 / 61 + 1 / 62)),
        (A1.passage_id, pytest.approx(1 / 61)),
        (C1.passage_id, pytest.approx(1 / 61)),
    ]


def test_three_way_permuted_ranks_tie_exactly(corpus):
    # Each passage holds ranks 1, 2 and 3 once.
    built = three_way(
        corpus, fixed(C1, B1, A1), fixed(B1, A1, C1), fixed(A1, C1, B1)
    )
    results = built.retrieve("q", PROFILES["standard"])

    assert len({r.score for r in results}) == 1
    assert [r.passage_id for r in results] == [
        A1.passage_id, B1.passage_id, C1.passage_id,
    ]


@pytest.mark.parametrize("profile, depth", [("standard", 100), ("api_parity", 20)])
def test_three_way_gives_every_source_the_profile_depth(corpus, profile, depth):
    sources = fixed(A1), fixed(B1), fixed(C1)

    three_way(corpus, *sources).retrieve("q", PROFILES[profile])

    assert [s.depths for s in sources] == [[depth]] * 3


@pytest.mark.parametrize("system_id", [
    "splade+ce", "bge_splade+ce", "bm25_bge_splade+ce",
])
def test_the_production_cross_encoder_reranks(
    corpus, model, fake_encoder, fake_reranker, monkeypatch, system_id
):
    fake_reranker.update({C2.text: 0.9, C1.text: 0.2})
    called = []
    original = adapters.reranking.rerank_results
    monkeypatch.setattr(
        adapters.reranking, "rerank_results",
        lambda *args, **kwargs: called.append(1) or original(*args, **kwargs),
    )

    results = system(system_id, corpus).retrieve("gamma trees", PROFILES["standard"])

    assert called == [1]
    assert pairs(results)[:2] == [(C2.passage_id, 0.9), (C1.passage_id, 0.2)]


# ----- runner -----------------------------------------------------------------


@pytest.fixture
def work(tmp_path):
    return Workspace(tmp_path)


def run(work, system_id, **kwargs):
    dataset = work.dataset()
    store = memory_store(dataset.corpus)
    built = build_system(system_id, store, extra={"splade": splade(store)})
    return work.run(built, dataset, **kwargs)


def test_run_records_the_model_and_index_and_scores(work, model):
    directory = run(work, "splade")
    record = read(directory / "run.json")

    assert record["state"] == "completed"
    assert record["models"] == [{
        "role": "encoder", "id": sparse_search.MODEL_NAME,
        "license": "Apache-2.0", "revision": sparse_search.MODEL_REVISION,
    }]
    config = record["retrieval_config"]
    assert (config["max_active_dims"], config["query_max_active_dims"]) == (192, 50)
    assert config["splade_device"] == "cpu"
    assert record["index"]["splade_dimensions"] == len(VOCABULARY)
    assert record["index"]["splade_nonzeros_max"] > 0
    assert set(record["latency_ms"]) == {"encode", "search", "total"}

    report = read(runner.score_run(directory, work.dataset()) / "results.json")
    # q1 "alpha gates" finds A1. q2 "trees beta" ties B1 and C1; one of two groups.
    assert report["metrics"]["recall_at_10"] == 0.75


def test_two_encoders_do_not_overwrite_each_other(
    work, model, fake_encoder, monkeypatch
):
    monkeypatch.setattr(runner, "cached_revision", lambda name: "dense-revision")
    record = read(run(work, "bm25_bge_splade") / "run.json")

    assert [m["revision"] for m in record["models"]] == [
        "dense-revision", sparse_search.MODEL_REVISION,
    ]
    assert record["retrieval_config"]["max_seq_length"] == 512
    assert record["retrieval_config"]["splade_max_seq_length"] == 512
    assert {"truncated_passages", "splade_truncated_passages"} <= set(record["index"])


def test_a_model_that_cannot_load_fails_the_run(work, monkeypatch):
    def fail(config, device):
        raise OSError("weights are not cached")

    monkeypatch.setattr(sparse_search, "_load_sparse_encoder", fail)
    record = read(run(work, "splade") / "run.json")

    assert record["state"] == "failed"
    assert "weights are not cached" in record["failures"][0]["error"]


def test_command_line_runs_splade(work, model, capsys, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    paths = work.paths

    assert runner.main([
        "retrieve", "--split", "dev", "--system", "splade",
        "--profile", "api_parity", "--splade-device", "cpu", "--repeats", "1",
        "--questions", str(paths.questions), "--public-dir", str(paths.public_dir),
        "--private-dir", str(paths.private_dir),
        "--hash-record", str(paths.hash_record),
    ]) == 0
    assert "completed" in capsys.readouterr().out
