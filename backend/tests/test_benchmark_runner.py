"""Adapter and runner tests.

Everything is invented. Both models are replaced by fakes, so nothing is
downloaded and no number here says anything about a real system.
"""

import copy
import csv
import io
import json
import os
from dataclasses import replace
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from app.database import Base
from app.models.database import PaperRecord
from app.models.document import PaperChunk, PaperDocument
from app.services.keyword_search import search_keyword_chunks
from benchmark import adapters, runner
from benchmark.adapters import (
    PROFILES,
    AdapterError,
    Profile,
    Retriever,
    build_system,
    database_store,
    memory_store,
    ordered,
)
from benchmark.integrity import DatasetError, record_hashes
from benchmark.passages import Passage, text_sha256
from benchmark.plan import FrozenPlan, TestPlanFile
from test_benchmark import A1, A2, ALL, B1, B2, C1, C2, SHA, Fixture, write_json
from test_benchmark_metrics import make_corpus

TOP = Profile("top1", 1)
CODE = {"git_commit": "0" * 40, "dirty": False}


@pytest.fixture
def corpus(tmp_path):
    return Fixture(tmp_path).corpus()


def ids(results):
    return [r.passage_id for r in results]


class Fixed(Retriever):
    """A retriever with a set answer; records the depth it was asked for."""

    stage = "fixed"

    def __init__(self, *pairs):
        self.pairs, self.depths = pairs, []

    def rank(self, query, depth, times):
        self.depths.append(depth)
        return ordered(self.pairs, depth)


# ----- fake models ------------------------------------------------------------

VECTORS = {
    A1.text: [1.0, 0.0],
    A2.text: [0.0, 1.0],          # B2 has the same text, so the same vector
    B1.text: [0.6, 0.8],
    C1.text: [-1.0, 0.0],
    C2.text: [0.0, -1.0],
}


@pytest.fixture
def fake_encoder(monkeypatch):
    model = SimpleNamespace(max_seq_length=512, device="cpu")
    monkeypatch.setattr(adapters.embeddings, "get_embedding_model", lambda: model)
    monkeypatch.setattr(
        adapters.embeddings, "generate_passage_embeddings",
        lambda texts: [VECTORS[t] for t in texts],
    )
    monkeypatch.setattr(
        adapters.embeddings, "generate_query_embedding", lambda q: [2.0, 0.0]
    )


@pytest.fixture
def fake_reranker(monkeypatch):
    scores = {}
    model = SimpleNamespace(
        predict=lambda pairs: [scores.get(text, 0.0) for _, text in pairs]
    )
    monkeypatch.setattr(adapters.reranking, "get_reranker", lambda: model)
    return scores


# ----- ordering and the in-memory services ------------------------------------


def test_ordering_is_applied_before_truncation():
    assert ordered([("c", 1.0), ("b", 1.0), ("a", 0.5)], 1) == [("b", 1.0)]

    with pytest.raises(AdapterError, match="twice"):
        ordered([("a", 1.0), ("a", 2.0)], 5)
    with pytest.raises(AdapterError, match="non-finite"):
        ordered([("a", float("nan"))], 5)


def test_bm25_returns_production_scores_with_provenance(corpus):
    system = build_system("bm25", memory_store(corpus))
    results = system.retrieve("alpha gates", PROFILES["standard"])

    assert ids(results) == [A1.passage_id]
    assert (results[0].paper_id, results[0].rank) == ("paper-a", 1)
    assert (results[0].system, results[0].stage) == ("bm25", "bm25")
    assert results[0].score > 0


def test_bm25_tie_at_the_cutoff_goes_to_the_lower_passage_id(corpus):
    system = build_system("bm25", memory_store(corpus))
    both = system.retrieve("shared header", PROFILES["standard"])

    assert ids(both) == sorted([A2.passage_id, B2.passage_id])
    assert both[0].score == both[1].score
    assert ids(system.retrieve("shared header", TOP)) == [A2.passage_id]


def test_dense_scores_are_cosine_similarities(corpus, fake_encoder):
    system = build_system("bge", memory_store(corpus))
    system.retriever.prepare()
    times = {}
    results = system.retrieve("anything", PROFILES["standard"], times)

    # The query is along the first axis, so each score is a first coordinate.
    assert [(r.passage_id, r.score) for r in results] == [
        (A1.passage_id, 1.0), (B1.passage_id, pytest.approx(0.6)),
        (A2.passage_id, 0.0), (B2.passage_id, 0.0), (C2.passage_id, 0.0),
        (C1.passage_id, -1.0),
    ]
    assert set(times) == {"encode", "search"}
    assert system.retriever.statistics()["index_size_bytes"] == 6 * 384 * 4


def test_dense_needs_prepare(corpus, fake_encoder):
    with pytest.raises(AdapterError, match="prepare"):
        build_system("bge", memory_store(corpus)).retrieve("q", TOP)


def test_memory_session_refuses_a_changed_query():
    session = adapters.MemorySession([])

    with pytest.raises(AdapterError, match="changed"):
        session.execute(select(PaperChunk.id))


def test_unmapped_chunk_fails(corpus):
    store = memory_store(corpus)
    broken = replace(store, chunk_ids={99: A1.passage_id})

    with pytest.raises(AdapterError, match="no passage_id"):
        build_system("bm25", broken).retrieve("alpha gates", TOP)


# ----- fusion, reranking and profiles -----------------------------------------


def test_hybrid_uses_production_rrf_scores(corpus):
    store = memory_store(corpus)
    retriever = adapters.HybridRetriever(
        store,
        Fixed((A1.passage_id, 0.9), (B1.passage_id, 0.8)),
        Fixed((B1.passage_id, 7.0), (C1.passage_id, 3.0)),
    )

    assert retriever.rank("q", 100, {}) == [
        (B1.passage_id, pytest.approx(1 / 62 + 1 / 61)),
        (A1.passage_id, pytest.approx(1 / 61)),
        (C1.passage_id, pytest.approx(1 / 62)),
    ]


def test_hybrid_tie_is_broken_by_id_not_by_which_list(corpus):
    # Production RRF would put the dense result (B1) first. Both score 1/61.
    retriever = adapters.HybridRetriever(
        memory_store(corpus),
        Fixed((B1.passage_id, 1.0)),
        Fixed((A1.passage_id, 1.0)),
    )

    assert [i for i, _ in retriever.rank("q", 1, {})] == [A1.passage_id]


@pytest.mark.parametrize("profile, depth", [("standard", 100), ("api_parity", 20)])
def test_each_profile_sets_every_depth(corpus, fake_reranker, profile, depth):
    dense, sparse = Fixed((A1.passage_id, 1.0)), Fixed((B1.passage_id, 1.0))
    system = build_system(
        "bge_splade+ce", memory_store(corpus), extra={"splade": sparse}
    )
    system.retriever.first_stage.semantic = dense

    system.retrieve("q", PROFILES[profile])

    assert dense.depths == sparse.depths == [depth]


@pytest.mark.parametrize("profile, depth", [("standard", 100), ("api_parity", 20)])
def test_profile_truncates_a_large_corpus(profile, depth):
    base = make_corpus(["p01-000"])
    passages = {}
    for n in range(300):
        # 130 of 300 match, so the term's IDF is positive.
        text = "gate" if n < 130 else "other"
        key = f"p01-{n:03}"
        passages[key] = Passage(
            key, "p01", "0" * 64, 1, 0, 1, text_sha256(text), text
        )
    big = replace(base, passages=passages)

    results = build_system("bm25", memory_store(big)).retrieve("gate", PROFILES[profile])

    # All 130 tie, so the cut keeps the lowest IDs.
    assert ids(results) == [f"p01-{n:03}" for n in range(depth)]


def test_reranked_order_and_score_come_from_the_cross_encoder(corpus, fake_reranker):
    fake_reranker.update({A1.text: 0.1, B1.text: 0.9, C1.text: 0.9})
    system = build_system(
        "splade+ce", memory_store(corpus),
        extra={"splade": Fixed(
            (A1.passage_id, 9.0), (C1.passage_id, 8.0), (B1.passage_id, 7.0)
        )},
    )
    system.retriever.prepare()
    results = system.retrieve("q", PROFILES["standard"])

    assert [(r.passage_id, r.score) for r in results] == [
        (B1.passage_id, 0.9), (C1.passage_id, 0.9), (A1.passage_id, 0.1),
    ]
    assert results[0].stage == "cross_encoder"


@pytest.mark.parametrize(
    "system_id", ["splade", "bge_splade", "bm25_bge_splade", "bm25+x", "tfidf"]
)
def test_unavailable_systems_are_refused(corpus, system_id):
    with pytest.raises(AdapterError):
        build_system(system_id, memory_store(corpus))


# ----- database backend (real SQL on SQLite) ----------------------------------


def database(passages, *, embedding=None, extra_rows=()):
    """Insert passages in reverse order, as ingestion would store chunks."""
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine, tables=[
        PaperRecord.__table__, PaperDocument.__table__, PaperChunk.__table__,
    ])
    session = Session(engine)
    documents = {}

    for index, p in enumerate([*reversed(passages), *extra_rows]):
        if p.document_sha256 not in documents:
            paper = PaperRecord(source_id=p.paper_id, title=p.paper_id)
            session.add(paper)
            session.flush()
            document = PaperDocument(
                paper_id=paper.id, original_filename="x.pdf", storage_path="x",
                sha256=p.document_sha256, file_size_bytes=1, page_count=2,
            )
            session.add(document)
            session.flush()
            documents[p.document_sha256] = document.id

        session.add(PaperChunk(
            document_id=documents[p.document_sha256], chunk_index=index,
            page_number=p.page_number, text=p.text, char_start=p.char_start,
            char_end=p.char_end, embedding=embedding,
        ))

    session.commit()
    return session


def test_database_backend_ranks_the_same_as_memory(corpus):
    session = database(ALL)
    store = database_store(session, corpus, require_embeddings=False)
    system = build_system("bm25", store)

    # The service on its own cuts the tie in database row order: B2 first.
    raw = search_keyword_chunks(session, "shared header", limit=1)
    assert store.chunk_ids[raw[0].chunk_id] == B2.passage_id
    assert ids(system.retrieve("shared header", TOP)) == [A2.passage_id]

    memory = build_system("bm25", memory_store(corpus))
    for query in ("shared header", "alpha beta trees"):
        in_memory = memory.retrieve(query, PROFILES["standard"])
        stored = system.retrieve(query, PROFILES["standard"])
        assert [(r.passage_id, r.paper_id, r.score) for r in stored] == [
            (r.passage_id, r.paper_id, r.score) for r in in_memory
        ]


def test_database_dense_uses_the_service_and_its_distance(corpus, monkeypatch):
    session = database(ALL, embedding=[0.0] * 384)
    store = database_store(session, corpus, require_embeddings=True)
    passage_to_chunk = {p: c for c, p in store.chunk_ids.items()}
    asked = []

    def service(db, query, limit):
        asked.append(limit)
        return [
            SimpleNamespace(
                chunk_id=passage_to_chunk[p.passage_id], page_number=p.page_number,
                text=p.text, cosine_distance=0.25,
            )
            for p in reversed(ALL)
        ]

    monkeypatch.setattr(adapters.semantic_search, "search_similar_chunks", service)
    results = build_system("bge", store).retrieve("q", TOP)

    # The whole corpus is requested, so the tie is settled before the cut.
    assert asked == [6]
    assert [(r.passage_id, r.score) for r in results] == [(A1.passage_id, 0.75)]

    monkeypatch.setattr(
        adapters.semantic_search, "search_similar_chunks",
        lambda db, query, limit: service(db, query, limit)[:3],
    )
    with pytest.raises(AdapterError, match="3 of 6"):
        build_system("bge", store).retrieve("q", TOP)


@pytest.mark.parametrize("stored, extra, require, message", [
    (ALL[:-1], (), False, "missing from the database"),
    (ALL, (A1,), False, "second chunk for"),
    (ALL, (replace(A1, char_start=1),), False, "not a frozen passage"),
    ([replace(A1, text="edited"), *ALL[1:]], (), False, "text differs"),
    (ALL, (), True, "no embedding"),
])
def test_database_mapping_problems(corpus, stored, extra, require, message):
    session = database(list(stored), extra_rows=extra)

    with pytest.raises(AdapterError, match=message):
        database_store(session, corpus, require_embeddings=require)


# ----- runner -----------------------------------------------------------------


class Workspace:
    """A dev split on disk with its hash record. q1 and q2 are invented."""

    def __init__(self, root):
        data = self.data = Fixture(root)
        for wording, items in zip(("alpha gates", "trees beta"), zip(data.questions, data.labels)):
            for item in items:
                item["question"] = wording
        data.load_labels()
        self.paths = runner.DatasetPaths(
            public_dir=data.public,
            private_dir=data.private,
            hash_record=root / "private_hashes.json",
            split="dev",
            questions=data.private / "dev" / "questions.json",
            labels=data.private / "dev" / "labels.json",
            annotations=tuple(data.private / "annotations" / f"{n}.jsonl" for n in ("one", "two")),
        )
        self.runs = data.private / "runs"
        self.record()

    def record(self):
        root = self.data.private
        names = {
            p.relative_to(root).as_posix(): "v1"
            for p in root.rglob("*.json*") if "runs" not in p.parts
        }
        write_json(self.paths.hash_record, record_hashes(root, names).model_dump())

    def dataset(self, **changes):
        return runner.load_dataset(replace(self.paths, **changes))

    def run(self, system="bm25", dataset=None, **kwargs):
        dataset = dataset or self.dataset()
        if isinstance(system, str):
            system = build_system(system, memory_store(dataset.corpus))
        kwargs = {"repeats": 2, "code": CODE, **kwargs}
        return runner.run_retrieval(
            dataset, system, PROFILES["standard"], self.runs, **kwargs
        )


@pytest.fixture
def work(tmp_path):
    return Workspace(tmp_path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_run_and_score(work):
    directory = work.run()
    record = read(directory / "run.json")

    assert record["state"] == "completed" and record["system"] == "bm25"
    assert record["retrieval_config"]["candidate_depth"] == 100
    assert record["retrieval_config"]["search_backend"] == "memory"
    assert record["returned_counts"] == {"q1": 1, "q2": 2}
    assert set(record["latency_ms"]) == {"search", "total"}
    assert record["code"] == CODE and record["environment"]["python"]
    assert "passages.text.jsonl" in record["input_hashes"]

    output = runner.score_run(directory, work.dataset())
    report = read(output / "results.json")

    # q1 finds A1. q2 ties B1 with C1: B1 first, one of its two groups.
    assert report["metrics"]["recall_at_10"] == 0.75
    assert report["metrics"]["mrr_at_10"] == 1.0
    assert report["status"] == "exploratory"
    assert "development split" in report["status_reasons"]
    assert report["agreement"]["linear_weighted_kappa"] == 1.0
    assert report["label_version"] == "l1" and report["models"] == []

    rows = list(csv.DictReader(io.StringIO((output / "per_question.csv").read_text())))
    assert [(r["question_id"], r["recall_at_10"]) for r in rows] == [
        ("q1", "1.0"), ("q2", "0.5"),
    ]
    assert {r["status"] for r in rows} == {"exploratory"}


def test_retrieval_needs_no_labels(work):
    work.run(dataset=work.dataset(labels=None, annotations=()))

    with pytest.raises(runner.RunError, match="label file"):
        runner.score_run(work.run(), work.dataset(labels=None, annotations=()))


def test_runs_and_scores_are_never_overwritten(work):
    first, second = work.run(), work.run()
    assert first != second
    with pytest.raises(FileExistsError):
        work.run(run_id=first.name)

    dataset = work.dataset()
    assert runner.score_run(first, dataset) != runner.score_run(first, dataset)


@pytest.mark.parametrize("name", [
    "passages.text.jsonl", "dev/questions.json", "dev/labels.json",
    "annotations/one.jsonl",
])
def test_hashes_are_checked_before_anything_runs(work, name):
    with open(work.data.private / name, "a", encoding="utf-8") as handle:
        handle.write("\n")

    with pytest.raises(DatasetError, match="changed since"):
        work.dataset()


def test_unrecorded_or_outside_files_are_refused(work, tmp_path):
    write_json(work.paths.hash_record, {"files": {}})
    with pytest.raises(DatasetError, match="no recorded hash"):
        work.dataset()

    with pytest.raises(runner.RunError, match="not under"):
        work.dataset(questions=tmp_path / "elsewhere.json")


def test_outputs_must_be_private(work):
    work.runs = runner.REPO_ROOT / "backend" / "evaluation" / "runs"

    with pytest.raises(DatasetError, match="private"):
        work.run()
    assert not work.runs.exists()


class Failing(Fixed):
    def rank(self, query, depth, times):
        if query == "trees beta":
            raise RuntimeError("synthetic failure")
        return super().rank(query, depth, times)


def system_of(work, retriever):
    store = memory_store(work.dataset().corpus)
    return build_system("splade", store, extra={"splade": retriever})


def test_a_failed_query_fails_the_run(work):
    directory = work.run(system_of(work, Failing((A1.passage_id, 1.0))))
    record = read(directory / "run.json")

    assert record["state"] == "failed"
    assert record["failures"] == [
        {"question_id": "q2", "error": "RuntimeError: synthetic failure"}
    ]
    # No empty ranking stands in for the failure.
    assert set(read(directory / "rankings.json")) == {"q1"}
    with pytest.raises(runner.RunError, match="failed"):
        runner.score_run(directory, work.dataset())


def test_a_failed_model_load_fails_the_run(work):
    retriever = Fixed()
    retriever.prepare = lambda: (_ for _ in ()).throw(OSError("no weights"))
    record = read(work.run(system_of(work, retriever)) / "run.json")

    assert record["state"] == "failed" and record["returned_counts"] == {}
    assert record["failures"][0]["question_id"] is None


def test_empty_results_are_recorded_and_score_zero(work):
    directory = work.run(system_of(work, Fixed()))

    assert read(directory / "run.json")["returned_counts"] == {"q1": 0, "q2": 0}
    report = read(runner.score_run(directory, work.dataset()) / "results.json")
    assert report["metrics"]["recall_at_10"] == 0.0


def test_slow_and_unstable_queries_are_flagged(work):
    class Alternating(Fixed):
        def rank(self, query, depth, times):
            self.depths.append(depth)
            pick = (A1, B1)[len(self.depths) % 2]
            return [(pick.passage_id, 1.0)]

    directory = work.run(system_of(work, Alternating()), timeout_seconds=0)
    record = read(directory / "run.json")

    assert record["slow_queries"] == record["unstable_queries"][:2] == ["q1", "q2"]
    report = read(runner.score_run(directory, work.dataset()) / "results.json")
    assert "rankings changed between repeats" in report["status_reasons"]
    assert "queries exceeded the time limit" in report["status_reasons"]


def test_models_and_truncation_are_recorded(work, fake_encoder, fake_reranker, monkeypatch):
    monkeypatch.setattr(runner, "cached_revision", lambda name: None)
    record = read(work.run("bm25_bge+ce") / "run.json")

    assert [(m["role"], m["license"]) for m in record["models"]] == [
        ("encoder", "MIT"), ("reranker", "Apache-2.0"),
    ]
    assert record["retrieval_config"]["rrf_k"] == 60
    assert record["retrieval_config"]["rerank_depth"] == 100
    # The fakes have no tokenizer, so truncation is unknown rather than zero.
    assert record["index"]["truncated_passages"] is None
    assert record["index"]["truncated_rerank_pairs"] is None
    assert {"encode", "search", "fuse", "rerank", "total"} == set(record["latency_ms"])
    assert "a model revision is unknown" in record["run_status_reasons"]


def test_changed_rankings_or_questions_are_refused(work):
    directory = work.run()
    record = read(directory / "run.json")
    record["input_hashes"]["dev/questions.json"] = "0" * 64
    (directory / "run.json").write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(runner.RunError, match="changed since the run"):
        runner.score_run(directory, work.dataset())

    directory = work.run()
    with open(directory / "rankings.json", "a", encoding="utf-8") as handle:
        handle.write(" ")
    with pytest.raises(runner.RunError, match="rankings.json changed"):
        runner.score_run(directory, work.dataset())


def add_test_split(work):
    """Held-out questions about paper-c, which no dev question requires."""
    data = work.data
    question = copy.deepcopy(data.questions[0])
    question.update(question_id="t1", question="trees", required_paper_ids=["paper-c"])
    path = data.private / "test" / "questions.json"
    write_json(path, {**data.versions("test"), "questions": [question]})
    work.record()
    return replace(
        work.paths, split="test", questions=path,
        dev_questions=work.paths.questions, labels=None, annotations=(),
    )


def test_test_split_is_guarded(work):
    paths = add_test_split(work)

    with pytest.raises(runner.RunError, match="held out"):
        runner.load_dataset(paths)
    with pytest.raises(runner.RunError, match="dev questions"):
        runner.load_dataset(replace(paths, dev_questions=None), allow_test=True)

    dataset = runner.load_dataset(paths, allow_test=True)
    with pytest.raises(runner.RunError, match="committed code"):
        work.run(dataset=dataset, code={**CODE, "dirty": True})

    plan = FrozenPlan(TestPlanFile(
        benchmark_version="b1", systems=["bm25"], profiles=["standard"],
        primary_comparisons=[], model_revisions={},
    ), "0" * 64)
    first = work.run(dataset=dataset, plan=plan)
    with pytest.raises(runner.RunError, match=first.name):
        work.run(dataset=dataset, plan=plan)

    again = work.run(dataset=dataset, plan=plan, repeat_test_run=True)
    assert read(again / "run.json")["run_status_reasons"] == ["repeated test retrieval"]


def test_command_line_end_to_end(work, capsys, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    paths = work.paths
    common = [
        "--split", "dev", "--questions", str(paths.questions),
        "--public-dir", str(paths.public_dir), "--private-dir", str(paths.private_dir),
        "--hash-record", str(paths.hash_record),
    ]

    assert runner.main([
        "retrieve", *common, "--system", "bm25", "--profile", "api_parity",
        "--repeats", "1",
    ]) == 0
    directory = capsys.readouterr().out.strip().split(": ", 1)[1]

    assert runner.main([
        "score", *common, "--run", directory, "--labels", str(paths.labels),
        "--annotations", *map(str, paths.annotations),
    ]) == 0
    output = capsys.readouterr().out.strip()
    assert os.path.isfile(os.path.join(output, "results.json"))

    assert runner.main([
        "retrieve", *common, "--system", "tfidf", "--profile", "standard",
    ]) == 2
    assert "unsupported system" in capsys.readouterr().err
