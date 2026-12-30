"""Run the existing retrieval services over the frozen passages.

Nothing in app/ is changed. Each adapter asks a service for the whole corpus,
orders by score descending then passage_id ascending, and only then cuts to the
profile's depth, so ties at a cutoff never depend on database or insertion order.

Two backends give the services their passages:

- memory (default): the frozen passages. BM25 is the production function reading
  from MemorySession. Dense search uses the production embedding functions with
  exact cosine similarity in place of the pgvector query.
- database: a session on a database holding exactly the frozen passages. BM25 and
  dense search are the production functions, queries included.
"""

import math
import time
from contextlib import contextmanager
from dataclasses import dataclass

from sqlalchemy import select

from app.models.database import PaperRecord
from app.models.document import PaperChunk, PaperDocument
from app.services import (
    embeddings,
    keyword_search,
    reranking,
    semantic_search,
    sparse_search,
)
from app.services.hybrid_search import reciprocal_rank_fusion
from benchmark.diagnostics import nonzero_statistics, passage_counts
from benchmark.loader import Corpus
from benchmark.passages import make_passage_id, text_sha256

RRF_K = 60
MODEL_LICENSES = {
    embeddings.MODEL_NAME: "MIT",
    reranking.MODEL_NAME: "Apache-2.0",
    sparse_search.MODEL_NAME: "Apache-2.0",
}


class AdapterError(Exception):
    """A retrieval service gave something the benchmark cannot use."""


@dataclass(frozen=True)
class Profile:
    """Candidate depth: each retriever, fusion input, reranker input and output."""

    name: str
    depth: int


PROFILES = {p.name: p for p in (Profile("standard", 100), Profile("api_parity", 20))}


@dataclass(frozen=True)
class RetrievedPassage:
    passage_id: str
    paper_id: str
    score: float  # the score that set this order
    rank: int
    system: str
    stage: str


@contextmanager
def _timed(times: dict, stage: str):
    started = time.perf_counter()
    try:
        yield
    finally:
        times[stage] = times.get(stage, 0.0) + (time.perf_counter() - started) * 1000


def ordered(pairs, depth: int) -> list[tuple[str, float]]:
    """Order (passage_id, score) pairs, then truncate."""
    pairs = [(passage_id, float(score)) for passage_id, score in pairs]

    if len({p for p, _ in pairs}) != len(pairs):
        raise AdapterError("a retriever returned the same passage twice")
    if any(not math.isfinite(score) for _, score in pairs):
        raise AdapterError("a retriever returned a non-finite score")

    return sorted(pairs, key=lambda item: (-item[1], item[0]))[:depth]


# ----- passage stores ---------------------------------------------------------

_BM25_COLUMNS = (
    "paper_chunks.id", "papers.id", "papers.title", "paper_documents.id",
    "paper_chunks.page_number", "paper_chunks.chunk_index", "paper_chunks.text",
)


class _Rows:
    def __init__(self, rows):
        self._rows = rows

    def all(self):
        return list(self._rows)


class MemorySession:
    """Stands in for the database in search_keyword_chunks only.

    It refuses any statement other than the one that function issues today, so a
    change to the service fails here instead of being silently ignored.
    """

    def __init__(self, rows):
        self._rows = rows

    def execute(self, statement):
        columns = tuple(str(c) for c in getattr(statement, "selected_columns", ()))
        sql = str(statement).upper()

        if columns != _BM25_COLUMNS or any(
            word in sql
            for word in ("WHERE", "ORDER BY", "LIMIT", "GROUP BY", "DISTINCT")
        ):
            raise AdapterError(
                "the BM25 service's database query changed; update the adapter"
            )

        return _Rows(self._rows)


@dataclass(frozen=True)
class PassageStore:
    """The passages a service can see, and how its chunk IDs map to ours."""

    corpus: Corpus
    session: object
    chunk_ids: dict  # service chunk ID -> passage_id
    backend: str  # "memory" or "database"

    def scored(self, results, score) -> list[tuple[str, float]]:
        """Translate service results to (passage_id, score)."""
        pairs = []

        for result in results:
            passage_id = self.chunk_ids.get(result.chunk_id)

            if passage_id is None:
                raise AdapterError(f"chunk {result.chunk_id} has no passage_id")

            passage = self.corpus.passages[passage_id]

            if (result.page_number, result.text) != (passage.page_number, passage.text):
                raise AdapterError(
                    f"chunk {result.chunk_id} no longer matches {passage_id}"
                )

            pairs.append((passage_id, score(result)))

        return pairs


def memory_store(corpus: Corpus) -> PassageStore:
    """Rows in passage_id order, with chunk IDs that exist only in this process."""
    papers = {p.paper_id: p for p in corpus.manifest.papers}
    paper_numbers = {paper_id: n for n, paper_id in enumerate(sorted(papers), 1)}
    rows, chunk_ids = [], {}

    for n, passage_id in enumerate(sorted(corpus.passages), 1):
        passage = corpus.passages[passage_id]
        number = paper_numbers[passage.paper_id]
        rows.append((
            n, number, papers[passage.paper_id].title, number,
            passage.page_number, n, passage.text,
        ))
        chunk_ids[n] = passage_id

    return PassageStore(corpus, MemorySession(rows), chunk_ids, "memory")


def database_store(
    session, corpus: Corpus, *, require_embeddings: bool
) -> PassageStore:
    """Map this database's chunk IDs to passage IDs by PDF hash, page and offsets.

    The database must hold exactly the frozen passages: an extra chunk would
    change BM25 statistics even though the benchmark could not name it.
    """
    statement = select(
        PaperChunk.id,
        PaperDocument.sha256,
        PaperChunk.page_number,
        PaperChunk.char_start,
        PaperChunk.char_end,
        PaperChunk.text,
        PaperChunk.embedding.is_not(None),
    ).join(PaperDocument, PaperChunk.document_id == PaperDocument.id).join(
        PaperRecord, PaperDocument.paper_id == PaperRecord.id
    )

    chunk_ids, seen, problems = {}, set(), []

    for chunk_id, sha, page, start, end, text, embedded in session.execute(
        statement
    ).all():
        try:
            passage_id = make_passage_id(sha, page, start, end)
        except ValueError as exc:
            problems.append(f"chunk {chunk_id}: {exc}")
            continue

        passage = corpus.passages.get(passage_id)

        if passage is None:
            problems.append(f"chunk {chunk_id}: not a frozen passage")
        elif passage_id in seen:
            problems.append(f"chunk {chunk_id}: second chunk for {passage_id}")
        elif text_sha256(text) != passage.text_sha256:
            problems.append(f"chunk {chunk_id}: text differs from the frozen text")
        elif require_embeddings and not embedded:
            problems.append(f"chunk {chunk_id}: has no embedding")
        else:
            chunk_ids[chunk_id] = passage_id
            seen.add(passage_id)

    problems += [
        f"{i}: frozen passage is missing from the database"
        for i in sorted(set(corpus.passages) - seen)
    ]

    if problems:
        shown = "\n- ".join(problems[:20])
        raise AdapterError(
            f"{len(problems)} database mapping problem(s):\n- {shown}"
        )

    return PassageStore(corpus, session, chunk_ids, "database")


# ----- retrievers -------------------------------------------------------------


class Retriever:
    """rank() returns at most `depth` (passage_id, score) pairs, best first."""

    stage = ""

    def prepare(self) -> None:
        """Load models and encode the corpus, once, before any query."""

    def rank(self, query: str, depth: int, times: dict) -> list[tuple[str, float]]:
        raise NotImplementedError

    def models(self) -> list[dict]:
        return []

    def settings(self) -> dict:
        return {}

    def statistics(self) -> dict:
        return {}


class BM25Retriever(Retriever):
    stage = "bm25"

    def __init__(self, store: PassageStore):
        self.store = store

    def rank(self, query, depth, times):
        with _timed(times, "search"):
            results = keyword_search.search_keyword_chunks(
                self.store.session, query, limit=len(self.store.chunk_ids)
            )
            return ordered(
                self.store.scored(results, lambda r: r.bm25_score), depth
            )


def _model_entry(role: str, name: str) -> dict:
    return {"role": role, "id": name, "license": MODEL_LICENSES.get(name)}


def _count_long(model, limit, *texts) -> int | None:
    """How many inputs exceed the model's token limit, if it has a tokenizer."""
    tokenizer = getattr(model, "tokenizer", None)

    if tokenizer is None or not isinstance(limit, int):
        return None

    ids = tokenizer(*texts, truncation=False, verbose=False)["input_ids"]
    return sum(len(i) > limit for i in ids)


class DenseRetriever(Retriever):
    stage = "dense"

    def __init__(self, store: PassageStore):
        self.store = store
        self._ids: list[str] = []
        self._vectors = None
        self._truncated = None
        self._max_length = None
        self._device = None
        self._seconds = {}

    def prepare(self):
        started = time.perf_counter()
        model = embeddings.get_embedding_model()
        self._seconds = {"model_load_seconds": time.perf_counter() - started}
        self._max_length = getattr(model, "max_seq_length", None)
        self._device = str(getattr(model, "device", "") or "") or None
        passages = self.store.corpus.passages
        self._ids = sorted(passages)
        texts = [passages[i].text for i in self._ids]
        self._truncated = _count_long(model, self._max_length, texts)

        if self.store.backend == "memory":
            import numpy

            started = time.perf_counter()
            vectors = numpy.asarray(
                embeddings.generate_passage_embeddings(texts), dtype=numpy.float64
            )
            self._seconds["corpus_encode_seconds"] = time.perf_counter() - started
            self._vectors = vectors / numpy.linalg.norm(vectors, axis=1, keepdims=True)

    def rank(self, query, depth, times):
        if self.store.backend == "database":
            # Query encoding happens inside the service, so it is part of search.
            with _timed(times, "search"):
                results = semantic_search.search_similar_chunks(
                    self.store.session, query, limit=len(self.store.chunk_ids)
                )
                if len(results) != len(self.store.chunk_ids):
                    raise AdapterError(
                        f"dense search returned {len(results)} of "
                        f"{len(self.store.chunk_ids)} passages"
                    )
                return ordered(
                    self.store.scored(results, lambda r: 1 - r.cosine_distance), depth
                )

        if self._vectors is None:
            raise AdapterError("prepare() must run before dense search")

        import numpy

        with _timed(times, "encode"):
            vector = numpy.asarray(
                embeddings.generate_query_embedding(query), dtype=numpy.float64
            )

        with _timed(times, "search"):
            scores = self._vectors @ (vector / numpy.linalg.norm(vector))
            return ordered(zip(self._ids, scores.tolist(), strict=True), depth)

    def models(self):
        return [_model_entry("encoder", embeddings.MODEL_NAME)]

    def settings(self):
        return {
            "max_seq_length": self._max_length,
            "batch_size": 32,
            "query_prefix": "set by app.services.embeddings.generate_query_embedding",
            "encoder_device": self._device,
        }

    def statistics(self):
        passages = len(self._ids)
        return {
            **self._seconds,
            "truncated_passages": self._truncated,
            # float32 vectors, as pgvector stores them.
            "index_size_bytes": passages * embeddings.EMBEDDING_DIMENSIONS * 4,
        }


class _TimedSparseRetriever(sparse_search.SparseRetriever):
    """Notes encoding time, so that latency splits into encode and search."""

    encode_ms = 0.0

    def _encode(self, method, texts, max_active_dims):
        started = time.perf_counter()
        try:
            return super()._encode(method, texts, max_active_dims)
        finally:
            self.encode_ms = (time.perf_counter() - started) * 1000


class SpladeRetriever(Retriever):
    """app.services.sparse_search over the frozen passages.

    The index is a torch sparse matrix held in memory, whichever backend the
    other systems use. Passages sharing no term with the query are not returned.
    """

    stage = "splade"

    def __init__(self, store: PassageStore, config=None, *, model_loader=None):
        self.store = store
        self.sparse = _TimedSparseRetriever(config, model_loader)

    def prepare(self):
        passages = self.store.corpus.passages
        self.sparse.index(
            [sparse_search.Passage(i, passages[i].text) for i in sorted(passages)]
        )

    def rank(self, query, depth, times):
        self.sparse.encode_ms = 0.0
        total: dict = {}

        with _timed(total, "all"):
            results = self.sparse.search(query, top_k=len(self.store.corpus.passages))
            pairs = ordered(((r.passage_id, r.score) for r in results), depth)

        encode = self.sparse.encode_ms
        times["encode"] = times.get("encode", 0.0) + encode
        times["search"] = times.get("search", 0.0) + total["all"] - encode
        return pairs

    def models(self):
        config = self.sparse.config
        entry = _model_entry("encoder", config.model_name)
        # Loaded at this revision, which need not be the cache's latest.
        return [{**entry, "revision": config.revision}]

    def settings(self):
        config, used = self.sparse.config, self.sparse.metadata()
        return {
            "max_active_dims": config.passage_max_active_dims,
            "query_max_active_dims": config.query_max_active_dims,
            "splade_max_seq_length": config.max_seq_length,
            "splade_batch_size": config.batch_size,
            "splade_torch_dtype": config.torch_dtype,
            "splade_similarity": used["similarity"],
            "splade_device": used["device_used"],
            "splade_corpus_device": used["corpus_device"],
            "splade_device_fallback_reason": used["device_fallback_reason"],
        }

    def statistics(self):
        used = self.sparse.metadata()
        diagnostic = {}

        if self.sparse._matrix is not None:
            report = nonzero_statistics(
                passage_counts(self.sparse),
                self.sparse.config.passage_max_active_dims,
            )
            diagnostic = {
                "splade_nonzeros_median": report["median"],
                "splade_nonzeros_p90": report["p90"],
                "splade_percent_at_cap": report["percent_at_cap"],
            }

        return {
            **diagnostic,
            "splade_model_load_seconds": used["model_load_seconds"],
            "splade_corpus_encode_seconds": used["corpus_encode_seconds"],
            **{
                f"splade_{name}": value
                for name, value in used["index"].items()
                if name != "passages"
            },
        }


@dataclass(frozen=True)
class _Candidate:
    """The fields reciprocal_rank_fusion and rerank_results read."""

    chunk_id: str  # the passage_id
    paper_id: str
    paper_title: str
    document_id: str
    page_number: int
    chunk_index: int
    text: str
    rrf_score: float = 0.0
    semantic_rank: int | None = None
    keyword_rank: int | None = None


def _candidates(store: PassageStore, pairs) -> list[_Candidate]:
    result = []

    for passage_id, _ in pairs:
        p = store.corpus.passages[passage_id]
        result.append(_Candidate(
            passage_id, p.paper_id, "", p.document_sha256, p.page_number, 0, p.text
        ))

    return result


class HybridRetriever(Retriever):
    """Production RRF over two already ordered and truncated lists."""

    stage = "rrf"

    def __init__(self, store: PassageStore, semantic: Retriever, keyword: Retriever):
        self.store, self.semantic, self.keyword = store, semantic, keyword

    @property
    def sources(self) -> tuple[Retriever, ...]:
        return (self.semantic, self.keyword)

    def prepare(self):
        for source in self.sources:
            source.prepare()

    def rank(self, query, depth, times):
        lists = [
            _candidates(self.store, r.rank(query, depth, times))
            for r in self.sources
        ]

        if not any(lists):
            return []

        with _timed(times, "fuse"):
            return ordered(self._fuse(lists), depth)

    def _fuse(self, lists):
        fused = reciprocal_rank_fusion(*lists, limit=sum(map(len, lists)), rrf_k=RRF_K)
        return ((r.chunk_id, r.rrf_score) for r in fused)

    def models(self):
        return [m for source in self.sources for m in source.models()]

    def settings(self):
        merged = {}
        for source in self.sources:
            merged.update(source.settings())
        return {**merged, "rrf_k": RRF_K}

    def statistics(self):
        merged = {}
        for source in self.sources:
            merged.update(source.statistics())
        return merged


class ThreeWayRetriever(HybridRetriever):
    """RRF over three lists: the sum of 1 / (k + rank) over each list.

    reciprocal_rank_fusion takes two lists, so each list's contribution comes
    from calling it on that list alone. fsum rounds once, so passages whose
    ranks are a permutation of each other tie exactly, whatever the list order.
    """

    def __init__(self, store, semantic, keyword, sparse):
        super().__init__(store, semantic, keyword)
        self.sparse = sparse

    @property
    def sources(self):
        return (self.semantic, self.keyword, self.sparse)

    def _fuse(self, lists):
        parts: dict[str, list[float]] = {}

        for candidates in filter(None, lists):
            for r in reciprocal_rank_fusion(
                candidates, [], limit=len(candidates), rrf_k=RRF_K
            ):
                parts.setdefault(r.chunk_id, []).append(r.rrf_score)

        return ((i, math.fsum(values)) for i, values in parts.items())


class RerankedRetriever(Retriever):
    """The production CrossEncoder over the first stage's list."""

    stage = "cross_encoder"

    def __init__(self, store: PassageStore, first_stage: Retriever):
        self.store, self.first_stage = store, first_stage
        self._model = None
        self._truncated_pairs = 0

    def prepare(self):
        self.first_stage.prepare()
        self._model = reranking.get_reranker()

    def rank(self, query, depth, times):
        candidates = _candidates(
            self.store, self.first_stage.rank(query, depth, times)
        )

        if not candidates:
            return []

        with _timed(times, "rerank"):
            results = reranking.rerank_results(
                query, candidates, limit=len(candidates)
            )
            return ordered(
                ((r.chunk_id, r.reranker_score) for r in results), depth
            )

    def count_truncated(self, query, depth) -> None:
        """Separate from rank(), so that counting is not timed."""
        texts = [
            self.store.corpus.passages[i].text
            for i, _ in self.first_stage.rank(query, depth, {})
        ]
        tokenizer = getattr(self._model, "tokenizer", None)
        limit = getattr(self._model, "max_length", None) or getattr(
            tokenizer, "model_max_length", None
        )
        count = _count_long(self._model, limit, [query] * len(texts), texts) if texts else 0

        if count is None:
            self._truncated_pairs = None
        elif self._truncated_pairs is not None:
            self._truncated_pairs += count

    def models(self):
        return self.first_stage.models() + [
            _model_entry("reranker", reranking.MODEL_NAME)
        ]

    def settings(self):
        device = getattr(self._model, "device", None)
        return {
            **self.first_stage.settings(),
            "reranker_device": None if device is None else str(device),
        }

    def statistics(self):
        return {
            **self.first_stage.statistics(),
            "truncated_rerank_pairs": self._truncated_pairs,
        }


# ----- systems ----------------------------------------------------------------


@dataclass(frozen=True)
class System:
    system_id: str
    store: PassageStore
    retriever: Retriever

    def retrieve(
        self, query: str, profile: Profile, times: dict | None = None
    ) -> list[RetrievedPassage]:
        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")

        pairs = self.retriever.rank(query, profile.depth, {} if times is None else times)

        return [
            RetrievedPassage(
                passage_id, self.store.corpus.passages[passage_id].paper_id,
                score, rank, self.system_id, self.retriever.stage,
            )
            for rank, (passage_id, score) in enumerate(pairs, 1)
        ]


def build_system(
    system_id: str, store: PassageStore, *, extra: dict[str, Retriever] | None = None
) -> System:
    """Build any benchmark system, with or without "+ce".

    Systems that use SPLADE need it passed in, normally as
    extra={"splade": SpladeRetriever(store)}.
    """
    base, plus, suffix = system_id.partition("+")
    extra = extra or {}

    def leaf(name):
        if name == "bm25":
            return BM25Retriever(store)
        if name == "bge":
            return DenseRetriever(store)
        if name in extra:
            return extra[name]
        raise AdapterError(f"no retriever is available for '{name}'")

    if plus and suffix != "ce":
        raise AdapterError(f"unknown system: {system_id}")

    fusions = {
        "bm25_bge": ("bge", "bm25"),
        "bge_splade": ("bge", "splade"),
        "bm25_bge_splade": ("bge", "bm25", "splade"),
    }

    if base in fusions:
        sources = [leaf(name) for name in fusions[base]]
        kind = ThreeWayRetriever if len(sources) == 3 else HybridRetriever
        retriever = kind(store, *sources)
    elif base in ("bm25", "bge", "splade"):
        retriever = leaf(base)
    else:
        raise AdapterError(f"unsupported system: {system_id}")

    if plus:
        retriever = RerankedRetriever(store, retriever)

    return System(system_id, store, retriever)
