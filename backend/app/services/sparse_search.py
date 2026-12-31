"""Standalone SPLADE-style sparse retrieval over in-memory passages.

This module deliberately has no database or API dependency: callers pass in
(passage_id, text) pairs. Passage vectors stay sparse from encoding to scoring.
"""

import logging
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from importlib import metadata
from typing import Any

logger = logging.getLogger(__name__)

MODEL_NAME = "ibm-granite/granite-embedding-30m-sparse"
MODEL_REVISION = "ad82b1fd09541c998c8d45045d601c51fdb8a9b7"
SUPPORTED_DEVICES = ("cpu", "mps", "cuda")

PassageId = int | str


class SparseRetrievalError(RuntimeError):
    """Raised when the sparse model cannot be loaded or used."""


@dataclass(frozen=True)
class SparseConfig:
    """Model and encoding settings. The defaults follow the Granite model card."""

    model_name: str = MODEL_NAME
    revision: str | None = MODEL_REVISION
    # None picks MPS, then CUDA, then CPU.
    device: str | None = None
    torch_dtype: str = "float32"
    max_seq_length: int = 512
    passage_max_active_dims: int = 192
    query_max_active_dims: int = 50
    batch_size: int = 8
    local_files_only: bool = False

    def __post_init__(self) -> None:
        if self.device is not None and self.device not in SUPPORTED_DEVICES:
            raise ValueError(f"Device must be one of {SUPPORTED_DEVICES} or None.")

        for name in (
            "max_seq_length",
            "passage_max_active_dims",
            "query_max_active_dims",
            "batch_size",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive.")


@dataclass(frozen=True)
class Passage:
    passage_id: PassageId
    text: str


@dataclass(frozen=True)
class SparseSearchResult:
    passage_id: PassageId
    score: float
    rank: int


def _device_available(device: str) -> bool:
    import torch

    if device == "mps":
        return torch.backends.mps.is_available()
    if device == "cuda":
        return torch.cuda.is_available()
    return True


def _load_sparse_encoder(config: SparseConfig, device: str) -> Any:
    """Load the real model. Tests replace this function."""
    import torch
    from sentence_transformers import SparseEncoder

    model = SparseEncoder(
        config.model_name,
        revision=config.revision,
        device=device,
        local_files_only=config.local_files_only,
        model_kwargs={
            "dtype": getattr(torch, config.torch_dtype),
            "use_safetensors": True,
        },
    )
    model.max_seq_length = config.max_seq_length
    return model


class SparseRetriever:
    """Index passages with a sparse encoder and rank them by dot product."""

    def __init__(
        self,
        config: SparseConfig | None = None,
        model_loader: Callable[[SparseConfig, str], Any] | None = None,
    ) -> None:
        self.config = config or SparseConfig()
        self._model_loader = model_loader
        self._model: Any = None
        self._device: str | None = None
        self._fallback_reason: str | None = None
        self._load_seconds: float | None = None
        self._reset_index()

    # ----- model and device -------------------------------------------------

    def _resolve_device(self) -> str:
        requested = self.config.device

        if requested is None:
            for candidate in ("mps", "cuda"):
                if _device_available(candidate):
                    return candidate
            return "cpu"

        if _device_available(requested):
            return requested

        self._record_fallback(f"Requested device {requested!r} is not available.")
        return "cpu"

    def _record_fallback(self, reason: str) -> None:
        logger.warning("Sparse retrieval is falling back to CPU. %s", reason)
        self._fallback_reason = reason

    def _load_on(self, device: str) -> None:
        loader = self._model_loader or _load_sparse_encoder
        started = time.perf_counter()
        self._model = loader(self.config, device)
        self._load_seconds = time.perf_counter() - started
        self._device = device

    def _get_model(self) -> Any:
        """Load the model on first use and keep it."""
        if self._model is not None:
            return self._model

        device = self._resolve_device()

        try:
            self._load_on(device)
        except Exception as exc:
            if device == "cpu":
                raise SparseRetrievalError(
                    f"Could not load sparse model {self.config.model_name!r}: {exc}"
                ) from exc

            self._record_fallback(f"Loading on {device} failed: {exc}")

            try:
                self._load_on("cpu")
            except Exception as cpu_exc:
                raise SparseRetrievalError(
                    f"Could not load sparse model {self.config.model_name!r}: {cpu_exc}"
                ) from cpu_exc

        return self._model

    # ----- encoding ---------------------------------------------------------

    def _encode(self, method: str, texts: list[str], max_active_dims: int) -> Any:
        """Encode texts to a coalesced 2D sparse tensor on the CPU."""
        model = self._get_model()

        def run(active_model: Any) -> Any:
            return getattr(active_model, method)(
                texts,
                batch_size=self.config.batch_size,
                max_active_dims=max_active_dims,
                convert_to_tensor=True,
                convert_to_sparse_tensor=True,
                save_to_cpu=True,
                show_progress_bar=False,
            )

        try:
            embeddings = run(model)
        except (RuntimeError, NotImplementedError) as exc:
            if self._device == "cpu":
                raise SparseRetrievalError(f"Sparse encoding failed: {exc}") from exc

            self._record_fallback(f"Encoding on {self._device} failed: {exc}")
            self._model = None

            try:
                self._load_on("cpu")
                embeddings = run(self._model)
            except Exception as cpu_exc:
                raise SparseRetrievalError(
                    f"Sparse encoding failed on CPU: {cpu_exc}"
                ) from cpu_exc

        if not embeddings.is_sparse:
            raise SparseRetrievalError("Encoder returned a dense tensor.")

        embeddings = embeddings.cpu().coalesce()

        if embeddings.dim() != 2 or embeddings.shape[0] != len(texts):
            raise SparseRetrievalError(
                f"Unexpected embedding shape {tuple(embeddings.shape)}."
            )

        if not bool(embeddings.values().isfinite().all()):
            raise SparseRetrievalError("Encoder returned non-finite weights.")

        return embeddings

    def _count_truncated(self, texts: list[str]) -> int | None:
        """Count texts longer than the token limit, if a tokenizer is exposed."""
        tokenizer = getattr(self._model, "tokenizer", None)

        if tokenizer is None:
            return None

        input_ids = tokenizer(texts, truncation=False, verbose=False)["input_ids"]
        return sum(len(ids) > self.config.max_seq_length for ids in input_ids)

    # ----- indexing and search ----------------------------------------------

    def _reset_index(self) -> None:
        self._passage_ids: list[PassageId] = []
        self._matrix: Any = None
        self._indexed = False
        self._truncated_passages: int | None = 0
        self._encode_seconds: float | None = None
        self._corpus_device: str | None = None

    def index(self, passages: Sequence[Passage]) -> None:
        """Replace the current index with these passages."""
        passages = list(passages)
        ids = [passage.passage_id for passage in passages]

        if len(set(ids)) != len(ids):
            raise ValueError("Passage IDs must be unique.")

        if len({type(passage_id) for passage_id in ids}) > 1:
            raise ValueError("Passage IDs must all have the same type.")

        if any(not p.text or not p.text.strip() for p in passages):
            raise ValueError("All passages must contain non-empty text.")

        # A failed re-index must not leave the previous corpus searchable.
        self._reset_index()

        if passages:
            texts = [passage.text for passage in passages]
            self._get_model()
            started = time.perf_counter()
            matrix = self._encode(
                "encode_document", texts, self.config.passage_max_active_dims
            )
            self._encode_seconds = time.perf_counter() - started
            self._corpus_device = self._device
            self._truncated_passages = self._count_truncated(texts)
            self._matrix = matrix
            self._passage_ids = ids

        self._indexed = True

    def search(self, query: str, top_k: int = 10) -> list[SparseSearchResult]:
        """Return up to top_k passages, best first.

        Ties are broken by ascending passage ID. Passages sharing no active term
        with the query (score 0) are not returned, matching the BM25 service.
        """
        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")

        if top_k <= 0:
            raise ValueError("Search limit must be positive.")

        if not self._indexed:
            raise SparseRetrievalError("Index passages before searching.")

        if not self._passage_ids:
            return []

        import torch

        query_vector = self._encode(
            "encode_query", [query.strip()], self.config.query_max_active_dims
        )

        if query_vector.shape[1] != self._matrix.shape[1]:
            raise SparseRetrievalError("Query and passage dimensions differ.")

        # Sparse x sparse product. Only the N x 1 score column is made dense.
        product = torch.sparse.mm(self._matrix, query_vector.t().coalesce())
        scores = (product.to_dense() if product.is_sparse else product)[:, 0].tolist()

        ranked = sorted(
            (
                (passage_id, score)
                for passage_id, score in zip(self._passage_ids, scores, strict=True)
                if score > 0
            ),
            key=lambda item: (-item[1], item[0]),
        )

        return [
            SparseSearchResult(passage_id=passage_id, score=float(score), rank=rank)
            for rank, (passage_id, score) in enumerate(ranked[:top_k], start=1)
        ]

    # ----- benchmark metadata -----------------------------------------------

    def metadata(self) -> dict[str, Any]:
        """Configuration and index statistics to record beside benchmark runs."""
        nonzeros: list[int] = []
        dimensions = size_bytes = None

        if self._matrix is not None:
            rows = len(self._passage_ids)
            dimensions = self._matrix.shape[1]
            nonzeros = sorted(
                self._matrix.indices()[0].bincount(minlength=rows).tolist()
            )
            size_bytes = sum(
                tensor.numel() * tensor.element_size()
                for tensor in (self._matrix.indices(), self._matrix.values())
            )

        versions = {}
        for package in ("sentence-transformers", "transformers", "torch"):
            try:
                versions[package] = metadata.version(package)
            except metadata.PackageNotFoundError:
                versions[package] = None

        return {
            "retriever": "sparse",
            "config": asdict(self.config),
            "device_used": self._device,
            "corpus_device": self._corpus_device,
            "device_fallback_reason": self._fallback_reason,
            "similarity": "dot",
            "tie_break": "score descending, then passage_id ascending",
            "zero_scores_returned": False,
            "model_load_seconds": self._load_seconds,
            "corpus_encode_seconds": self._encode_seconds,
            "index": {
                "passages": len(self._passage_ids),
                "dimensions": dimensions,
                "size_bytes": size_bytes,
                "nonzeros_mean": (
                    sum(nonzeros) / len(nonzeros) if nonzeros else None
                ),
                # Nearest-rank 95th percentile.
                "nonzeros_p95": (
                    nonzeros[math.ceil(0.95 * len(nonzeros)) - 1] if nonzeros else None
                ),
                "nonzeros_max": nonzeros[-1] if nonzeros else None,
                "truncated_passages": self._truncated_passages,
            },
            "packages": versions,
        }
