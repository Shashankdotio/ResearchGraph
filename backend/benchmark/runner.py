"""Run a system over frozen questions, and score stored rankings.

Two steps, because the design pools and judges rankings before labels exist:

    retrieve  questions + corpus  -> runs/<split>/<run_id>/{rankings,run}.json
    score     a run + labels      -> runs/<split>/<run_id>/scores/<id>/...

Every output is private under the design's "Git safety" rules and must be under
data/processed/ (or outside the repository). Nothing is ever overwritten.

    python -m benchmark.runner retrieve --help
    python -m benchmark.runner score --help
"""

import argparse
import csv
import hashlib
import io
import json
import math
import os
import platform
import subprocess
import sys
import time
import uuid
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

from app.services import sparse_search
from benchmark.agreement import annotator_agreement
from benchmark.evaluation import ScoredPassage, SystemRun, evaluate
from benchmark.integrity import (
    PRIVATE_DIR,
    REPO_ROOT,
    DatasetError,
    require_private,
    sha256_file,
    verify_hashes,
)
from benchmark.loader import (
    Corpus,
    check_split_separation,
    load_corpus,
    load_labels,
    load_questions,
)
from benchmark.plan import DEFAULT_PLAN, FrozenPlan, load_test_plan
from benchmark.schema import FrozenQuestionSet, LabelSet

PUBLIC_DIR = REPO_ROOT / "backend" / "evaluation" / "benchmark" / "corpus" / "v1"
DATA_DIR = PRIVATE_DIR / "benchmark" / "v1"
PACKAGES = (
    "numpy", "torch", "sentence-transformers", "transformers", "huggingface-hub",
    "rank-bm25", "sqlalchemy", "pgvector", "pymupdf",
)


class RunError(Exception):
    """The run cannot start, or a stored run cannot be used."""


# ----- dataset ----------------------------------------------------------------


@dataclass(frozen=True)
class DatasetPaths:
    public_dir: Path
    private_dir: Path
    hash_record: Path
    split: str
    questions: Path
    # Needed for a test run, to check that no required paper is in both splits.
    dev_questions: Path | None = None
    labels: Path | None = None
    annotations: tuple[Path, ...] = ()


@dataclass(frozen=True)
class Dataset:
    corpus: Corpus
    questions: FrozenQuestionSet
    labels: LabelSet | None
    hashes: dict[str, str]


def load_dataset(paths: DatasetPaths, *, allow_test: bool = False) -> Dataset:
    """Verify recorded hashes first, then load and cross-check everything."""
    if paths.split == "test" and not allow_test:
        raise RunError("test data is held out; pass allow_test only for the test stage")
    if paths.split == "test" and paths.dev_questions is None:
        raise RunError("a test run needs the dev questions to check split separation")

    private = Path(paths.private_dir).resolve()
    used = [
        private / "passages.text.jsonl", paths.questions, paths.dev_questions,
        paths.labels, *paths.annotations,
    ]
    names = {}

    for path in filter(None, used):
        resolved = Path(path).resolve()
        if not resolved.is_relative_to(private):
            raise RunError(f"{path} is not under the private directory {private}")
        names[resolved.relative_to(private).as_posix()] = resolved

    verify_hashes(paths.hash_record, private, required=names)

    corpus = load_corpus(paths.public_dir, private)
    questions = load_questions(
        paths.questions, corpus, paths.split, allow_test=allow_test
    )

    if paths.split == "test":
        dev = load_questions(paths.dev_questions, corpus, "dev")
        check_split_separation(dev, questions)

    labels = None
    if paths.labels is not None:
        labels = load_labels(
            paths.labels, corpus, questions, paths.annotations, allow_test=allow_test
        )

    hashes = {name: sha256_file(path) for name, path in sorted(names.items())}
    hashes["manifest.json"] = sha256_file(Path(paths.public_dir) / "manifest.json")
    return Dataset(corpus, questions, labels, hashes)


# ----- what gets recorded -----------------------------------------------------


def git_state() -> dict:
    def git(*args):
        return subprocess.run(
            ["git", "-C", str(REPO_ROOT), *args],
            capture_output=True, text=True, check=True,
        ).stdout.strip()

    try:
        return {
            "git_commit": git("rev-parse", "HEAD"),
            # Changes, including untracked files, to the code that runs.
            "dirty": bool(git(
                "status", "--porcelain", "--", "backend/app", "backend/benchmark"
            )),
        }
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": None, "dirty": None}


def environment(role: str) -> dict:
    def sysctl(name):
        if sys.platform != "darwin":
            return None
        try:
            return subprocess.run(
                ["sysctl", "-n", name], capture_output=True, text=True, check=True
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    memory = sysctl("hw.memsize")
    versions = {}
    for package in PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None

    return {
        "role": role,
        "machine": sysctl("hw.model") or platform.machine(),
        "chip": sysctl("machdep.cpu.brand_string") or platform.processor(),
        "ram_gb": round(int(memory) / 1024**3) if memory else None,
        "os": platform.platform(),
        "python": platform.python_version(),
        "packages": versions,
    }


def cached_revision(model_id: str) -> str | None:
    """The revision in the local model cache. The production code pins none."""
    try:
        from huggingface_hub import try_to_load_from_cache

        path = try_to_load_from_cache(model_id, "config.json")
    except Exception:
        return None

    return Path(path).parent.name if isinstance(path, str) else None


def _memory_mb() -> dict:
    peak = None
    try:
        import resource

        # Bytes on macOS, kilobytes on Linux.
        unit = 1024**2 if sys.platform == "darwin" else 1024
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / unit
    except ImportError:
        pass

    accelerator = None
    torch = sys.modules.get("torch")
    if torch is not None and torch.backends.mps.is_available():
        accelerator = torch.mps.driver_allocated_memory() / 1024**2

    return {"peak_rss": peak, "accelerator_at_end": accelerator}


def _percentiles(samples: Sequence[float]) -> dict:
    """Nearest-rank p50 and p95."""
    ordered = sorted(samples)
    return {
        f"p{p}": ordered[math.ceil(p / 100 * len(ordered)) - 1] for p in (50, 95)
    }


def _now() -> datetime:
    return datetime.now(timezone.utc)


def new_run_id(system_id: str, profile: str) -> str:
    return f"{_now():%Y%m%dT%H%M%SZ}_{system_id}_{profile}_{uuid.uuid4().hex[:8]}"


def _write_new(path: Path, text: str) -> None:
    with open(path, "x", encoding="utf-8") as handle:
        handle.write(text)


def _dump(value) -> str:
    return json.dumps(value, indent=2, allow_nan=False) + "\n"


# ----- retrieve ---------------------------------------------------------------


def _completed_test_runs(runs_dir: Path, header: dict) -> list[str]:
    found = []
    for path in sorted((runs_dir / "test").glob("*/run.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["state"] == "completed" and all(
            record[k] == header[k] for k in ("benchmark_version", "system", "profile")
        ):
            found.append(record["run_id"])
    return found


def question_fingerprint(question) -> str:
    """Changes when the wording, type or required papers change."""
    content = [
        question.question, question.question_type, sorted(question.required_paper_ids)
    ]
    return hashlib.sha256(json.dumps(content).encode("utf-8")).hexdigest()


def _records(split_dir: Path, benchmark_version: str):
    for path in sorted(split_dir.glob("*/run.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["benchmark_version"] == benchmark_version:
            yield record


def revised_questions(split_dir: Path, record: dict) -> list[str]:
    """Questions that other runs of this benchmark version saw differently."""
    mine = record.get("question_fingerprints", {})
    return sorted({
        qid
        for other in _records(split_dir, record["benchmark_version"])
        for qid, fingerprint in other.get("question_fingerprints", {}).items()
        if mine.get(qid, fingerprint) != fingerprint
    })


def _check_test_plan(
    plan: FrozenPlan | None, system, profile, runs_dir: Path, benchmark_version: str
) -> list[str]:
    """Refuse a test run the frozen plan does not cover. Returns status reasons."""
    if plan is None:
        raise RunError("a test run needs the committed test plan")

    declared = plan.plan
    name = system.system_id

    if declared.benchmark_version != benchmark_version:
        raise RunError("the test plan is for another benchmark version")
    if name not in declared.systems or profile.name not in declared.profiles:
        raise RunError(f"{name} ({profile.name}) is not declared in the test plan")

    loaded = {m["id"]: m.get("revision") for m in system.retriever.models()}
    # Every pin is checked, not only this system's: a wrong pin found after the
    # first test runs could not be corrected without marking later ones.
    for model_id in sorted({*declared.model_revisions, *loaded}):
        revision = loaded.get(model_id) or (
            sparse_search.MODEL_REVISION if model_id == sparse_search.MODEL_NAME
            else cached_revision(model_id)
        )
        if revision is None or declared.model_revisions.get(model_id) != revision:
            raise RunError(f"{model_id} does not match the test plan's revision")

    earlier = [
        r["test_plan"] for r in _records(runs_dir / "test", benchmark_version)
        if r.get("test_plan") and r["test_plan"]["sha256"] != plan.sha256
    ]
    if not earlier:
        return []
    if name.startswith("bm25_bge_splade") and any(
        name not in p["systems"] for p in earlier
    ):
        raise RunError(
            f"{name} was not declared before the first test run of this version"
        )
    return ["test plan changed after test output was produced"]


def run_retrieval(
    dataset: Dataset,
    system,
    profile,
    runs_dir: Path,
    *,
    repeats: int = 5,
    timeout_seconds: float | None = None,
    environment_role: str = "other",
    repeat_test_run: bool = False,
    plan: FrozenPlan | None = None,
    run_id: str | None = None,
    code: dict | None = None,
) -> Path:
    """Run every question and store the rankings. Returns the run directory.

    A query that raises makes the whole run "failed": no empty ranking is put in
    its place. timeout_seconds only flags slow queries; it cannot interrupt one.
    """
    if repeats < 1:
        raise RunError("repeats must be at least 1")

    runs_dir = Path(runs_dir)
    require_private(runs_dir)
    questions = dataset.questions
    split = questions.split
    code = git_state() if code is None else code
    header = {
        "benchmark_version": questions.benchmark_version,
        "system": system.system_id,
        "profile": profile.name,
    }
    reasons = []

    if split == "test":
        if code["dirty"] is not False:
            raise RunError(
                "a test run needs committed code: the design freezes every "
                "configuration before any test query"
            )
        previous = _completed_test_runs(runs_dir, header)
        if previous and not repeat_test_run:
            raise RunError(f"this test retrieval has already run: {previous[0]}")
        if previous:
            reasons.append("repeated test retrieval")
        reasons += _check_test_plan(
            plan, system, profile, runs_dir, questions.benchmark_version
        )

    run_id = run_id or new_run_id(system.system_id, profile.name)
    directory = runs_dir / split / run_id
    directory.parent.mkdir(parents=True, exist_ok=True)
    directory.mkdir()  # fails if the run exists

    created = _now().isoformat()
    ordered_questions = sorted(questions.questions, key=lambda q: q.question_id)
    rankings, samples, failures, slow, unstable = {}, {}, [], [], []
    load_seconds = None

    try:
        started = time.perf_counter()
        system.retriever.prepare()
        load_seconds = time.perf_counter() - started
        # Warm-up, not measured.
        if ordered_questions:
            system.retrieve(ordered_questions[0].question, profile)
    except Exception as exc:
        failures.append({"question_id": None, "error": f"{type(exc).__name__}: {exc}"})

    for question in ordered_questions if not failures else []:
        qid = question.question_id
        try:
            for repeat in range(repeats):
                times: dict[str, float] = {}
                started = time.perf_counter()
                results = system.retrieve(question.question, profile, times)
                times["total"] = (time.perf_counter() - started) * 1000

                for stage, value in times.items():
                    samples.setdefault(stage, []).append(value)
                if timeout_seconds is not None and times["total"] > timeout_seconds * 1000:
                    slow.append(qid)

                if repeat == 0:
                    rankings[qid] = results
                    count = getattr(system.retriever, "count_truncated", None)
                    if count:
                        count(question.question, profile.depth)
                elif [r.passage_id for r in results] != [
                    r.passage_id for r in rankings[qid]
                ]:
                    unstable.append(qid)
        except Exception as exc:
            rankings.pop(qid, None)
            failures.append(
                {"question_id": qid, "error": f"{type(exc).__name__}: {exc}"}
            )

    models = [
        {**m, "revision": m.get("revision") or cached_revision(m["id"])}
        for m in system.retriever.models()
    ]
    if failures:
        reasons.append("retrieval failed")
    if any(m["revision"] is None for m in models):
        reasons.append("a model revision is unknown")
    if unstable:
        reasons.append("rankings changed between repeats")
    if slow:
        reasons.append("queries exceeded the time limit")

    _write_new(directory / "rankings.json", _dump({
        qid: [asdict(r) for r in results] for qid, results in rankings.items()
    }))

    settings = system.retriever.settings()
    statistics = system.retriever.statistics()
    _write_new(directory / "run.json", _dump({
        "run_id": run_id,
        "created_at": created,
        "state": "failed" if failures else "completed",
        "run_status_reasons": reasons,
        **header,
        "split": split,
        "corpus_version": dataset.corpus.manifest.corpus_version,
        "corpus_hash": dataset.corpus.manifest.corpus_hash,
        "question_set_version": questions.question_set_version,
        "question_versions": {
            q.question_id: q.question_version for q in ordered_questions
        },
        "question_fingerprints": {
            q.question_id: question_fingerprint(q) for q in ordered_questions
        },
        "test_plan": None if split != "test" else {
            "sha256": plan.sha256, "systems": plan.plan.systems,
        },
        "input_hashes": dataset.hashes,
        "rankings_sha256": sha256_file(directory / "rankings.json"),
        "code": code,
        "models": models,
        "retrieval_config": {
            "profile": profile.name,
            "candidate_depth": profile.depth,
            "rrf_k": settings.get("rrf_k"),
            "rerank_depth": profile.depth if system.system_id.endswith("+ce") else None,
            "max_active_dims": None,
            "search_backend": system.store.backend,
            "tie_break": "score descending, then passage_id ascending",
            **{k: v for k, v in settings.items() if k != "rrf_k"},
        },
        "warmup_queries": 1,
        "repeats": repeats,
        "timeout_seconds": timeout_seconds,
        "latency_ms": {k: _percentiles(v) for k, v in sorted(samples.items())},
        # Everything before the first query. The index block splits out the
        # encoder's load and corpus encoding times where there is an encoder.
        "prepare_seconds": load_seconds,
        "memory_mb": _memory_mb(),
        "index": {"passages": len(dataset.corpus.passages), **statistics},
        "returned_counts": {qid: len(r) for qid, r in rankings.items()},
        "failures": failures,
        "slow_queries": sorted(set(slow)),
        "unstable_queries": unstable,
        "corpus_warnings": list(dataset.corpus.warnings),
        "environment": environment(environment_role),
    }))

    return directory


# ----- score ------------------------------------------------------------------


def load_run(directory: Path) -> tuple[dict, dict]:
    directory = Path(directory)
    try:
        record = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    except OSError as exc:
        raise RunError(f"{directory}: not a finished run") from exc

    if record["state"] != "completed":
        raise RunError(f"{record['run_id']}: the run failed and cannot be scored")
    if sha256_file(directory / "rankings.json") != record["rankings_sha256"]:
        raise RunError(f"{record['run_id']}: rankings.json changed after the run")

    rankings = json.loads((directory / "rankings.json").read_text(encoding="utf-8"))
    return record, rankings


def score_run(directory: Path, dataset: Dataset) -> Path:
    """Score stored rankings against a label version. Models are not rerun."""
    directory = Path(directory)
    require_private(directory)
    labels = dataset.labels

    if labels is None:
        raise RunError("scoring needs a label file")

    record, rankings = load_run(directory)
    questions = dataset.questions

    if record["question_versions"] != {
        q.question_id: q.question_version for q in questions.questions
    }:
        raise RunError("the run used a different set of questions or versions")

    changed = sorted(
        name for name, digest in record["input_hashes"].items()
        if dataset.hashes.get(name, digest) != digest
    )
    if changed:
        raise RunError(f"changed since the run was retrieved: {', '.join(changed)}")

    result = evaluate(
        SystemRun(
            system=record["system"],
            profile=record["profile"],
            split=record["split"],
            corpus_hash=record["corpus_hash"],
            question_set_version=record["question_set_version"],
            rankings={
                qid: [ScoredPassage(r["passage_id"], r["score"]) for r in rows]
                for qid, rows in rankings.items()
            },
        ),
        dataset.corpus,
        labels,
    )

    if record["split"] == "test" and not record.get("test_plan"):
        raise RunError("this test run was not made under a test plan")

    reasons = [*result.status_reasons, *record["run_status_reasons"]]
    revised = revised_questions(directory.parent, record)
    if revised:
        reasons.append(
            f"questions revised after system output: {', '.join(revised)}"
        )
    status = "exploratory" if reasons else "official"
    agreement = annotator_agreement(labels) if any(
        q.judgments for q in labels.questions
    ) else None
    scored = result.to_dict()
    report = {
        **record,
        **scored,
        "retrieval_config": record["retrieval_config"],
        "status": status,
        "status_reasons": reasons,
        # status speaks for this run only, never for the benchmark.
        "benchmark_complete": False,
        "benchmark_completion": (
            f"not shown by one run: this covers {record['system']} under the "
            f"{record['profile']} profile; standard and api_parity are both "
            "planned (python -m benchmark.prepare status)"
        ),
        "agreement": None if agreement is None else asdict(agreement),
        "scoring_input_hashes": dataset.hashes,
        "scored_at": _now().isoformat(),
    }

    rows = list(csv.DictReader(io.StringIO(result.to_csv())))
    table = io.StringIO()
    writer = csv.DictWriter(table, list(rows[0]) if rows else [], lineterminator="\n")
    writer.writeheader()
    writer.writerows({**row, "status": status} for row in rows)

    name = f"{_now():%Y%m%dT%H%M%SZ}_{labels.label_version}_{uuid.uuid4().hex[:8]}"
    output = directory / "scores" / name
    output.parent.mkdir(exist_ok=True)
    output.mkdir()
    _write_new(output / "results.json", _dump(report))
    _write_new(output / "per_question.csv", table.getvalue())
    return output


# ----- command line -----------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m benchmark.runner")
    commands = parser.add_subparsers(dest="command", required=True)
    retrieve = commands.add_parser("retrieve", help="run a system and store rankings")
    score = commands.add_parser("score", help="score a stored run against labels")

    for sub in (retrieve, score):
        sub.add_argument("--split", choices=("dev", "test"), required=True)
        sub.add_argument("--questions", type=Path, required=True)
        sub.add_argument("--dev-questions", type=Path)
        sub.add_argument("--public-dir", type=Path, default=PUBLIC_DIR)
        sub.add_argument("--private-dir", type=Path, default=DATA_DIR)
        sub.add_argument("--hash-record", type=Path)
        sub.add_argument("--allow-test", action="store_true")

    retrieve.add_argument("--system", required=True)
    retrieve.add_argument(
        "--profile", choices=("standard", "api_parity"), required=True
    )
    retrieve.add_argument("--backend", choices=("memory", "database"), default="memory")
    # Unset picks MPS, then CUDA, then CPU.
    retrieve.add_argument("--splade-device", choices=("cpu", "mps", "cuda"))
    retrieve.add_argument("--runs-dir", type=Path)
    retrieve.add_argument("--repeats", type=int, default=5)
    retrieve.add_argument("--timeout-seconds", type=float)
    retrieve.add_argument(
        "--environment-role",
        choices=("primary_reference", "secondary_reference", "other"),
        default="other",
    )
    retrieve.add_argument("--repeat-test-run", action="store_true")
    retrieve.add_argument("--test-plan", type=Path, default=DEFAULT_PLAN)
    retrieve.add_argument("--allow-download", action="store_true")

    score.add_argument("--run", type=Path, required=True)
    score.add_argument("--labels", type=Path, required=True)
    score.add_argument("--annotations", type=Path, nargs="+", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    paths = DatasetPaths(
        public_dir=args.public_dir,
        private_dir=args.private_dir,
        hash_record=args.hash_record or args.public_dir / "private_hashes.json",
        split=args.split,
        questions=args.questions,
        dev_questions=args.dev_questions,
        labels=getattr(args, "labels", None),
        annotations=tuple(getattr(args, "annotations", ())),
    )

    try:
        dataset = load_dataset(paths, allow_test=args.allow_test)

        if args.command == "score":
            print(score_run(args.run, dataset))
            return 0

        plan = None
        if args.split == "test":
            # Earlier test runs are looked up here, so the place is fixed.
            if args.runs_dir is not None:
                raise RunError("--runs-dir cannot be used for a test run")
            plan = load_test_plan(args.test_plan)

        # Set before any model library is imported: cached weights only.
        if not args.allow_download:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")

        from benchmark import adapters

        session = engine = None
        try:
            if args.backend == "database":
                url = os.environ.get("DATABASE_URL")
                if not url:
                    raise RunError("set DATABASE_URL to a benchmark-only database")
                from app.database import create_database_engine, create_session_factory

                engine = create_database_engine(url)
                session = create_session_factory(engine)()
                store = adapters.database_store(
                    session, dataset.corpus,
                    require_embeddings="bge" in args.system,
                )
            else:
                store = adapters.memory_store(dataset.corpus)

            extra = {}
            if "splade" in args.system:
                from app.services.sparse_search import SparseConfig

                extra["splade"] = adapters.SpladeRetriever(
                    store, SparseConfig(device=args.splade_device)
                )

            directory = run_retrieval(
                dataset,
                adapters.build_system(args.system, store, extra=extra),
                adapters.PROFILES[args.profile],
                args.runs_dir or args.private_dir / "runs",
                repeats=args.repeats,
                timeout_seconds=args.timeout_seconds,
                environment_role=args.environment_role,
                repeat_test_run=args.repeat_test_run,
                plan=plan,
            )
        finally:
            if session is not None:
                session.close()
            if engine is not None:
                engine.dispose()

        record = json.loads((directory / "run.json").read_text(encoding="utf-8"))
        print(f"{record['state']}: {directory}")
        return 0 if record["state"] == "completed" else 1
    except Exception as exc:
        # Only the expected kinds are reported briefly; anything else is a bug.
        if isinstance(exc, (RunError, DatasetError)) or type(exc).__name__ == "AdapterError":
            print(f"error: {exc}", file=sys.stderr)
            return 2
        raise


if __name__ == "__main__":
    raise SystemExit(main())
