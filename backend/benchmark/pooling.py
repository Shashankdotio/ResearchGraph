"""Judgment pools from stored rankings (design: "Process", steps 2 and 3).

The union of the top 20 of every system, plus any passages the question writer
named, shuffled and stripped of system names, ranks and scores. Which system
found what is kept in pool.json, apart from the blind view.
"""

import random
import uuid
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

from benchmark import runner
from benchmark.evaluation import REQUIRED_SYSTEMS
from benchmark.integrity import DatasetError, raise_if, require_private, sha256_file
from benchmark.plan import FrozenPlan
from benchmark.schema import LabelSet
from benchmark.workspace import dump, write_new

POOL_DEPTH = 20
# REQUIRED_SYSTEMS always need a run. bm25_bge_splade is required only when a
# test plan declares it, and is otherwise pooled when its runs are given.


def is_exploratory(pool: dict) -> bool:
    """A primary pool that lacks a required run. Read from pool.json.

    Derived, not read from the "exploratory" key, so pools written before that
    key existed are judged the same way.
    """
    return pool.get("supplementary_to") is None and not pool.get("complete")


def build_pool(
    dataset,
    run_dirs: Sequence[Path],
    private_dir: Path,
    *,
    seed: int = 0,
    writer_passages: dict[str, list[str]] | None = None,
    supplementary_to: LabelSet | None = None,
    allow_partial: bool = False,
    plan: FrozenPlan | None = None,
) -> Path:
    """Write pool.json and blind.json. Returns their directory.

    supplementary_to pools only passages that label version has not judged,
    which is also the only case where api_parity runs are accepted.

    A test pool needs the committed test plan. With a plan, every system it
    declares needs its run for the profile being pooled, and allow_partial is
    refused. Profiles other than standard are pooled afterwards, as a
    supplementary pool; the primary pool.json lists them as still awaited.

    A pool built with allow_partial that lacks a run is exploratory: see
    annotation.py. A pool never shows that the benchmark is complete; that is
    completion.benchmark_status.
    """
    questions = dataset.questions
    split = questions.split
    corpus = dataset.corpus
    wording = {q.question_id: q for q in questions.questions}
    versions = {q.question_id: q.question_version for q in questions.questions}
    found: dict[str, dict[str, list]] = {qid: {} for qid in wording}
    runs, problems = [], []

    if split == "test" and plan is None:
        raise DatasetError(["a test pool needs the committed test plan"])
    if plan is not None:
        if allow_partial:
            raise DatasetError(["allow_partial cannot be used with a test plan"])
        if plan.plan.benchmark_version != questions.benchmark_version:
            raise DatasetError(["the test plan is for another benchmark version"])
    declared = set() if plan is None else set(plan.plan.systems)

    for directory in run_dirs:
        record, rankings = runner.load_run(directory)
        where = record["run_id"]

        if (record["split"], record["corpus_hash"], record["question_versions"]) != (
            split, corpus.manifest.corpus_hash, versions
        ):
            problems.append(f"{where}: another split, corpus or question version")
            continue
        if record.get("question_fingerprints") != {
            qid: runner.question_fingerprint(q) for qid, q in wording.items()
        }:
            problems.append(f"{where}: a question changed without a new version")
            continue
        if record["profile"] != "standard" and supplementary_to is None:
            problems.append(f"{where}: the primary pool uses the standard profile")
        if any(
            (r["system"], r["profile"]) == (record["system"], record["profile"])
            for r in runs
        ):
            problems.append(f"{where}: second run of {record['system']}")
        if plan is not None:
            if record["profile"] not in plan.plan.profiles:
                problems.append(
                    f"{where}: the {record['profile']} profile is not in the test plan"
                )
            # A system declared when a run was made stays required.
            declared |= set((record.get("test_plan") or {}).get("systems", []))

        runs.append({
            "run_id": where,
            "system": record["system"],
            "profile": record["profile"],
            "rankings_sha256": record["rankings_sha256"],
            "code": record["code"],
        })

        for qid, rows in rankings.items():
            for rank, row in enumerate(rows[:POOL_DEPTH], 1):
                found[qid].setdefault(row["passage_id"], []).append({
                    "system": record["system"],
                    "profile": record["profile"],
                    "rank": rank,
                })

    given = {(r["system"], r["profile"]) for r in runs}
    primary = set(REQUIRED_SYSTEMS) | declared
    missing = sorted(s for s in primary if (s, "standard") not in given)

    if supplementary_to is None:
        if missing and not allow_partial:
            problems.append(f"no run for: {', '.join(missing)} (standard profile)")
    else:
        # A supplementary round for another declared profile needs all of it.
        for profile in sorted({p for _, p in given} - {"standard"}):
            absent = sorted(s for s in declared if (s, profile) not in given)
            if absent:
                problems.append(
                    f"no run for: {', '.join(absent)} ({profile} profile)"
                )

    awaiting = [] if plan is None or supplementary_to is not None else [
        {"system": system, "profile": profile}
        for profile in sorted(set(plan.plan.profiles) - {"standard"})
        for system in sorted(declared)
    ]

    for qid, passage_ids in (writer_passages or {}).items():
        if qid not in wording:
            problems.append(f"writer passages for an unknown question: {qid}")
            continue
        for passage_id in passage_ids:
            found[qid].setdefault(passage_id, []).append({"system": "question_writer"})

    problems += [
        f"{qid}: unknown passage_id: {passage_id}"
        for qid, passages in found.items()
        for passage_id in passages
        if passage_id not in corpus.passages
    ]
    raise_if(problems)

    if supplementary_to is not None:
        for question in supplementary_to.questions:
            for judgment in question.judgments:
                found.get(question.question_id, {}).pop(judgment.passage_id, None)

    pooled, blind = [], []

    for qid in sorted(found):
        order = sorted(found[qid])
        # Seeded per question, so a pool can be rebuilt exactly.
        random.Random(f"{seed}:{qid}").shuffle(order)

        if not order:
            continue

        pooled.append({
            "question_id": qid,
            "question_version": versions[qid],
            "passages": [
                {"passage_id": i, "retrieved_by": sorted(
                    found[qid][i], key=lambda s: (s["system"], s.get("profile", ""))
                )}
                for i in order
            ],
        })
        blind.append({
            "question_id": qid,
            "question_version": versions[qid],
            "question": wording[qid].question,
            "passages": [
                {"passage_id": i, "text": corpus.passages[i].text} for i in order
            ],
        })

    if not pooled:
        raise DatasetError(["there is nothing to pool"])

    pool_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}"
    directory = Path(private_dir) / split / "pools" / pool_id
    require_private(directory)
    directory.mkdir(parents=True)

    write_new(directory / "blind.json", dump({
        "pool_id": pool_id, "split": split, "questions": blind,
    }))
    write_new(directory / "pool.json", dump({
        "pool_id": pool_id,
        "split": split,
        "depth": POOL_DEPTH,
        "seed": seed,
        # complete speaks for the standard profile's primary pool only.
        "complete": not missing and supplementary_to is None,
        "exploratory": supplementary_to is None and bool(missing),
        "profiles_pooled": sorted({r["profile"] for r in runs}),
        "benchmark_complete": False,
        "missing_systems": missing,
        "test_plan_sha256": None if plan is None else plan.sha256,
        "awaiting_supplementary": awaiting,
        "supplementary_to": (
            None if supplementary_to is None else supplementary_to.label_version
        ),
        "benchmark_version": questions.benchmark_version,
        "corpus_version": corpus.manifest.corpus_version,
        "corpus_hash": corpus.manifest.corpus_hash,
        "question_set_version": questions.question_set_version,
        "input_hashes": dataset.hashes,
        "code": runner.git_state(),
        "runs": sorted(runs, key=lambda r: (r["system"], r["profile"])),
        "blind_sha256": sha256_file(directory / "blind.json"),
        "questions": pooled,
    }))
    return directory
