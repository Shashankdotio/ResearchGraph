"""Score one system's rankings against one split's labels.

Every retrieval system is described by the same SystemRun. This module imports
no retriever, database or model, and writes no files.

Results for the test split, and development results before the final
evaluation, are private under the design's "Git safety" rules.
"""

import csv
import io
import json
import math
import numbers
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace

from benchmark.integrity import DatasetError, raise_if
from benchmark.loader import (
    Corpus,
    derive_primary_scoring,
    eligible_questions,
    reporting_tier,
    target_paper_clusters,
)
from benchmark.metrics import (
    METRIC_NAMES,
    METRICS_VERSION,
    Judged,
    relevant_groups,
    score_question,
)
from benchmark.schema import LabeledQuestion, LabelSet

FIRST_STAGE_SYSTEMS = (
    "bm25", "bge", "bm25_bge", "splade", "bge_splade", "bm25_bge_splade",
)
SYSTEMS = FIRST_STAGE_SYSTEMS + tuple(f"{s}+ce" for s in FIRST_STAGE_SYSTEMS)
PROFILES = ("standard", "api_parity")
# Every pool and test plan needs these. bm25_bge_splade is optional.
REQUIRED_SYSTEMS = tuple(
    s + suffix
    for suffix in ("", "+ce")
    for s in FIRST_STAGE_SYSTEMS if s != "bm25_bge_splade"
)
DEEPEST_CUTOFF = 20


@dataclass(frozen=True)
class ScoredPassage:
    passage_id: str
    score: float


@dataclass(frozen=True)
class SystemRun:
    """What any retrieval system hands to the benchmark.

    rankings maps every question in the label file, excluded ones included, to
    that system's results. An empty list means the system returned nothing.
    Each score must be the one that decided the system's order (the reranker's
    score for "+ce" systems), because rankings are ordered by it here.
    """

    system: str
    profile: str
    split: str
    corpus_hash: str
    question_set_version: str
    rankings: Mapping[str, Sequence[ScoredPassage]]


def ranked(results) -> tuple[ScoredPassage, ...]:
    """Score descending, then passage_id ascending.

    Accepts any objects with passage_id and score, such as SparseSearchResult.
    """
    return tuple(
        sorted(
            (ScoredPassage(r.passage_id, float(r.score)) for r in results),
            key=lambda r: (-r.score, r.passage_id),
        )
    )


@dataclass(frozen=True)
class QuestionResult:
    question_id: str
    scored: bool
    ranking: tuple[ScoredPassage, ...]
    metrics: dict[str, float] | None
    exclusion_reasons: tuple[str, ...]
    unresolved_passage_ids: tuple[str, ...]
    missing_paper_ids: tuple[str, ...]
    ungrouped_passage_ids: tuple[str, ...]
    required_paper_count: int
    relevant_group_count: int | None
    # Within the deepest metric cutoff. They score zero until judged.
    unjudged_passage_ids: tuple[str, ...]


def _mean(rows: Sequence[dict[str, float]]) -> dict[str, float | None]:
    return {
        name: math.fsum(r[name] for r in rows) / len(rows) if rows else None
        for name in METRIC_NAMES
    }


@dataclass(frozen=True)
class EvaluationResult:
    system: str
    profile: str
    split: str
    benchmark_version: str
    corpus_version: str
    corpus_hash: str
    question_set_version: str
    annotation_version: str
    label_version: str
    metrics_version: str
    reporting_tier: str | None  # test split only
    clusters: tuple[tuple[str, ...], ...]  # eligible questions only
    unresolved_judgments: int
    questions: tuple[QuestionResult, ...]

    @property
    def eligible(self) -> tuple[QuestionResult, ...]:
        return tuple(q for q in self.questions if q.scored)

    @property
    def metrics(self) -> dict[str, float | None]:
        """Macro-average over eligible questions."""
        return _mean([q.metrics for q in self.eligible])

    @property
    def multi_paper_metrics(self) -> dict[str, float | None]:
        return _mean(
            [q.metrics for q in self.eligible if q.required_paper_count > 1]
        )

    @property
    def status_reasons(self) -> tuple[str, ...]:
        reasons = []
        if self.split != "test":
            reasons.append("development split")
        elif self.reporting_tier != "primary":
            reasons.append(f"reporting tier is {self.reporting_tier}")
        if any(q.unjudged_passage_ids for q in self.eligible):
            reasons.append("unjudged passages: judge them, relabel and rescore")
        return tuple(reasons)

    @property
    def status(self) -> str:
        return "exploratory" if self.status_reasons else "official"

    def scoring_summary(self) -> dict:
        excluded = [q for q in self.questions if not q.scored]

        def over(cutoff):
            return sum(q.relevant_group_count > cutoff for q in self.eligible)

        return {
            "eligible_questions": len(self.eligible),
            "excluded_question_count": len(excluded),
            "multi_paper_questions": sum(
                q.required_paper_count > 1 for q in self.eligible
            ),
            "target_paper_clusters": len(self.clusters),
            "cluster_sizes": [len(c) for c in self.clusters],
            "reporting_tier": self.reporting_tier,
            "unresolved_judgments": self.unresolved_judgments,
            "questions_over_10_relevant_groups": over(10),
            "questions_over_20_relevant_groups": over(20),
            "questions_with_unjudged_passages": sum(
                bool(q.unjudged_passage_ids) for q in self.eligible
            ),
            "excluded_questions": [
                {
                    "question_id": q.question_id,
                    "reasons": list(q.exclusion_reasons),
                    "unresolved_passage_ids": list(q.unresolved_passage_ids),
                    "missing_paper_ids": list(q.missing_paper_ids),
                    "ungrouped_passage_ids": list(q.ungrouped_passage_ids),
                }
                for q in excluded
            ],
        }

    def to_dict(self) -> dict:
        """The scoring part of the design's results format.

        The runner adds run_id, models, latency, environment and the rest.
        """
        header = (
            "system", "split", "benchmark_version", "corpus_version",
            "corpus_hash", "question_set_version", "annotation_version",
            "label_version", "metrics_version",
        )
        return {
            **{name: getattr(self, name) for name in header},
            "retrieval_config": {"profile": self.profile},
            "status": self.status,
            "status_reasons": list(self.status_reasons),
            "metrics": self.metrics,
            "multi_paper_metrics": self.multi_paper_metrics,
            "scoring": self.scoring_summary(),
            "per_question": [
                {
                    "question_id": q.question_id,
                    "scored": q.scored,
                    "ranking": [asdict(r) for r in q.ranking],
                    "metrics": q.metrics,
                    "relevant_group_count": q.relevant_group_count,
                    "unjudged_passage_ids": list(q.unjudged_passage_ids),
                }
                for q in self.questions
            ],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n"

    def to_csv(self) -> str:
        """One row per question. Excluded rows have empty metric cells."""
        columns = [
            "system", "profile", "split", "label_version", "status",
            "question_id", "scored", "exclusion_reasons", "returned",
            "relevant_group_count", "unjudged_count", *METRIC_NAMES,
        ]
        out = io.StringIO()
        writer = csv.DictWriter(out, columns, lineterminator="\n")
        writer.writeheader()

        for q in self.questions:
            writer.writerow({
                "system": self.system,
                "profile": self.profile,
                "split": self.split,
                "label_version": self.label_version,
                "status": self.status,
                "question_id": q.question_id,
                "scored": str(q.scored).lower(),
                "exclusion_reasons": ";".join(q.exclusion_reasons),
                "returned": len(q.ranking),
                "relevant_group_count": q.relevant_group_count,
                "unjudged_count": len(q.unjudged_passage_ids),
                **(q.metrics or {}),
            })

        return out.getvalue()


def _check_run(run: SystemRun, corpus: Corpus, labels: LabelSet) -> None:
    problems = []

    if run.system not in SYSTEMS:
        problems.append(f"unknown system: {run.system}")
    if run.profile not in PROFILES:
        problems.append(f"unknown profile: {run.profile}")
    if labels.corpus_hash != corpus.manifest.corpus_hash:
        problems.append("labels were written for another corpus")
    for field in ("split", "corpus_hash", "question_set_version"):
        if getattr(run, field) != getattr(labels, field):
            problems.append(f"run and labels disagree on {field}")

    question_ids = [q.question_id for q in labels.questions]
    if len(set(question_ids)) != len(question_ids):
        problems.append("labels hold a duplicate question_id")
    problems += [
        f"{i}: no ranking (pass an empty list if nothing was returned)"
        for i in question_ids if i not in run.rankings
    ]
    problems += [
        f"ranking for a question that is not in the labels: {i}"
        for i in run.rankings if i not in question_ids
    ]

    for question_id, results in run.rankings.items():
        seen = set()
        for r in results:
            where = f"{question_id}: {r.passage_id}"
            if r.passage_id not in corpus.passages:
                problems.append(f"{where}: not a passage in the corpus")
            if r.passage_id in seen:
                problems.append(f"{where}: returned twice")
            seen.add(r.passage_id)
            if (
                isinstance(r.score, bool)
                or not isinstance(r.score, numbers.Real)
                or not math.isfinite(r.score)
            ):
                problems.append(f"{where}: score is not a finite number")

    raise_if(problems)


def _check_labels(corpus: Corpus, question: LabeledQuestion) -> None:
    """Guards for LabelSets that did not come through load_labels."""
    ids = [j.passage_id for j in question.judgments]

    if len(set(ids)) != len(ids) or any(i not in corpus.passages for i in ids):
        raise DatasetError(
            [f"{question.question_id}: duplicate or unknown judged passage"]
        )

    expected = derive_primary_scoring(question, corpus)
    if (expected.status, sorted(expected.reasons)) != (
        question.primary_scoring.status, sorted(question.primary_scoring.reasons)
    ):
        raise DatasetError(
            [f"{question.question_id}: primary_scoring does not match the judgments"]
        )


def _score(
    corpus: Corpus, question: LabeledQuestion, results
) -> QuestionResult:
    _check_labels(corpus, question)
    scoring = question.primary_scoring
    ranking = ranked(results)
    ids = [r.passage_id for r in ranking]
    judged_ids = {j.passage_id for j in question.judgments}
    metrics = group_count = None

    if scoring.status == "included":
        judged = {
            j.passage_id: Judged(j.adjudicated_grade, j.evidence_group)
            for j in question.judgments
        }
        paper_of = {
            i: corpus.passages[i].paper_id for i in {*ids, *judged_ids}
        }
        try:
            metrics = score_question(
                ids, judged, paper_of, question.required_paper_ids
            )
            group_count = len(relevant_groups(judged))
        except ValueError as exc:
            raise DatasetError([f"{question.question_id}: {exc}"]) from exc

    return QuestionResult(
        question_id=question.question_id,
        scored=metrics is not None,
        ranking=ranking,
        metrics=metrics,
        exclusion_reasons=tuple(scoring.reasons),
        unresolved_passage_ids=tuple(scoring.unresolved_passage_ids),
        missing_paper_ids=tuple(scoring.missing_paper_ids),
        ungrouped_passage_ids=tuple(scoring.ungrouped_passage_ids),
        required_paper_count=len(question.required_paper_ids),
        relevant_group_count=group_count,
        unjudged_passage_ids=tuple(
            i for i in ids[:DEEPEST_CUTOFF] if i not in judged_ids
        ),
    )


def evaluate(run: SystemRun, corpus: Corpus, labels: LabelSet) -> EvaluationResult:
    """Score one run. Invalid or incomplete input raises DatasetError."""
    # Read each ranking once: a generator would be empty the second time.
    run = replace(run, rankings={k: tuple(v) for k, v in run.rankings.items()})
    _check_run(run, corpus, labels)

    questions = tuple(
        _score(corpus, q, run.rankings[q.question_id])
        for q in sorted(labels.questions, key=lambda q: q.question_id)
    )
    clusters = sorted(
        tuple(sorted(c)) for c in target_paper_clusters(eligible_questions(labels))
    )

    return EvaluationResult(
        system=run.system,
        profile=run.profile,
        split=labels.split,
        benchmark_version=labels.benchmark_version,
        corpus_version=labels.corpus_version,
        corpus_hash=labels.corpus_hash,
        question_set_version=labels.question_set_version,
        annotation_version=labels.annotation_version,
        label_version=labels.label_version,
        metrics_version=METRICS_VERSION,
        reporting_tier=reporting_tier(labels) if labels.split == "test" else None,
        clusters=tuple(clusters),
        unresolved_judgments=sum(
            j.resolution_status == "unresolved"
            for q in labels.questions for j in q.judgments
        ),
        questions=questions,
    )
