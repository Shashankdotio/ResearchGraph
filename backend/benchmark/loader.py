"""Load benchmark files and enforce the design's validation rules.

Nothing here retrieves or scores. Development code loads the development split
only; test files need allow_test=True.
"""

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from benchmark.integrity import (
    DatasetError,
    corpus_hash,
    jsonl_lines,
    load_json,
    load_jsonl,
    raise_if,
    require_private,
)
from benchmark.passages import Passage, parse_passage_id, text_sha256
from benchmark.schema import (
    CorpusManifest,
    FrozenQuestion,
    FrozenQuestionSet,
    LabeledQuestion,
    LabelSet,
    OriginalAnnotation,
    Paper,
    PassageMetadata,
    PassageText,
    PrimaryScoring,
    PublicQuestionSet,
)


@dataclass(frozen=True)
class Corpus:
    manifest: CorpusManifest
    papers: dict[str, Paper]
    passages: dict[str, Passage]
    warnings: tuple[str, ...]


def _duplicates(values: Iterable[str], what: str) -> list[str]:
    return [f"duplicate {what}: {v}" for v, n in Counter(values).items() if n > 1]


# ----- corpus -----------------------------------------------------------------


def load_corpus(public_dir: Path, private_dir: Path) -> Corpus:
    """Load a frozen corpus and check every text against its recorded hash."""
    public_dir, private_dir = Path(public_dir), Path(private_dir)
    require_private(private_dir)

    manifest = load_json(public_dir / "manifest.json", CorpusManifest)
    metadata_path = public_dir / "passages.metadata.jsonl"
    metadata = load_jsonl(metadata_path, PassageMetadata)
    texts = load_jsonl(private_dir / "passages.text.jsonl", PassageText)

    problems = _duplicates((p.paper_id for p in manifest.papers), "paper_id")
    problems += _duplicates((p.pdf_sha256 for p in manifest.papers), "pdf_sha256")
    problems += _duplicates((m.passage_id for m in metadata), "passage_id")
    problems += _duplicates((t.passage_id for t in texts), "passage_id in text file")

    if corpus_hash(jsonl_lines(metadata_path)) != manifest.corpus_hash:
        problems.append("passages.metadata.jsonl does not match corpus_hash")

    papers = {p.paper_id: p for p in manifest.papers}
    problems += [
        f"{p.paper_id}: not approved for a frozen corpus "
        f"(rights_review_status is {p.rights_review_status})"
        for p in manifest.papers
        if p.rights_review_status != "approved"
    ]

    text_by_id = {t.passage_id: t.text for t in texts}
    known = {m.passage_id for m in metadata}
    problems += [f"text for unknown passage_id: {i}" for i in text_by_id if i not in known]

    passages = {}

    for item in metadata:
        where = item.passage_id
        paper = papers.get(item.paper_id)

        try:
            parts = parse_passage_id(item.passage_id)
        except ValueError as exc:
            problems.append(str(exc))
            continue

        if parts != (
            item.document_sha256, item.page_number, item.char_start, item.char_end
        ):
            problems.append(f"{where}: passage_id disagrees with its own fields")

        if paper is None:
            problems.append(f"{where}: paper_id is not in the manifest")
        else:
            if item.document_sha256 != paper.pdf_sha256:
                problems.append(f"{where}: document_sha256 is not the paper's PDF")
            if item.page_number > paper.page_count:
                problems.append(f"{where}: page_number is past the last page")

        text = text_by_id.get(item.passage_id)

        if text is None:
            problems.append(f"{where}: no local text")
        elif text_sha256(text) != item.text_sha256:
            problems.append(f"{where}: local text does not match text_sha256")
        else:
            passages[where] = Passage(**item.model_dump(), text=text)

    problems += [
        f"{paper_id}: no passages"
        for paper_id in papers
        if paper_id not in {m.paper_id for m in metadata}
    ]
    raise_if(problems)

    warnings = []
    if not 15 <= len(papers) <= 20:
        warnings.append(f"{len(papers)} papers; the design calls for 15 to 20")

    return Corpus(manifest, papers, passages, tuple(warnings))


# ----- questions and splits ---------------------------------------------------


def _check_split_access(split: str, allow_test: bool) -> None:
    if split == "test" and not allow_test:
        raise DatasetError(
            ["test data is held out; pass allow_test=True only for the test stage"]
        )


def load_questions(
    path: Path, corpus: Corpus, split: str, *, allow_test: bool = False
) -> FrozenQuestionSet:
    """Load the frozen wording and required papers for one split."""
    _check_split_access(split, allow_test)
    require_private(path)
    questions = load_json(path, FrozenQuestionSet)

    problems = []
    if questions.split != split:
        problems.append(f"{path}: split is '{questions.split}', expected '{split}'")
    if questions.corpus_version != corpus.manifest.corpus_version:
        problems.append(f"{path}: written for another corpus_version")
    if questions.corpus_hash != corpus.manifest.corpus_hash:
        problems.append(f"{path}: corpus_hash does not match the corpus")

    problems += _duplicates((q.question_id for q in questions.questions), "question_id")
    problems += [
        f"{q.question_id}: required paper is not in the corpus: {paper_id}"
        for q in questions.questions
        for paper_id in q.required_paper_ids
        if paper_id not in corpus.papers
    ]
    raise_if(problems)
    return questions


def check_split_separation(dev: FrozenQuestionSet, test: FrozenQuestionSet) -> None:
    """A required paper and a question ID belong to one split only."""
    if (dev.split, test.split) != ("dev", "test"):
        raise DatasetError(["expected a dev question set and a test question set"])

    problems = []
    for field in ("benchmark_version", "corpus_version", "corpus_hash"):
        if getattr(dev, field) != getattr(test, field):
            problems.append(f"dev and test disagree on {field}")

    shared_ids = {q.question_id for q in dev.questions} & {
        q.question_id for q in test.questions
    }
    problems += [f"question_id used in both splits: {i}" for i in sorted(shared_ids)]

    shared_papers = {p for q in dev.questions for p in q.required_paper_ids} & {
        p for q in test.questions for p in q.required_paper_ids
    }
    problems += [
        f"required paper used in both splits: {p}" for p in sorted(shared_papers)
    ]
    raise_if(problems)


def check_public_questions(
    path: Path, frozen: FrozenQuestionSet, corpus: Corpus
) -> None:
    """dev.questions.json holds only approved dev wording and public metadata."""
    public = load_json(path, PublicQuestionSet)

    if frozen.split != "dev":
        raise DatasetError(["only development questions may be public"])

    problems = [
        f"{path}: {field} differs from the frozen set"
        for field in ("benchmark_version", "corpus_version", "question_set_version")
        if getattr(public, field) != getattr(frozen, field)
    ]
    problems += _duplicates((q.question_id for q in public.questions), "question_id")

    frozen_by_id = {q.question_id: q for q in frozen.questions}

    for q in public.questions:
        source = frozen_by_id.get(q.question_id)

        if source is None:
            problems.append(f"{q.question_id}: not a frozen development question")
        elif any(
            getattr(q, f) != getattr(source, f)
            for f in ("question_version", "question", "question_type")
        ):
            problems.append(f"{q.question_id}: differs from the frozen question")

        if any(p.text in q.question for p in corpus.passages.values()):
            problems.append(f"{q.question_id}: contains copied passage text")

    raise_if(problems)


# ----- labels -----------------------------------------------------------------


def positive_paper_ids(question: LabeledQuestion, corpus: Corpus) -> list[str]:
    return sorted({
        corpus.passages[j.passage_id].paper_id
        for j in question.judgments
        if j.adjudicated_grade
    })


def derive_primary_scoring(
    question: LabeledQuestion, corpus: Corpus
) -> PrimaryScoring:
    """The design's "Primary scored set" rules."""
    unresolved = sorted(
        j.passage_id for j in question.judgments if j.resolution_status == "unresolved"
    )
    grouping_open = question.grouping_status == "unresolved"
    ungrouped = sorted(
        j.passage_id
        for j in question.judgments
        if j.adjudicated_grade and j.evidence_group is None
    )
    # An ungrouped grade-2 passage counts only while grouping is unresolved.
    covered = {
        corpus.passages[j.passage_id].paper_id
        for j in question.judgments
        if j.adjudicated_grade == 2
        and (j.evidence_group is not None or grouping_open)
    }
    missing = sorted(set(question.required_paper_ids) - covered)

    reasons = [
        reason
        for reason, applies in (
            ("unresolved_judgment", unresolved),
            ("missing_required_evidence", missing),
            ("unresolved_grouping", grouping_open),
        )
        if applies
    ]

    return PrimaryScoring(
        status="excluded" if reasons else "included",
        reasons=reasons,
        unresolved_passage_ids=unresolved,
        missing_paper_ids=missing,
        ungrouped_passage_ids=ungrouped if grouping_open else [],
    )


def _sorted_scoring(scoring: PrimaryScoring) -> dict:
    return {
        key: sorted(value) if isinstance(value, list) else value
        for key, value in scoring.model_dump().items()
    }


def _check_labeled_question(
    question: LabeledQuestion, frozen: FrozenQuestion, corpus: Corpus
) -> list[str]:
    qid = question.question_id
    problems = _duplicates(
        (j.passage_id for j in question.judgments), f"judgment in {qid}"
    )

    for field in (
        "question_version", "question", "question_type",
        "question_writer", "question_reviewer",
    ):
        if getattr(question, field) != getattr(frozen, field):
            problems.append(f"{qid}: {field} differs from the frozen question")

    if sorted(question.required_paper_ids) != sorted(frozen.required_paper_ids):
        problems.append(f"{qid}: required_paper_ids differs from the frozen question")

    unknown = [
        j.passage_id for j in question.judgments if j.passage_id not in corpus.passages
    ]
    if unknown:
        return problems + [f"{qid}: unknown passage_id: {i}" for i in unknown]

    groups: dict[str, list] = {}
    for judgment in question.judgments:
        if judgment.evidence_group is not None:
            groups.setdefault(judgment.evidence_group, []).append(judgment)
        elif judgment.adjudicated_grade and question.grouping_status != "unresolved":
            problems.append(f"{qid}: {judgment.passage_id} needs an evidence_group")

    for name, members in groups.items():
        if len({corpus.passages[j.passage_id].paper_id for j in members}) > 1:
            problems.append(f"{qid}: evidence group {name} spans two papers")
        if len(members) > 1 and any(j.adjudicated_grade != 2 for j in members):
            problems.append(
                f"{qid}: evidence group {name} has several members, so all need grade 2"
            )

    expected = derive_primary_scoring(question, corpus)

    if (question.grouping_status == "unresolved") != bool(
        expected.ungrouped_passage_ids
    ):
        problems.append(
            f"{qid}: grouping_status is 'unresolved' exactly when passages are ungrouped"
        )
    if _sorted_scoring(question.primary_scoring) != _sorted_scoring(expected):
        problems.append(f"{qid}: primary_scoring does not match the judgments")
    if sorted(question.positive_paper_ids) != positive_paper_ids(question, corpus):
        problems.append(f"{qid}: positive_paper_ids does not match the judgments")

    return problems


def _check_original_annotations(
    labels: LabelSet, annotation_paths: Sequence[Path]
) -> list[str]:
    """Label files copy the grades; the annotators' own files are the record."""
    original: dict[tuple, int] = {}
    problems = []

    for path in annotation_paths:
        require_private(path)
        rows = load_jsonl(path, OriginalAnnotation)

        if len({r.annotator for r in rows}) > 1:
            problems.append(f"{path}: holds more than one annotator")

        for row in rows:
            if row.split != labels.split:
                problems.append(f"{path}: holds a '{row.split}' annotation")
                continue

            key = (row.question_id, row.question_version, row.passage_id, row.annotator)

            if key in original:
                problems.append(f"duplicate original annotation: {key}")

            original[key] = row.grade

    copied = {
        (q.question_id, q.question_version, j.passage_id, a.annotator): a.grade
        for q in labels.questions
        for j in q.judgments
        for a in j.annotations
    }

    problems += [f"no original annotation for {k}" for k in copied if k not in original]
    problems += [
        f"grade differs from the original annotation for {k}"
        for k, grade in copied.items()
        if k in original and original[k] != grade
    ]
    problems += [
        f"original annotation missing from the labels: {k}"
        for k in original
        if k not in copied
    ]
    return problems


def load_labels(
    path: Path,
    corpus: Corpus,
    questions: FrozenQuestionSet,
    annotation_paths: Sequence[Path],
    *,
    allow_test: bool = False,
) -> LabelSet:
    """Load one split's final labels and check every rule in the design."""
    _check_split_access(questions.split, allow_test)
    require_private(path)
    labels = load_json(path, LabelSet)

    problems = [
        f"{path}: {field} differs from the frozen question set"
        for field in (
            "split", "benchmark_version", "corpus_version",
            "corpus_hash", "question_set_version",
        )
        if getattr(labels, field) != getattr(questions, field)
    ]
    if problems:
        raise DatasetError(problems)

    frozen = {q.question_id: q for q in questions.questions}
    problems += _duplicates((q.question_id for q in labels.questions), "question_id")
    # Excluded questions stay in the file, so every frozen question must be there.
    problems += [
        f"{i}: frozen question has no label record"
        for i in frozen
        if i not in {q.question_id for q in labels.questions}
    ]

    for question in labels.questions:
        if question.question_id not in frozen:
            problems.append(f"{question.question_id}: not a frozen question")
        else:
            problems += _check_labeled_question(
                question, frozen[question.question_id], corpus
            )

    problems += _check_original_annotations(labels, annotation_paths)
    raise_if(problems)
    return labels


# ----- eligibility and reporting ----------------------------------------------


def eligible_questions(labels: LabelSet) -> list[LabeledQuestion]:
    return [q for q in labels.questions if q.primary_scoring.status == "included"]


def target_paper_clusters(questions: Iterable[FrozenQuestion]) -> list[set[str]]:
    """Group question IDs that share a required paper, directly or by a chain."""
    clusters: list[tuple[set[str], set[str]]] = []

    for question in questions:
        papers = set(question.required_paper_ids)
        ids = {question.question_id}
        separate = []

        for cluster_papers, cluster_ids in clusters:
            if cluster_papers & papers:
                papers |= cluster_papers
                ids |= cluster_ids
            else:
                separate.append((cluster_papers, cluster_ids))

        clusters = [*separate, (papers, ids)]

    return [ids for _, ids in clusters]


def reporting_tier(labels: LabelSet) -> str:
    """The design's "Minimum test set" table. It applies to the test split only."""
    if labels.split != "test":
        raise ValueError("Reporting tiers apply to the test split only.")

    eligible = eligible_questions(labels)

    if len(eligible) < 10:
        return "no_primary_comparison"
    if len(eligible) < 20 or len(target_paper_clusters(eligible)) < 10:
        return "exploratory"
    return "primary"
