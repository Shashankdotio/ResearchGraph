"""Record shapes for the benchmark files.

Unknown fields are rejected and types are not coerced, so a grade of "2", 2.0 or
true is an error.
"""

from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from benchmark.passages import SHA256_PATTERN

Text = Annotated[str, Field(min_length=1, pattern=r"\S")]
Sha256 = Annotated[str, Field(pattern=rf"^{SHA256_PATTERN}$")]
# Not Literal[0, 1, 2], which would accept 2.0.
Grade = Annotated[int, Field(strict=True, ge=0, le=2)]
Split = Literal["dev", "test"]
QuestionType = Literal["factual", "method", "result", "comparison", "mismatch"]
Reason = Literal[
    "unresolved_judgment", "missing_required_evidence", "unresolved_grouping"
]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


# ----- corpus -----------------------------------------------------------------


class Paper(Record):
    paper_id: Text
    title: Text
    doi: Text | None = None
    openalex_id: Text | None = None
    # CC BY or CC0 only; NC, ND and SA variants do not match.
    license_id: Annotated[str, Field(pattern=r"^(CC-BY-[0-9]\.[0-9]|CC0-1\.0)$")]
    license_url: Text
    source_url: Text
    retrieval_date: Annotated[date, Field(strict=False)]
    pdf_sha256: Sha256
    page_count: Annotated[int, Field(ge=1)]
    rights_review_status: Literal["pending", "approved", "rejected"]
    rights_reviewer: Text | None
    rights_review_date: Annotated[date, Field(strict=False)] | None
    license_evidence_source: Text

    @model_validator(mode="after")
    def check_provenance(self) -> "Paper":
        if not (self.doi or self.openalex_id):
            raise ValueError("a doi or an openalex_id is required")
        if self.rights_review_status == "approved" and not (
            self.rights_reviewer and self.rights_review_date
        ):
            raise ValueError("an approved paper needs a reviewer and a review date")
        return self


class Extraction(Record):
    pymupdf_version: Text
    extractor_commit: Text
    max_chars: Annotated[int, Field(ge=1)]
    overlap: Annotated[int, Field(ge=0)]


class CorpusManifest(Record):
    corpus_version: Text
    corpus_hash: Sha256
    extraction: Extraction
    papers: Annotated[list[Paper], Field(min_length=1)]


class PassageMetadata(Record):
    """One line of passages.metadata.jsonl. It never holds text."""

    passage_id: Text
    paper_id: Text
    document_sha256: Sha256
    page_number: Annotated[int, Field(ge=1)]
    char_start: Annotated[int, Field(ge=0)]
    char_end: Annotated[int, Field(ge=1)]
    text_sha256: Sha256


class PassageText(Record):
    """One line of passages.text.jsonl (local only)."""

    passage_id: Text
    text: Text


# ----- questions --------------------------------------------------------------


class PublicQuestion(Record):
    question_id: Text
    question_version: Text
    question: Text
    question_type: QuestionType


class PublicQuestionSet(Record):
    """dev.questions.json: the only question file that may be committed."""

    benchmark_version: Text
    corpus_version: Text
    question_set_version: Text
    questions: list[PublicQuestion]


class FrozenQuestion(PublicQuestion):
    question_writer: Text
    question_reviewer: Text
    required_paper_ids: Annotated[list[Text], Field(min_length=1)]

    @model_validator(mode="after")
    def check_review(self) -> "FrozenQuestion":
        if self.question_writer == self.question_reviewer:
            raise ValueError("question_writer and question_reviewer must differ")
        if len(set(self.required_paper_ids)) != len(self.required_paper_ids):
            raise ValueError("required_paper_ids contains duplicates")
        return self


class FrozenQuestionSet(Record):
    """Private: wording and required papers, frozen before any pooling."""

    benchmark_version: Text
    corpus_version: Text
    corpus_hash: Sha256
    question_set_version: Text
    split: Split
    questions: list[FrozenQuestion]


# ----- annotations and labels -------------------------------------------------


class OriginalAnnotation(Record):
    """One line of an annotator's own file (private, never edited)."""

    annotator: Text
    split: Split
    label_version: Text
    question_id: Text
    question_version: Text
    passage_id: Text
    grade: Grade


class GradeEntry(Record):
    annotator: Text
    grade: Grade


class Judgment(Record):
    passage_id: Text
    annotations: Annotated[list[GradeEntry], Field(min_length=2, max_length=2)]
    resolution_status: Literal["agreed", "joint", "third_reviewer", "unresolved"]
    adjudicated_grade: Grade | None
    adjudicator: Text | None
    disagreement_rationale: Text | None
    evidence_group: Text | None

    @model_validator(mode="after")
    def check_adjudication(self) -> "Judgment":
        first, second = self.annotations

        if first.annotator == second.annotator:
            raise ValueError("the two grades must come from different annotators")

        agree = first.grade == second.grade
        status = self.resolution_status

        if status == "agreed":
            ok = (
                agree
                and self.adjudicated_grade == first.grade
                and self.adjudicator is None
                and self.disagreement_rationale is None
            )
        else:
            ok = not agree and self.disagreement_rationale is not None
            if status == "joint":
                ok = ok and self.adjudicator == "joint"
                ok = ok and self.adjudicated_grade is not None
            elif status == "third_reviewer":
                ok = ok and self.adjudicator not in (None, "joint")
                ok = ok and self.adjudicator not in (first.annotator, second.annotator)
                ok = ok and self.adjudicated_grade is not None
            else:
                ok = ok and self.adjudicator is None
                ok = ok and self.adjudicated_grade is None

        if not ok:
            raise ValueError(f"fields do not match resolution_status '{status}'")
        if not self.adjudicated_grade and self.evidence_group is not None:
            raise ValueError("a grade 0 or unresolved judgment has no evidence_group")
        return self


class PrimaryScoring(Record):
    status: Literal["included", "excluded"]
    reasons: list[Reason]
    unresolved_passage_ids: list[Text]
    missing_paper_ids: list[Text]
    ungrouped_passage_ids: list[Text]


class LabeledQuestion(FrozenQuestion):
    positive_paper_ids: list[Text]
    primary_scoring: PrimaryScoring
    grouping_status: Literal["joint", "third_reviewer", "unresolved"]
    judgments: list[Judgment]


class LabelSet(Record):
    benchmark_version: Text
    corpus_version: Text
    corpus_hash: Sha256
    question_set_version: Text
    annotation_version: Text
    label_version: Text
    split: Split
    questions: list[LabeledQuestion]


# ----- hashes -----------------------------------------------------------------


class HashEntry(Record):
    sha256: Sha256
    version: Text


class HashRecord(Record):
    """private_hashes.json: file path (relative) to hash and version."""

    files: dict[Text, HashEntry]
