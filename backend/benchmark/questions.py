"""Draft questions: the step before a question set can be frozen.

A draft has no confirmed writer, reviewer or corpus hash, so it cannot be a
FrozenQuestion. Drafts hold required papers and therefore stay private.
"""

import re
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from pydantic import model_validator

from benchmark.integrity import load_json, require_private
from benchmark.schema import QuestionType, Record, Split, Text

# CORPUS_SELECTION.md: provisionally approved. None is finally approved.
PAPERS = frozenset(
    "A1 A5 B1 B2 B3 B4 B5 C1 C2 C3 C5 D1 D2 D3 D4 D5".split()
)
# A question on one of these asks what the authors reported.
BACKGROUND = frozenset({"B3", "C3", "D4", "D5"})

DEV_DISTRIBUTION = {
    "factual": 5, "method": 5, "result": 4, "comparison": 4, "mismatch": 2,
}
# The test split needs 10 target-paper clusters, so at least 10 papers.
MIN_TEST_PAPERS = 10
# Shared run of words that counts as copied wording.
COPIED_WORDS = 6


class SourceNote(Record):
    """Where the writer found the material. Not a relevance judgment."""

    paper_id: Text
    location: Text
    evidence_note: Text | None = None


class DraftQuestion(Record):
    question_id: Text
    question_version: Text
    question_type: QuestionType
    question: str
    required_paper_ids: list[Text]
    source_notes: list[SourceNote]
    cautions: list[Text]
    source_material_needed: Text | None
    question_writer: Text | None
    question_reviewer: Text | None

    @model_validator(mode="after")
    def check(self) -> "DraftQuestion":
        required = set(self.required_paper_ids)
        noted = {n.paper_id for n in self.source_notes}

        if len(required) != len(self.required_paper_ids):
            raise ValueError("required_paper_ids contains duplicates")
        if required - PAPERS:
            raise ValueError("a required paper is not in the approved list")
        if not self.question.strip():
            if self.source_material_needed is None:
                raise ValueError("a blank question must name the material needed")
            return self
        if not required:
            raise ValueError("a drafted question needs required_paper_ids")
        if noted != required:
            raise ValueError("source_notes must cover exactly the required papers")
        if self.question_type == "comparison" and len(required) < 2:
            raise ValueError("a comparison needs at least two required papers")
        if self.question_type == "factual" and len(required) != 1:
            raise ValueError("a factual question has one required paper")
        if self.question_writer and self.question_writer == self.question_reviewer:
            raise ValueError("question_writer and question_reviewer must differ")
        return self


class DraftSet(Record):
    split: Split
    status: Literal["draft"]
    questions: list[DraftQuestion]


def load_drafts(path: Path) -> DraftSet:
    require_private(path)
    return load_json(path, DraftSet)


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _runs(words: list[str]) -> set[tuple[str, ...]]:
    return {
        tuple(words[i:i + COPIED_WORDS])
        for i in range(len(words) - COPIED_WORDS + 1)
    }


def read_sources(directory: Path) -> dict[str, str]:
    """<paper_id>.txt files, for the copied-wording check."""
    found = {}
    for paper_id in sorted(PAPERS):
        path = Path(directory) / f"{paper_id}.txt"
        if path.is_file():
            found[paper_id] = path.read_text(encoding="utf-8", errors="replace")
    return found


def check_drafts(
    drafts: DraftSet, sources: Mapping[str, str] | None = None
) -> list[str]:
    """Problems across the set. Messages name ids, never wording."""
    questions = drafts.questions
    filled = [q for q in questions if q.question.strip()]
    problems = []

    for label, values in (
        ("question_id", [q.question_id for q in questions]),
        ("wording", [" ".join(_words(q.question)) for q in filled]),
    ):
        repeated = sum(n - 1 for n in Counter(values).values())
        if repeated:
            problems.append(f"{repeated} repeated {label}")

    if drafts.split == "dev":
        counts = Counter(q.question_type for q in questions)
        for kind, wanted in DEV_DISTRIBUTION.items():
            if counts[kind] != wanted:
                problems.append(f"{kind}: {counts[kind]} slots, wanted {wanted}")

        used = {p for q in questions for p in q.required_paper_ids}
        if len(PAPERS - used) < MIN_TEST_PAPERS:
            problems.append(
                f"dev uses {len(used)} papers, leaving {len(PAPERS - used)} "
                f"for test; at least {MIN_TEST_PAPERS} are needed"
            )

    if sources is not None:
        runs = {p: _runs(_words(text)) for p, text in sources.items()}
        for q in filled:
            mine = _runs(_words(q.question))
            problems += [
                f"{q.question_id}: copies wording from {paper_id}"
                for paper_id, theirs in runs.items() if mine & theirs
            ]
            problems += [
                f"{q.question_id}: no source text for {paper_id}"
                for paper_id in q.required_paper_ids if paper_id not in sources
            ]

    return problems
