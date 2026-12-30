"""Independent annotation, agreement, adjudication and label files.

    sheet      one blind copy of a pool per annotator
    submit     a filled sheet -> that annotator's original file, never edited
    freeze     hash both originals; kappa and disagreements, before discussion
    template   the joint adjudication file
    build      originals + adjudication -> a new label version

A blank grade is an error, never a 0. Grades in a label file always come from
the original files, not from the adjudication file.

An exploratory (partial) pool can be annotated only on request. Its label
version is prefixed "exploratory-" and its originals are kept apart, and no
label file, and so no score, can be built from them.
"""

import json
import os
import uuid
from collections.abc import Sequence
from pathlib import Path

from benchmark.agreement import linear_weighted_kappa
from benchmark.integrity import (
    DatasetError,
    load_jsonl,
    raise_if,
    sha256_file,
)
from benchmark.loader import (
    derive_primary_scoring,
    load_labels,
    positive_paper_ids,
)
from benchmark.pooling import is_exploratory
from benchmark.schema import (
    Judgment,
    LabeledQuestion,
    LabelSet,
    OriginalAnnotation,
    PrimaryScoring,
)
from benchmark.workspace import dump, read_json, safe_name, write_new

GUIDE = (
    "Set grade to 0 (not relevant), 1 (partially relevant: useful but incomplete "
    "or indirect) or 2 (the passage alone answers the question, or one complete "
    "required part of it). Judge only what the passage says. Explain every grade "
    "1 and any hard case in note. Do not open pool.json, run files or the other "
    "annotator's files."
)


EXPLORATORY = "exploratory"
EXPLORATORY_GUIDE = (
    "EXPLORATORY ANNOTATION of a partial pool. These grades are for trying the "
    "process only and can never become official labels. "
)


def _is_marked(label_version: str) -> bool:
    return label_version.startswith(f"{EXPLORATORY}-")


def make_sheet(
    pool_dir: Path, private_dir: Path, annotator: str, label_version: str,
    *, exploratory: bool = False,
) -> Path:
    safe_name(annotator, "annotator")
    safe_name(label_version, "label_version")
    pool = read_json(Path(pool_dir) / "pool.json")

    if sha256_file(Path(pool_dir) / "blind.json") != pool["blind_sha256"]:
        raise DatasetError(["blind.json changed after the pool was built"])
    if is_exploratory(pool) and not exploratory:
        raise DatasetError([
            "this pool is partial, so exploratory: it cannot produce official "
            "labels. Ask for an exploratory sheet explicitly (--exploratory)"
        ])
    if exploratory and not is_exploratory(pool):
        raise DatasetError(["this pool is not partial: make an ordinary sheet"])
    if not exploratory and _is_marked(label_version):
        raise DatasetError(["label versions starting exploratory- are reserved"])

    blind = read_json(Path(pool_dir) / "blind.json")

    for question in blind["questions"]:
        for passage in question["passages"]:
            passage.update(grade=None, note=None)

    name = f"{pool['split']}.{label_version}.{annotator}.json"
    if exploratory:
        name = f"{EXPLORATORY}.{name}"
        if not _is_marked(label_version):
            label_version = f"{EXPLORATORY}-{label_version}"

    return write_new(Path(private_dir) / "annotations" / "sheets" / name, dump({
        "instructions": (EXPLORATORY_GUIDE if exploratory else "") + GUIDE,
        "annotator": annotator,
        "label_version": label_version,
        **blind,
    }))


def submit(sheet_path: Path, private_dir: Path) -> Path:
    """Turn one filled sheet into that annotator's original annotation file."""
    private = Path(private_dir)
    sheet = read_json(sheet_path)
    split = safe_name(sheet["split"], "split")
    annotator = safe_name(sheet["annotator"], "annotator")
    label_version = safe_name(sheet["label_version"], "label_version")
    pool_dir = private / split / "pools" / safe_name(sheet["pool_id"], "pool_id")
    blind = read_json(pool_dir / "blind.json")
    pool = read_json(pool_dir / "pool.json")
    # pool.json decides, not the sheet, which the annotator edits.
    exploratory = is_exploratory(pool)

    if split != pool["split"]:
        raise DatasetError(["the sheet's split differs from the pool's"])
    if exploratory and not _is_marked(label_version):
        label_version = f"{EXPLORATORY}-{label_version}"
    elif not exploratory and _is_marked(label_version):
        raise DatasetError(["label versions starting exploratory- are reserved"])

    def shape(questions):
        return [
            (q["question_id"], q["question_version"], q["question"],
             [(p["passage_id"], p["text"]) for p in q["passages"]])
            for q in questions
        ]

    if shape(sheet["questions"]) != shape(blind["questions"]):
        raise DatasetError(
            ["the sheet's questions or passages differ from the pool: fill in "
             "grade and note only"]
        )

    rows, notes, problems = [], [], []

    for question in sheet["questions"]:
        qid = question["question_id"]
        for passage in question["passages"]:
            where = f"{qid} {passage['passage_id']}"
            grade, note = passage.get("grade"), passage.get("note")

            if grade is None:
                problems.append(f"{where}: no grade")
            elif type(grade) is not int or grade not in (0, 1, 2):
                problems.append(f"{where}: grade must be the integer 0, 1 or 2")
            elif grade == 1 and not str(note or "").strip():
                problems.append(f"{where}: a grade 1 needs a note")
            else:
                key = {"question_id": qid, "passage_id": passage["passage_id"]}
                rows.append(OriginalAnnotation(
                    annotator=annotator, split=split, label_version=label_version,
                    question_version=question["question_version"], grade=grade, **key,
                ).model_dump())
                if str(note or "").strip():
                    notes.append({"annotator": annotator, **key, "note": note})

    raise_if(problems)

    folder = private / "annotations"
    if exploratory:
        # Outside what original_files reads for agreement and labels.
        folder = folder / EXPLORATORY
    stem = folder / f"{split}.{label_version}.{annotator}"
    lines = lambda items: "".join(
        json.dumps(i, ensure_ascii=False) + "\n" for i in items
    )
    path = write_new(Path(f"{stem}.jsonl"), lines(rows))
    write_new(Path(f"{stem}.notes.jsonl"), lines(notes))
    return path


def _read_originals(files: Sequence[Path]) -> tuple[list[str], dict]:
    """(annotators, {(question_id, version, passage_id): {annotator: grade}})."""
    grades: dict = {}
    problems = []

    for path in files:
        rows = load_jsonl(path, OriginalAnnotation)
        if len({r.annotator for r in rows}) > 1:
            problems.append(f"{Path(path).name}: holds more than one annotator")
        for row in rows:
            key = (row.question_id, row.question_version, row.passage_id)
            entry = grades.setdefault(key, {})
            if row.annotator in entry:
                problems.append(f"{row.question_id} {row.passage_id}: graded twice "
                                f"by {row.annotator}")
            entry[row.annotator] = row.grade

    names = sorted({a for entry in grades.values() for a in entry})
    if len(names) != 2:
        problems.append("exactly two annotators are required")
    problems += [
        f"{qid} {passage_id}: graded by one annotator only"
        for (qid, _, passage_id), entry in grades.items()
        if len(entry) != 2
    ]
    raise_if(problems)
    return names, grades


def _require_official(private: Path, split: str, files: Sequence[Path]) -> None:
    """Refuse exploratory annotations, wherever their files have been put."""
    pooled = set()
    for path in (private / split / "pools").glob("*/pool.json"):
        pool = read_json(path)
        if not is_exploratory(pool):
            pooled.update(
                (q["question_id"], q["question_version"], p["passage_id"])
                for q in pool["questions"] for p in q["passages"]
            )

    problems = []
    for path in files:
        rows = load_jsonl(path, OriginalAnnotation)
        if Path(path).parent.name == EXPLORATORY or any(
            _is_marked(r.label_version) for r in rows
        ):
            problems.append(
                f"{Path(path).name}: exploratory annotations cannot become "
                "official labels"
            )
            continue
        problems += [
            f"{Path(path).name}: {r.question_id} {r.passage_id} is in no complete "
            "or supplementary pool"
            for r in rows
            if (r.question_id, r.question_version, r.passage_id) not in pooled
        ]
    raise_if(problems)


def freeze_agreement(
    files: Sequence[Path], private_dir: Path, split: str, label_version: str
) -> Path:
    """Hash the originals and record agreement before anything is discussed."""
    safe_name(label_version, "label_version")
    private = Path(private_dir).resolve()
    files = [Path(f).resolve() for f in files]

    if any(not f.name.startswith(f"{split}.") for f in files):
        raise DatasetError([f"every annotation file must belong to the {split} split"])

    _require_official(private, split, files)
    names, grades = _read_originals(files)
    table = [[0] * 3 for _ in range(3)]
    for entry in grades.values():
        table[entry[names[0]]][entry[names[1]]] += 1

    path = private / "annotations" / f"agreement.{split}.{label_version}.json"
    return write_new(path, dump({
        "split": split,
        "label_version": label_version,
        "files": {f.relative_to(private).as_posix(): sha256_file(f) for f in files},
        "annotators": names,
        "table": table,
        "judgments": len(grades),
        "linear_weighted_kappa": linear_weighted_kappa(table),
        "disagreements": [
            {"question_id": qid, "passage_id": passage_id, "grades": entry}
            for (qid, _, passage_id), entry in sorted(grades.items())
            if len(set(entry.values())) > 1
        ],
    }))


def _frozen_originals(private: Path, agreement_path: Path, split: str):
    agreement = read_json(agreement_path)

    if agreement["split"] != split:
        raise DatasetError(["the agreement record is for the other split"])

    files = [private / name for name in agreement["files"]]
    raise_if([
        f"{f.name}: changed since agreement was recorded"
        for f in files
        if not f.is_file()
        or sha256_file(f) != agreement["files"][f.relative_to(private).as_posix()]
    ])
    _require_official(private, split, files)
    return agreement, files, *_read_originals(files)


def adjudication_template(
    dataset, private_dir: Path, agreement_path: Path,
    *, previous: LabelSet | None = None,
) -> Path:
    """Agreed grades are filled in. Disagreements and groups are left blank."""
    private = Path(private_dir).resolve()
    split = dataset.questions.split
    agreement, _, names, grades = _frozen_originals(private, agreement_path, split)
    earlier = {
        q.question_id: q for q in (previous.questions if previous else [])
    }
    questions = []

    for question in sorted(dataset.questions.questions, key=lambda q: q.question_id):
        old = earlier.get(question.question_id)
        decided = {j.passage_id: j for j in (old.judgments if old else [])}
        judgments = []

        for (qid, _, passage_id), entry in sorted(grades.items()):
            if qid != question.question_id:
                continue
            agreed = entry[names[0]] == entry[names[1]]
            done = decided.get(passage_id)
            judgments.append({
                "passage_id": passage_id,
                "text": dataset.corpus.passages[passage_id].text,
                "grades": entry,
                "resolution_status": (
                    done.resolution_status if done else "agreed" if agreed else None
                ),
                "adjudicated_grade": (
                    done.adjudicated_grade if done
                    else entry[names[0]] if agreed else None
                ),
                "adjudicator": done.adjudicator if done else None,
                "disagreement_rationale": done.disagreement_rationale if done else None,
                "evidence_group": done.evidence_group if done else None,
            })

        questions.append({
            "question_id": question.question_id,
            "question": question.question,
            # joint, third_reviewer or unresolved: set by hand, never assumed.
            "grouping_status": old.grouping_status if old else None,
            "grouping_disagreement": None,
            "judgments": judgments,
        })

    name = f"adjudication.{agreement['label_version']}.json"
    return write_new(private / split / name, dump({
        "split": split,
        "label_version": agreement["label_version"],
        "agreement_file": Path(agreement_path).resolve().relative_to(private).as_posix(),
        "questions": questions,
    }))


def build_labels(
    dataset, private_dir: Path, adjudication_path: Path, annotation_version: str,
    *, allow_test: bool = False,
) -> Path:
    """Write a new label version, only if it passes every Stage 1 rule."""
    private = Path(private_dir).resolve()
    split = dataset.questions.split
    decisions = read_json(adjudication_path)
    label_version = safe_name(decisions["label_version"], "label_version")
    _, files, names, grades = _frozen_originals(
        private, private / decisions["agreement_file"], split
    )
    by_question = {q["question_id"]: q for q in decisions["questions"]}
    records, problems = [], []

    for frozen in dataset.questions.questions:
        qid = frozen.question_id
        entry = by_question.get(qid)
        expected = {k[2]: v for k, v in grades.items() if k[0] == qid}

        if entry is None:
            problems.append(f"{qid}: missing from the adjudication file")
            continue
        listed = [j["passage_id"] for j in entry["judgments"]]
        if sorted(listed) != sorted(expected):
            problems.append(f"{qid}: judgments differ from the original annotations")
            continue
        if entry["grouping_status"] not in ("joint", "third_reviewer", "unresolved"):
            problems.append(f"{qid}: grouping_status has not been set")
            continue

        judgments = []
        for row in entry["judgments"]:
            where = f"{qid} {row['passage_id']}"
            original = expected[row["passage_id"]]

            if row["grades"] != original:
                problems.append(f"{where}: grades differ from the original files")
            elif row["resolution_status"] is None:
                problems.append(f"{where}: disagreement not adjudicated")
            else:
                try:
                    judgments.append(Judgment.model_validate({
                        "passage_id": row["passage_id"],
                        "annotations": [
                            {"annotator": n, "grade": original[n]} for n in names
                        ],
                        **{
                            key: row[key] for key in (
                                "resolution_status", "adjudicated_grade",
                                "adjudicator", "disagreement_rationale",
                                "evidence_group",
                            )
                        },
                    }))
                except ValueError as exc:
                    detail = "; ".join(e["msg"] for e in exc.errors(
                        include_input=False, include_url=False
                    ))
                    problems.append(f"{where}: {detail}")

        if len(judgments) != len(entry["judgments"]):
            continue

        draft = LabeledQuestion(
            **frozen.model_dump(),
            positive_paper_ids=[],
            primary_scoring=PrimaryScoring(
                status="included", reasons=[], unresolved_passage_ids=[],
                missing_paper_ids=[], ungrouped_passage_ids=[],
            ),
            grouping_status=entry["grouping_status"],
            judgments=judgments,
        )
        records.append(draft.model_copy(update={
            "positive_paper_ids": positive_paper_ids(draft, dataset.corpus),
            "primary_scoring": derive_primary_scoring(draft, dataset.corpus),
        }))

    raise_if(problems)

    header = dataset.questions
    labels = LabelSet(
        benchmark_version=header.benchmark_version,
        corpus_version=header.corpus_version,
        corpus_hash=header.corpus_hash,
        question_set_version=header.question_set_version,
        annotation_version=annotation_version,
        label_version=label_version,
        split=split,
        questions=records,
    )
    final = private / split / f"labels.{label_version}.json"
    draft_path = write_new(
        final.with_name(f".draft.{uuid.uuid4().hex}.json"), dump(labels.model_dump())
    )

    try:
        load_labels(
            draft_path, dataset.corpus, dataset.questions, files, allow_test=allow_test
        )
        try:
            os.link(draft_path, final)  # fails if the version exists
        except FileExistsError:
            raise DatasetError(
                [f"{final} already exists and is never overwritten"]
            ) from None
    finally:
        draft_path.unlink()

    write_new(final.with_name(f"labels.{label_version}.sources.json"), dump({
        "annotations": {
            f.relative_to(private).as_posix(): sha256_file(f) for f in files
        },
        "adjudication_sha256": sha256_file(adjudication_path),
    }))
    return final
