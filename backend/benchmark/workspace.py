"""The private data directory: layout, hash record and whole-dataset validation.

Layout follows the design. Public files (manifest.json,
passages.metadata.jsonl, private_hashes.json) are in
backend/evaluation/benchmark/corpus/v1/. Everything below is private:

    data/processed/benchmark/v1/
        passages.text.jsonl
        dev/   questions.json, labels.<v>.json, adjudication.<v>.json, pools/
        test/  the same
        annotations/  <split>.<v>.<annotator>[.notes].jsonl, sheets/
        runs/
"""

import json
import os
import re
import uuid
from pathlib import Path

from benchmark.integrity import (
    DatasetError,
    load_json,
    load_jsonl,
    raise_if,
    record_hashes,
    require_private,
    sha256_file,
)
from benchmark.loader import (
    Corpus,
    check_public_questions,
    check_split_separation,
    load_corpus,
    load_labels,
    load_questions,
)
from benchmark.schema import HashRecord, OriginalAnnotation

SPLITS = ("dev", "test")
NAME = re.compile(r"[A-Za-z0-9_-]+")
DIRECTORIES = (
    "dev/pools", "test/pools", "annotations/sheets", "runs/dev", "runs/test",
)


def init(private_dir: Path) -> list[Path]:
    """Create any missing directories. Touches nothing that exists."""
    require_private(private_dir)
    made = []

    for name in DIRECTORIES:
        path = Path(private_dir) / name
        if not path.is_dir():
            path.mkdir(parents=True)
            made.append(path)

    return made


def safe_name(value: str, what: str) -> str:
    """For values that become part of a file name."""
    if not NAME.fullmatch(value):
        raise DatasetError([f"{what} may hold only letters, digits, - and _"])
    return value


def write_new(path: Path, text: str) -> Path:
    """Create a private file. An existing file is never replaced."""
    path = Path(path)
    require_private(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    try:
        with open(path, "x", encoding="utf-8") as handle:
            handle.write(text)
    except FileExistsError:
        raise DatasetError([f"{path} already exists and is never overwritten"]) from None

    return path


def dump(value) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def read_json(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DatasetError([f"{path}: cannot be read as JSON"]) from exc


def original_files(private_dir: Path, split: str) -> list[Path]:
    return sorted(
        p for p in (Path(private_dir) / "annotations").glob(f"{split}.*.jsonl")
        if not p.name.endswith(".notes.jsonl")
    )


# ----- hash record ------------------------------------------------------------


def add_hashes(
    record_path: Path, private_dir: Path, files: list[Path], version: str
) -> list[str]:
    """Record new private files. An entry, once written, never changes."""
    root = Path(private_dir).resolve()
    record_path = Path(record_path)
    known = load_json(record_path, HashRecord).files if record_path.is_file() else {}
    names, problems = [], []

    for path in files:
        resolved = Path(path).resolve()
        if not resolved.is_relative_to(root):
            problems.append(f"{path}: not under {root}")
            continue
        names.append(resolved.relative_to(root).as_posix())

    raise_if(problems)
    new = record_hashes(root, {n: version for n in names}).files
    problems += [
        f"{name}: changed since version {known[name].version} was recorded"
        for name, entry in new.items()
        if name in known and known[name].sha256 != entry.sha256
    ]
    raise_if(problems)

    merged = {**new, **known}
    record_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = record_path.with_name(f".{record_path.name}.{uuid.uuid4().hex}")
    temporary.write_text(
        dump(HashRecord(files=dict(sorted(merged.items()))).model_dump()),
        encoding="utf-8",
    )
    os.replace(temporary, record_path)
    return sorted(set(new) - set(known))


# ----- validation -------------------------------------------------------------


def check_offsets(corpus: Corpus) -> None:
    """Text is page_text[start:end].strip(), at most max_chars wide."""
    limit = corpus.manifest.extraction.max_chars
    problems = []

    for p in corpus.passages.values():
        width = p.char_end - p.char_start
        if width > limit:
            problems.append(f"{p.passage_id}: wider than max_chars")
        if len(p.text) > width:
            problems.append(f"{p.passage_id}: text is longer than its offsets")

    raise_if(problems)


def _check_originals(path: Path, split: str, corpus, questions, seen: set) -> None:
    rows = load_jsonl(path, OriginalAnnotation)
    versions = {q.question_id: q.question_version for q in questions.questions}
    problems = []

    if len({r.annotator for r in rows}) > 1:
        problems.append(f"{path}: holds more than one annotator")

    for row in rows:
        where = f"{path.name}: {row.question_id} {row.passage_id}"
        key = (row.question_id, row.question_version, row.passage_id, row.annotator)

        if row.split != split:
            problems.append(f"{where}: wrong split")
        if versions.get(row.question_id) != row.question_version:
            problems.append(f"{where}: unknown question or question version")
        if row.passage_id not in corpus.passages:
            problems.append(f"{where}: unknown passage_id")
        if key in seen:
            problems.append(f"{where}: graded twice")
        seen.add(key)

    raise_if(problems)


def validate(
    public_dir: Path, private_dir: Path, *, allow_test: bool = False
) -> tuple[list[str], list[str]]:
    """Check everything present. Returns (problems, what was checked).

    Test files are not opened without allow_test.
    """
    private = Path(private_dir)
    problems, checked = [], []

    def attempt(label, action):
        try:
            result = action()
        except DatasetError as exc:
            problems.extend(f"{label}: {p}" for p in exc.problems)
            return None
        checked.append(label)
        return result

    corpus = attempt("corpus", lambda: load_corpus(public_dir, private))
    if corpus is None:
        return problems, checked
    attempt("offsets", lambda: check_offsets(corpus))

    splits = SPLITS if allow_test else ("dev",)
    questions = {}

    for split in splits:
        path = private / split / "questions.json"
        if not path.is_file():
            continue
        loaded = attempt(f"{split} questions", lambda: load_questions(
            path, corpus, split, allow_test=allow_test
        ))
        if loaded is None:
            continue
        questions[split] = loaded

        seen: set = set()
        for annotations in original_files(private, split):
            attempt(annotations.name, lambda: _check_originals(
                annotations, split, corpus, loaded, seen
            ))

        for labels in sorted((private / split).glob("labels.*.json")):
            if labels.name.endswith(".sources.json"):
                continue
            attempt(f"{split} {labels.name}", lambda: load_labels(
                labels, corpus, loaded, label_sources(private, labels),
                allow_test=allow_test,
            ))

    if len(questions) == 2:
        attempt("split separation", lambda: check_split_separation(
            questions["dev"], questions["test"]
        ))

    public_questions = (
        Path(public_dir).parents[1] / "questions" / "v1" / "dev.questions.json"
    )
    if "dev" in questions and public_questions.is_file():
        attempt("public dev questions", lambda: check_public_questions(
            public_questions, questions["dev"], corpus
        ))

    return problems, checked


def label_sources(private_dir: Path, labels_path: Path) -> list[Path]:
    """The original annotation files a label file was built from, unchanged."""
    sidecar = labels_path.with_name(labels_path.stem + ".sources.json")
    files = read_json(sidecar)["annotations"]
    paths = [Path(private_dir) / name for name in sorted(files)]
    raise_if([
        f"{p.name}: changed since the labels were built"
        for p in paths
        if not p.is_file()
        or sha256_file(p) != files[p.relative_to(private_dir).as_posix()]
    ])
    return paths
