"""Reading benchmark files, hashing them and reporting problems clearly."""

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import TypeVar

from pydantic import ValidationError

from benchmark.schema import HashEntry, HashRecord, Record

REPO_ROOT = Path(__file__).resolve().parents[2]
# The only place inside the repository where private files may live (git-ignored).
PRIVATE_DIR = REPO_ROOT / "data" / "processed"

RecordT = TypeVar("RecordT", bound=Record)


class DatasetError(Exception):
    """One or more problems with benchmark files. `problems` lists them all."""

    def __init__(self, problems: Iterable[str]):
        self.problems = list(problems)
        super().__init__(
            f"{len(self.problems)} benchmark dataset problem(s):\n- "
            + "\n- ".join(self.problems)
        )


def raise_if(problems: list[str]) -> None:
    if problems:
        raise DatasetError(problems)


def require_private(path: Path) -> None:
    """Refuse private files placed where Git could pick them up."""
    resolved = Path(path).resolve()

    if resolved.is_relative_to(REPO_ROOT) and not resolved.is_relative_to(PRIVATE_DIR):
        raise DatasetError(
            [f"{resolved} holds private benchmark data and must be under {PRIVATE_DIR}"]
        )


def read_bytes(path: Path) -> bytes:
    try:
        return Path(path).read_bytes()
    except OSError as exc:
        raise DatasetError([f"{path}: cannot be read ({exc.strerror})"]) from exc


def _reject_repeated_keys(pairs: list[tuple[str, object]]) -> dict:
    result = {}

    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value

    return result


def _parse(model: type[RecordT], raw: str, where: str) -> RecordT:
    try:
        # json.loads alone would silently keep the last of two equal keys.
        json.loads(raw, object_pairs_hook=_reject_repeated_keys)
        return model.model_validate_json(raw)
    except ValidationError as exc:
        # Messages name fields only, never values: values can be private.
        raise DatasetError(
            f"{where}: {'.'.join(map(str, e['loc'])) or 'record'}: {e['msg']}"
            for e in exc.errors(include_input=False, include_url=False)
        ) from None
    except ValueError as exc:
        raise DatasetError([f"{where}: invalid JSON ({exc})"]) from None


def load_json(path: Path, model: type[RecordT]) -> RecordT:
    return _parse(model, read_bytes(path).decode("utf-8"), str(path))


def jsonl_lines(path: Path) -> list[str]:
    # Split on "\n" only: passage text may contain other Unicode line breaks.
    return [
        line for line in read_bytes(path).decode("utf-8").split("\n") if line.strip()
    ]


def load_jsonl(path: Path, model: type[RecordT]) -> list[RecordT]:
    return [
        _parse(model, line, f"{path}:{number}")
        for number, line in enumerate(jsonl_lines(path), start=1)
    ]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(read_bytes(path)).hexdigest()


def corpus_hash(metadata_lines: Iterable[str]) -> str:
    """SHA-256 of passages.metadata.jsonl with its lines sorted by passage_id.

    Each line is hashed exactly as written, followed by "\\n".
    """
    ordered = sorted(metadata_lines, key=lambda line: json.loads(line)["passage_id"])
    return hashlib.sha256("".join(f"{x}\n" for x in ordered).encode("utf-8")).hexdigest()


def record_hashes(root: Path, versions: dict[str, str]) -> HashRecord:
    """Hash files under root. `versions` maps relative path to artifact version."""
    return HashRecord(
        files={
            name: HashEntry(sha256=sha256_file(Path(root) / name), version=version)
            for name, version in sorted(versions.items())
        }
    )


def verify_hashes(record_path: Path, root: Path, required: Iterable[str] = ()) -> None:
    """Stop if a recorded file is missing or changed, or a required one unrecorded."""
    record = load_json(record_path, HashRecord)
    problems = [
        f"{name}: has no recorded hash"
        for name in sorted(set(required) - set(record.files))
    ]

    for name, entry in record.files.items():
        path = Path(root) / name

        if not path.is_file():
            problems.append(f"{name}: recorded file is missing")
        elif sha256_file(path) != entry.sha256:
            problems.append(
                f"{name}: changed since version {entry.version} was recorded"
            )

    raise_if(problems)
