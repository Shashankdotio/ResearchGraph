"""Linear weighted Cohen's kappa on the original independent grades."""

from dataclasses import dataclass

from benchmark.integrity import DatasetError
from benchmark.schema import LabelSet

GRADES = (0, 1, 2)


@dataclass(frozen=True)
class Agreement:
    annotators: tuple[str, str]
    # table[i][j]: first annotator gave i, second gave j.
    table: tuple[tuple[int, ...], ...]
    judgments: int
    # None when chance disagreement is zero, so kappa is undefined.
    linear_weighted_kappa: float | None


def linear_weighted_kappa(table) -> float | None:
    total = sum(map(sum, table))
    if total == 0:
        return None

    rows = [sum(row) for row in table]
    columns = [sum(column) for column in zip(*table)]
    observed = sum(abs(i - j) * table[i][j] for i in GRADES for j in GRADES)
    expected = sum(abs(i - j) * rows[i] * columns[j] for i in GRADES for j in GRADES)

    # The weight scale cancels, and integer arithmetic keeps this exact.
    return None if expected == 0 else 1 - observed * total / expected


def annotator_agreement(labels: LabelSet) -> Agreement:
    """Agreement for one split, before any adjudication."""
    judgments = [j for q in labels.questions for j in q.judgments]
    names = sorted({a.annotator for j in judgments for a in j.annotations})

    if len(names) != 2 or any(
        sorted(a.annotator for a in j.annotations) != names for j in judgments
    ):
        raise DatasetError(["every judgment must come from the same two annotators"])

    table = [[0] * 3 for _ in GRADES]
    for judgment in judgments:
        grades = {a.annotator: a.grade for a in judgment.annotations}
        table[grades[names[0]]][grades[names[1]]] += 1

    return Agreement(
        annotators=(names[0], names[1]),
        table=tuple(map(tuple, table)),
        judgments=len(judgments),
        linear_weighted_kappa=linear_weighted_kappa(table),
    )
