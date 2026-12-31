"""Per-question metrics, as defined in the benchmark design's "Metrics" section.

Inputs are an already ordered ranking of passage IDs and one question's judged
passages. Eligibility, aggregation and tie-breaking live in evaluation.py.

A group counts once, at the rank of its first retrieved member. Later members
score zero but keep their rank positions. Recall, DCG, ideal DCG and paper
coverage use the group grade, which is the highest member grade.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

METRICS_VERSION = "1"

METRIC_NAMES = (
    "recall_at_10",
    "recall_at_20",
    "ndcg_at_10",
    "mrr_at_10",
    "recall_at_10_grade2",
    "judged_at_10",
    "distinct_papers_at_10",
    "paper_coverage_at_10",
    "all_papers_found_at_10",
)


@dataclass(frozen=True)
class Judged:
    grade: int
    group: str | None


def relevant_groups(judged: Mapping[str, Judged]) -> dict[str, int]:
    """Group name to group grade, for groups with grade 1 or 2."""
    groups: dict[str, int] = {}

    for passage_id, item in judged.items():
        if not item.grade:
            continue
        if item.group is None:
            raise ValueError(f"positive judgment without evidence_group: {passage_id}")
        groups[item.group] = max(item.grade, groups.get(item.group, 0))

    return groups


def _first_ranks(
    ranking: Sequence[str], judged: Mapping[str, Judged], groups: Mapping[str, int]
) -> dict[str, int]:
    """Rank (from 1) of the first retrieved member of each relevant group."""
    ranks: dict[str, int] = {}

    for rank, passage_id in enumerate(ranking, 1):
        item = judged.get(passage_id)
        if item is not None and item.group in groups:
            ranks.setdefault(item.group, rank)

    return ranks


def _dcg(gains_at_ranks) -> float:
    return math.fsum((2**grade - 1) / math.log2(rank + 1) for rank, grade in gains_at_ranks)


def score_question(
    ranking: Sequence[str],
    judged: Mapping[str, Judged],
    paper_of: Mapping[str, str],
    required_paper_ids: Sequence[str],
) -> dict[str, float]:
    """All metrics for one eligible question."""
    if len(set(ranking)) != len(ranking):
        raise ValueError("a passage appears twice in the ranking")

    groups = relevant_groups(judged)
    strict = {name for name, grade in groups.items() if grade == 2}

    if not strict:
        raise ValueError("an eligible question needs at least one grade-2 group")
    if not required_paper_ids:
        raise ValueError("required_paper_ids is empty")

    ranks = _first_ranks(ranking, judged, groups)
    top10 = list(ranking[:10])
    found10 = {name for name, rank in ranks.items() if rank <= 10}

    ideal = sorted(groups.values(), reverse=True)[:10]
    dcg = _dcg((ranks[name], groups[name]) for name in found10)
    idcg = _dcg(enumerate(ideal, 1))

    reciprocal_rank = next(
        (
            1 / rank
            for rank, passage_id in enumerate(top10, 1)
            if passage_id in judged and judged[passage_id].grade >= 1
        ),
        0.0,
    )

    covered = {paper_of[p] for p in top10 if p in judged and judged[p].group in strict}
    required = set(required_paper_ids)

    return {
        "recall_at_10": len(found10) / len(groups),
        "recall_at_20": sum(rank <= 20 for rank in ranks.values()) / len(groups),
        "ndcg_at_10": dcg / idcg,
        "mrr_at_10": float(reciprocal_rank),
        "recall_at_10_grade2": len(found10 & strict) / len(strict),
        # Share of what was returned; nothing returned means nothing unjudged.
        "judged_at_10": (
            sum(p in judged for p in top10) / len(top10) if top10 else 1.0
        ),
        "distinct_papers_at_10": float(len({paper_of[p] for p in top10})),
        "paper_coverage_at_10": len(required & covered) / len(required),
        "all_papers_found_at_10": float(required <= covered),
    }
