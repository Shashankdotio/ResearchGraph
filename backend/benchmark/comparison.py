"""Paired comparison of two systems, as in the design's "Uncertainty" section.

The unit of resampling and of swapping is the target-paper cluster, never the
single question. Nothing here declares a result significant.
"""

import math
import random
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from benchmark.evaluation import EvaluationResult
from benchmark.integrity import DatasetError, raise_if
from benchmark.metrics import METRIC_NAMES

PRIMARY_METRIC = "recall_at_10"
CONFIDENCE = 0.95
RESAMPLES = 10_000
# Up to this many clusters every swap pattern is enumerated.
EXACT_CLUSTER_LIMIT = 16
TOLERANCE = 1e-12


@dataclass(frozen=True)
class PrimaryComparison:
    """A comparison declared before the test run."""

    system_a: str
    system_b: str
    profile: str = "standard"


def _quantile(values: Sequence[float], q: float) -> float:
    """Linear interpolation between order statistics of sorted values."""
    position = q * (len(values) - 1)
    low = math.floor(position)
    high = min(low + 1, len(values) - 1)
    return values[low] + (position - low) * (values[high] - values[low])


def cluster_bootstrap_interval(
    clusters: Sequence[Sequence[float]], *, seed: int, resamples: int = RESAMPLES
) -> tuple[float, float] | None:
    """Percentile interval for the mean paired difference per question.

    Each inner sequence holds one cluster's per-question differences. Whole
    clusters are drawn with replacement. One cluster gives no interval.
    """
    if resamples < 1:
        raise ValueError("resamples must be at least 1")
    if len(clusters) < 2:
        return None

    totals = [(math.fsum(c), len(c)) for c in clusters]
    rng = random.Random(seed)
    means = []

    for _ in range(resamples):
        draw = rng.choices(totals, k=len(totals))
        means.append(math.fsum(t for t, _ in draw) / sum(n for _, n in draw))

    means.sort()
    tail = (1 - CONFIDENCE) / 2
    return _quantile(means, tail), _quantile(means, 1 - tail)


def cluster_randomization_test(
    clusters: Sequence[Sequence[float]], *, seed: int, samples: int = RESAMPLES
) -> tuple[float, str]:
    """Two-sided p-value for swapping the two systems over whole clusters.

    Swapping a cluster flips the sign of all its differences. Returns the
    p-value and "exact" or "monte_carlo".
    """
    if not clusters or samples < 1:
        raise ValueError("at least one cluster and one sample are required")

    totals = [math.fsum(c) for c in clusters]
    observed = abs(math.fsum(totals)) - TOLERANCE

    def extreme(bits: int) -> bool:
        swapped = (-t if bits >> i & 1 else t for i, t in enumerate(totals))
        return abs(math.fsum(swapped)) >= observed

    k = len(totals)

    if k <= EXACT_CLUSTER_LIMIT:
        return sum(extreme(bits) for bits in range(2**k)) / 2**k, "exact"

    rng = random.Random(seed)
    count = sum(extreme(rng.getrandbits(k)) for _ in range(samples))
    return (count + 1) / (samples + 1), "monte_carlo"


@dataclass(frozen=True)
class Comparison:
    system_a: str
    system_b: str
    profile: str
    split: str
    metric: str
    differences: dict[str, float]  # question_id to a minus b
    mean_difference: float | None
    interval: tuple[float, float] | None
    confidence: float
    p_value: float | None
    test_method: str | None
    declared_primary: bool
    cluster_count: int
    cluster_sizes: tuple[int, ...]
    reporting_tier: str | None
    seed: int
    resamples: int
    caveats: tuple[str, ...]

    def to_dict(self) -> dict:
        return asdict(self)


def compare(
    a: EvaluationResult,
    b: EvaluationResult,
    *,
    metric: str = PRIMARY_METRIC,
    declared: Sequence[PrimaryComparison] = (),
    seed: int = 0,
    resamples: int = RESAMPLES,
) -> Comparison:
    """Compare a with b on one metric over the same eligible questions."""
    if metric not in METRIC_NAMES:
        raise DatasetError([f"unknown metric: {metric}"])

    problems = [
        f"the two results differ on {field}"
        for field in (
            "split", "profile", "benchmark_version", "corpus_version",
            "corpus_hash", "question_set_version", "annotation_version",
            "label_version", "metrics_version", "clusters",
        )
        if getattr(a, field) != getattr(b, field)
    ]
    values_a = {q.question_id: q.metrics[metric] for q in a.eligible}
    values_b = {q.question_id: q.metrics[metric] for q in b.eligible}
    if values_a.keys() != values_b.keys():
        problems.append("the two results score different questions")
    raise_if(problems)

    differences = {i: values_a[i] - values_b[i] for i in values_a}
    clusters = [[differences[i] for i in c] for c in a.clusters]
    is_declared = any(
        {d.system_a, d.system_b} == {a.system, b.system} and d.profile == a.profile
        for d in declared
    )
    tier = a.reporting_tier
    interval = p_value = method = None
    caveats = []

    if tier == "no_primary_comparison":
        caveats.append(
            "Fewer than 10 eligible test questions: descriptive differences only."
        )
    elif clusters:
        interval = cluster_bootstrap_interval(clusters, seed=seed, resamples=resamples)
        if interval is None:
            caveats.append("One cluster only: no interval can be estimated.")

    if a.split == "dev":
        caveats.append("Development split: descriptive, not evidence of a difference.")
    elif tier == "exploratory":
        caveats.append("Below the primary tier: exploratory.")
    if len(clusters) < 10:
        caveats.append("Few clusters: the interval is itself unreliable.")
    if a.status_reasons or b.status_reasons:
        caveats.append("At least one result has status exploratory.")

    unjudged = any(q.unjudged_passage_ids for r in (a, b) for q in r.eligible)

    if metric != PRIMARY_METRIC or not is_declared:
        caveats.append(
            "No randomization test: it is for declared primary comparisons "
            f"on {PRIMARY_METRIC}."
        )
    elif a.split != "test" or tier != "primary" or unjudged:
        caveats.append(
            "No randomization test: it needs the test split, the primary tier "
            "and fully judged rankings."
        )
    else:
        p_value, method = cluster_randomization_test(
            clusters, seed=seed, samples=resamples
        )

    caveats.append("Small differences should not be treated as established.")

    return Comparison(
        system_a=a.system,
        system_b=b.system,
        profile=a.profile,
        split=a.split,
        metric=metric,
        differences=differences,
        mean_difference=(
            math.fsum(differences.values()) / len(differences) if differences else None
        ),
        interval=interval,
        confidence=CONFIDENCE,
        p_value=p_value,
        test_method=method,
        declared_primary=is_declared,
        cluster_count=len(clusters),
        cluster_sizes=tuple(len(c) for c in clusters),
        reporting_tier=tier,
        seed=seed,
        resamples=resamples,
        caveats=tuple(caveats),
    )
