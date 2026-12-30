"""Whether the planned benchmark evaluation is finished.

A pool, a run or a score speaks for one system and one profile. The design runs
every frozen system under both profiles, so the benchmark is complete only when
each planned (system, profile) pair has a finished score against the same label
version: fully judged, with no problem in the run. A small test set can finish
and still be below the primary reporting tier; the tier is reported beside it. A complete standard pool does not make it so. Only the test split
counts: development scores are always exploratory.
"""

from pathlib import Path

from benchmark.integrity import DatasetError, require_private
from benchmark.plan import FrozenPlan
from benchmark.pooling import REQUIRED_SYSTEMS
from benchmark.schema import LabelSet
from benchmark.workspace import read_json

# The one caveat that describes the test set rather than an unfinished evaluation.
_TIER = "reporting tier is "

# Both are planned by the design, whatever a plan file lists.
PROFILES = ("standard", "api_parity")


def benchmark_status(
    private_dir: Path, labels: LabelSet, plan: FrozenPlan | None
) -> dict:
    """Outstanding test evaluations per profile, against one label version.

    Without a test plan there is no declared set, so nothing is complete.
    """
    if labels.split != "test":
        raise DatasetError(["the benchmark is completed on the test split only"])
    runs_dir = Path(private_dir) / "runs" / labels.split
    require_private(runs_dir)
    declared = set() if plan is None else set(plan.plan.systems)
    scored, tiers = set(), set()

    for path in runs_dir.glob("*/run.json"):
        record = read_json(path)
        if record["benchmark_version"] != labels.benchmark_version:
            continue
        declared |= set((record.get("test_plan") or {}).get("systems", []))

        for result in path.parent.glob("scores/*/results.json"):
            report = read_json(result)
            if (
                report["label_version"], report["corpus_hash"],
                report["question_set_version"],
            ) == (
                labels.label_version, labels.corpus_hash,
                labels.question_set_version,
            ) and all(r.startswith(_TIER) for r in report["status_reasons"]):
                scored.add((report["system"], report["profile"]))
                tiers.add(report["scoring"]["reporting_tier"])

    profiles = {}
    planned = sorted(set(PROFILES) | set(plan.plan.profiles if plan else []))

    for profile in planned:
        systems = set(declared)
        if profile == "standard":
            systems |= set(REQUIRED_SYSTEMS)
        outstanding = sorted(s for s in systems if (s, profile) not in scored)
        profiles[profile] = {
            "complete": plan is not None and not outstanding,
            "outstanding": outstanding,
        }

    return {
        "split": labels.split,
        "label_version": labels.label_version,
        "test_plan_sha256": None if plan is None else plan.sha256,
        "profiles": profiles,
        "reporting_tiers": sorted(tiers),
        "benchmark_complete": all(p["complete"] for p in profiles.values()),
        "note": None if plan is not None else (
            "no test plan: the planned systems are undeclared"
        ),
    }
