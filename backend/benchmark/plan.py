"""The frozen test plan: what may run on the test split.

The design requires every configuration to be committed before any test query,
primary comparisons to be declared in advance, and bm25_bge_splade to run only
if declared before the test run. The plan holds names only, so it is committed.

A test run cannot be repeated cleanly, and a plan changed after test output marks
later runs exploratory. So an incomplete plan is refused when it is loaded,
before any test query.
"""

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from app.services import embeddings, reranking, sparse_search
from benchmark.comparison import PrimaryComparison
from benchmark.evaluation import PROFILES, REQUIRED_SYSTEMS, SYSTEMS
from benchmark.integrity import REPO_ROOT, DatasetError, load_json, raise_if, sha256_file
from benchmark.schema import Record, Text

DEFAULT_PLAN = REPO_ROOT / "backend" / "evaluation" / "benchmark" / "test_plan.v1.json"
Profile = Literal["standard", "api_parity"]
# Loaded by the required systems.
REQUIRED_MODELS = (
    embeddings.MODEL_NAME, reranking.MODEL_NAME, sparse_search.MODEL_NAME,
)


class Comparison(Record):
    system_a: Text
    system_b: Text
    profile: Profile


class TestPlanFile(Record):
    __test__ = False  # not a pytest class

    benchmark_version: Text
    systems: list[Text]
    profiles: list[Profile]
    primary_comparisons: list[Comparison]
    # Every model a declared system loads, pinned to a revision.
    model_revisions: dict[Text, Text]


@dataclass(frozen=True)
class FrozenPlan:
    plan: TestPlanFile
    sha256: str

    def declared(self) -> list[PrimaryComparison]:
        """For comparison.compare(..., declared=...)."""
        return [
            PrimaryComparison(c.system_a, c.system_b, c.profile)
            for c in self.plan.primary_comparisons
        ]


def is_committed(path: Path) -> bool:
    """Tracked, and identical to HEAD."""
    def git(*args):
        return subprocess.run(
            ["git", "-C", str(REPO_ROOT), *args], capture_output=True
        ).returncode

    path = Path(path).resolve()
    if not path.is_relative_to(REPO_ROOT):
        return False

    name = str(path.relative_to(REPO_ROOT))
    return (
        git("cat-file", "-e", f"HEAD:{name}") == 0
        and git("diff", "--quiet", "HEAD", "--", name) == 0
    )


def load_test_plan(path: Path) -> FrozenPlan:
    if not Path(path).is_file():
        raise DatasetError([f"no test plan at {path}"])
    if not is_committed(path):
        raise DatasetError([f"{path}: the test plan must be committed and unchanged"])

    plan = load_json(path, TestPlanFile)
    problems = [f"unknown system: {s}" for s in plan.systems if s not in SYSTEMS]
    problems += [
        f"required system is not declared: {s}"
        for s in REQUIRED_SYSTEMS if s not in plan.systems
    ]
    problems += [
        f"required profile is not declared: {p}"
        for p in PROFILES if p not in plan.profiles
    ]
    problems += [
        f"model revision is not pinned: {m}"
        for m in REQUIRED_MODELS if m not in plan.model_revisions
    ]
    pinned = plan.model_revisions.get(sparse_search.MODEL_NAME)
    if pinned and pinned != sparse_search.MODEL_REVISION:
        problems.append(
            f"{sparse_search.MODEL_NAME}: pinned revision differs from the one "
            "the SPLADE retriever loads"
        )
    problems += [
        f"primary comparison uses an undeclared system or profile: "
        f"{c.system_a} vs {c.system_b} ({c.profile})"
        for c in plan.primary_comparisons
        if not {c.system_a, c.system_b} <= set(plan.systems)
        or c.profile not in plan.profiles
    ]
    raise_if(problems)
    return FrozenPlan(plan, sha256_file(path))
