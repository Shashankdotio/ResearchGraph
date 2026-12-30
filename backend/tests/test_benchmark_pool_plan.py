"""A pool is complete only when every declared system and profile has its run."""

import pytest

from benchmark import plan, pooling, prepare, workspace
from benchmark.integrity import DatasetError

from test_benchmark_prepare import C, Bench, read

ALL = pooling.REQUIRED_SYSTEMS + ("bm25_bge_splade", "bm25_bge_splade+ce")


def frozen(systems, profiles=("standard",), sha="1" * 64, version="b1"):
    return plan.FrozenPlan(plan.TestPlanFile(
        benchmark_version=version, systems=list(systems), profiles=list(profiles),
        primary_comparisons=[], model_revisions={},
    ), sha)


@pytest.fixture
def bench(tmp_path):
    made = Bench(tmp_path)
    made.questions("test", [("t1", ["paper-c"])])
    return made


def runs(bench, systems, the_plan, profile="standard"):
    return [
        bench.run(s, [C[0]], profile, split="test", plan=the_plan) for s in systems
    ]


def pool(bench, run_dirs, split="test", **kwargs):
    return pooling.build_pool(
        bench.dataset(split), run_dirs, bench.private, **kwargs
    )


def pools(bench):
    return list((bench.private / "test" / "pools").iterdir())


def test_complete_declared_set(bench):
    the_plan = frozen(ALL)
    made = pool(bench, runs(bench, ALL, the_plan), plan=the_plan)
    record = read(made / "pool.json")

    assert record["complete"] and record["missing_systems"] == []
    assert record["test_plan_sha256"] == the_plan.sha256
    assert record["awaiting_supplementary"] == []


@pytest.mark.parametrize("absent", [
    "bm25", "splade", "bm25+ce", "splade+ce",
    "bm25_bge_splade", "bm25_bge_splade+ce",
])
def test_missing_declared_run_stops_the_pool(bench, absent):
    the_plan = frozen(ALL)
    given = runs(bench, [s for s in ALL if s != absent], the_plan)

    with pytest.raises(DatasetError) as caught:
        pool(bench, given, plan=the_plan)

    assert caught.value.problems == [f"no run for: {absent} (standard profile)"]
    assert pools(bench) == []


def test_optional_system_not_declared_is_not_required(bench):
    the_plan = frozen(pooling.REQUIRED_SYSTEMS)
    made = pool(bench, runs(bench, pooling.REQUIRED_SYSTEMS, the_plan), plan=the_plan)

    assert read(made / "pool.json")["complete"]


def test_a_narrow_plan_does_not_shrink_the_standard_pool(bench):
    the_plan = frozen(["bm25"])
    with pytest.raises(DatasetError, match="no run for: .*splade"):
        pool(bench, runs(bench, ["bm25"], the_plan), plan=the_plan)


def test_dropping_a_system_from_the_plan_does_not_drop_the_requirement(bench):
    given = runs(bench, pooling.REQUIRED_SYSTEMS, frozen(ALL))
    narrowed = frozen(pooling.REQUIRED_SYSTEMS, sha="2" * 64)

    with pytest.raises(DatasetError, match=r"no run for: bm25_bge_splade, "):
        pool(bench, given, plan=narrowed)


def test_partial_override_cannot_bypass_the_plan(bench):
    the_plan = frozen(ALL)
    with pytest.raises(DatasetError, match="allow_partial"):
        pool(bench, runs(bench, ["bm25"], the_plan), plan=the_plan,
             allow_partial=True)


def test_test_pool_needs_a_plan_for_this_version(bench):
    given = runs(bench, ["bm25"], frozen(ALL))

    with pytest.raises(DatasetError, match="needs the committed test plan"):
        pool(bench, given, allow_partial=True)
    with pytest.raises(DatasetError, match="another benchmark version"):
        pool(bench, given, plan=frozen(ALL, version="b2"))


def test_duplicate_runs_are_refused(bench):
    the_plan = frozen(ALL)
    given = runs(bench, ALL, the_plan)
    again = bench.run(
        "bm25", [C[0]], split="test", plan=the_plan, repeat_test_run=True
    )

    for extra in (again, given[0]):
        with pytest.raises(DatasetError, match="second run of bm25"):
            pool(bench, [*given, extra], plan=the_plan)


def test_wrong_split_is_refused_and_does_not_count(bench):
    the_plan = frozen(ALL)
    given = runs(bench, [s for s in ALL if s != "bge"], the_plan)
    from_dev = bench.run("bge", [C[0]])

    with pytest.raises(DatasetError) as caught:
        pool(bench, [*given, from_dev], plan=the_plan)

    text = " ".join(caught.value.problems)
    assert "another split" in text and "no run for: bge (standard profile)" in text


def test_wrong_profile_is_refused_and_does_not_count(bench):
    the_plan = frozen(ALL, ("standard", "api_parity"))
    given = runs(bench, [s for s in ALL if s != "bge"], the_plan)
    other = runs(bench, ["bge"], the_plan, "api_parity")

    with pytest.raises(DatasetError) as caught:
        pool(bench, [*given, *other], plan=the_plan)

    text = " ".join(caught.value.problems)
    assert "standard profile" in text and "no run for: bge (standard profile)" in text


def test_undeclared_profile_is_refused(bench):
    given = runs(bench, ["bm25"], frozen(ALL, ("standard", "api_parity")), "api_parity")

    with pytest.raises(DatasetError, match="not in the test plan"):
        pool(bench, given, plan=frozen(ALL))


def test_primary_pool_lists_the_profiles_still_to_be_pooled(bench):
    the_plan = frozen(ALL, ("standard", "api_parity"))
    made = pool(bench, runs(bench, ALL, the_plan), plan=the_plan)
    awaiting = read(made / "pool.json")["awaiting_supplementary"]

    assert awaiting == [{"system": s, "profile": "api_parity"} for s in sorted(ALL)]


def test_supplementary_round_needs_every_declared_system(bench):
    first = [bench.run(s, [C[0]]) for s in pooling.REQUIRED_SYSTEMS]
    files = [
        bench.annotate(pool(bench, first, "dev"), name, {})
        for name in ("one", "two")
    ]
    labels = bench.labels(bench.build(bench.adjudicate(files)))
    the_plan = frozen(["bm25", "bge"], ("standard", "api_parity"))
    one = bench.run("bm25", [C[1]], "api_parity")

    with pytest.raises(DatasetError, match=r"no run for: bge \(api_parity profile\)"):
        pool(bench, [one], "dev", plan=the_plan, supplementary_to=labels)

    both = [one, bench.run("bge", [C[1]], "api_parity")]
    assert pool(bench, both, "dev", plan=the_plan, supplementary_to=labels)


def test_command_will_not_pool_the_test_split_without_the_committed_plan(bench, capsys):
    workspace.init(bench.private)
    code = prepare.main([
        "pool", "--split", "test", "--allow-test", "--runs", "nowhere",
        "--public-dir", str(bench.public), "--private-dir", str(bench.private),
        "--hash-record", str(bench.record),
        "--test-plan", str(bench.private / "absent.json"),
    ])

    assert code == 2
    assert "no test plan" in capsys.readouterr().err
