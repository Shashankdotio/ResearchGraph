"""Partial pools stay exploratory; one profile never completes the benchmark."""

import shutil
from dataclasses import replace

import pytest

from benchmark import annotation, completion, pooling, prepare, runner, workspace
from benchmark.integrity import DatasetError
from benchmark.loader import load_labels

from test_benchmark_pool_plan import frozen
from test_benchmark_prepare import A, B, C, Bench, read, write


@pytest.fixture
def bench(tmp_path):
    return Bench(tmp_path)


def partial_pool(bench):
    return bench.pool(bench.run("bm25", [A[0], A[1]]))


def fill(sheet_path):
    sheet = read(sheet_path)
    for question in sheet["questions"]:
        for passage in question["passages"]:
            passage["grade"] = 2
    write(sheet_path, sheet)


def exploratory_files(bench, pool):
    files = []
    for name in ("one", "two"):
        sheet = annotation.make_sheet(
            pool, bench.private, name, "v1", exploratory=True
        )
        fill(sheet)
        files.append(annotation.submit(sheet, bench.private))
    return files


def test_pools_record_whether_they_are_exploratory(bench):
    partial = read(partial_pool(bench) / "pool.json")
    complete = read(bench.standard_pool() / "pool.json")

    assert partial["exploratory"] and not partial["complete"]
    assert complete["complete"] and not complete["exploratory"]
    assert complete["profiles_pooled"] == ["standard"]
    assert complete["benchmark_complete"] is False


def test_a_partial_pool_needs_the_explicit_flag(bench):
    pool = partial_pool(bench)

    with pytest.raises(DatasetError, match="--exploratory"):
        annotation.make_sheet(pool, bench.private, "one", "v1")
    assert list((bench.private / "annotations").rglob("*.json")) == []


def test_the_flag_is_refused_on_a_complete_pool(bench):
    with pytest.raises(DatasetError, match="not partial"):
        annotation.make_sheet(
            bench.standard_pool(), bench.private, "one", "v1", exploratory=True
        )


def test_exploratory_outputs_are_marked_and_kept_apart(bench):
    one, two = exploratory_files(bench, partial_pool(bench))
    sheet = bench.private / "annotations" / "sheets" / "exploratory.dev.v1.one.json"

    assert read(sheet)["instructions"].startswith("EXPLORATORY")
    assert read(sheet)["label_version"] == "exploratory-v1"
    assert one.parent.name == "exploratory"
    assert '"exploratory-v1"' in one.read_text()
    assert workspace.original_files(bench.private, "dev") == []


def test_editing_the_sheet_does_not_make_it_official(bench):
    sheet = annotation.make_sheet(
        partial_pool(bench), bench.private, "one", "v1", exploratory=True
    )
    fill(sheet)
    write(sheet, {**read(sheet), "label_version": "v1", "instructions": ""})

    path = annotation.submit(sheet, bench.private)

    assert path.parent.name == "exploratory"
    assert workspace.original_files(bench.private, "dev") == []


@pytest.mark.parametrize("move", ["in place", "moved up", "moved and relabelled"])
def test_exploratory_annotations_cannot_become_labels(bench, move):
    files = exploratory_files(bench, partial_pool(bench))

    if move != "in place":
        moved = []
        for path in files:
            target = path.parent.parent / path.name
            shutil.move(path, target)
            if move == "moved and relabelled":
                target.write_text(target.read_text().replace("exploratory-v1", "v1"))
            moved.append(target)
        files = moved

    message = (
        "no complete or supplementary pool" if move == "moved and relabelled"
        else "cannot become official"
    )
    with pytest.raises(DatasetError, match=message):
        annotation.freeze_agreement(files, bench.private, "dev", "v1")
    assert list((bench.private / "annotations").glob("agreement.*")) == []
    assert list((bench.private / "dev").glob("*labels*")) == []


def test_command_line_needs_the_flag(bench, capsys):
    pool = str(partial_pool(bench))
    base = ["sheet", "--private-dir", str(bench.private), "--pool", pool,
            "--annotator", "one", "--label-version", "v1"]

    assert prepare.main(base) == 2
    assert "exploratory" in capsys.readouterr().err
    assert prepare.main([*base, "--exploratory"]) == 0
    assert "exploratory.dev.v1.one.json" in capsys.readouterr().out


# ----- completion across profiles ----------------------------------------------

SYSTEMS = pooling.REQUIRED_SYSTEMS
BOTH = frozen(SYSTEMS, ("standard", "api_parity"))


def run_on_test(bench, system, profile):
    return bench.run(system, [C[0], C[1]], profile, split="test", plan=BOTH)


def labelled(bench):
    """Test-split labels from a complete standard pool, and its runs."""
    bench.questions("test", [("t1", ["paper-c"])])
    runs = [run_on_test(bench, s, "standard") for s in SYSTEMS]
    made = pooling.build_pool(bench.dataset("test"), runs, bench.private, plan=BOTH)
    files = [bench.annotate(made, name, {C[0]: 2}) for name in ("one", "two")]
    agreement = annotation.freeze_agreement(files, bench.private, "test", "v1")
    path = annotation.adjudication_template(
        bench.dataset("test"), bench.private, agreement
    )
    decisions = read(path)
    for question in decisions["questions"]:
        question["grouping_status"] = "joint"
        for n, row in enumerate(question["judgments"]):
            row["evidence_group"] = f"g{n}" if row["adjudicated_grade"] else None
    write(path, decisions)
    built = annotation.build_labels(
        bench.dataset("test"), bench.private, path, "a1", allow_test=True
    )
    labels = load_labels(
        built, bench.dataset("test").corpus, bench.dataset("test").questions,
        workspace.label_sources(bench.private, built), allow_test=True,
    )
    return labels, runs


def score(bench, labels, runs, profile):
    dataset = replace(bench.dataset("test"), labels=labels)
    for run in runs:
        report = read(runner.score_run(run, dataset) / "results.json")
        # One cluster only, so below the primary tier; nothing else is wrong.
        assert report["status_reasons"] == [
            "reporting tier is no_primary_comparison"
        ]
        assert report["benchmark_complete"] is False
        assert profile in report["benchmark_completion"]


def api_runs(bench):
    return [run_on_test(bench, s, "api_parity") for s in SYSTEMS]


def test_a_complete_standard_evaluation_is_not_a_complete_benchmark(bench):
    labels, runs = labelled(bench)
    score(bench, labels, runs, "standard")

    status = completion.benchmark_status(bench.private, labels, BOTH)

    assert status["profiles"]["standard"] == {"complete": True, "outstanding": []}
    assert status["profiles"]["api_parity"]["outstanding"] == sorted(SYSTEMS)
    assert status["benchmark_complete"] is False

    score(bench, labels, api_runs(bench), "api_parity")
    status = completion.benchmark_status(bench.private, labels, BOTH)

    assert status["benchmark_complete"] is True
    # Finished is not the same as large enough to report as primary.
    assert status["reporting_tiers"] == ["no_primary_comparison"]


def test_an_evaluation_with_unjudged_passages_stays_outstanding(bench):
    labels, runs = labelled(bench)
    score(bench, labels, runs, "standard")
    for system in SYSTEMS:
        run = bench.run(
            system, [C[2]], "api_parity", split="test", plan=BOTH
        )
        runner.score_run(run, replace(bench.dataset("test"), labels=labels))

    status = completion.benchmark_status(bench.private, labels, BOTH)

    assert status["profiles"]["api_parity"]["outstanding"] == sorted(SYSTEMS)


def test_a_plan_cannot_drop_api_parity_and_no_plan_completes_nothing(bench):
    labels, runs = labelled(bench)
    score(bench, labels, runs, "standard")

    narrowed = completion.benchmark_status(bench.private, labels, frozen(SYSTEMS))
    unplanned = completion.benchmark_status(bench.private, labels, None)

    assert not narrowed["profiles"]["api_parity"]["complete"]
    assert narrowed["benchmark_complete"] is False
    assert unplanned["benchmark_complete"] is False
    assert "no test plan" in unplanned["note"]


def test_scores_against_other_labels_do_not_count(bench):
    labels, runs = labelled(bench)
    score(bench, labels, runs, "standard")
    score(bench, labels, api_runs(bench), "api_parity")

    newer = labels.model_copy(update={"label_version": "v2"})

    assert completion.benchmark_status(
        bench.private, newer, BOTH
    )["benchmark_complete"] is False


def test_development_labels_cannot_complete_the_benchmark(bench):
    _, files = bench.two_annotators()
    labels = bench.labels(bench.build(bench.adjudicate(files)))

    with pytest.raises(DatasetError, match="test split only"):
        completion.benchmark_status(bench.private, labels, BOTH)


def test_status_command_needs_allow_test(bench, capsys):
    assert prepare.main(
        ["status", "--private-dir", str(bench.private), "--labels", "none.json"]
    ) == 2
    assert "--allow-test" in capsys.readouterr().err
