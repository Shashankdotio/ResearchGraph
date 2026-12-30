"""Pooling, annotation, adjudication and test-split safeguards.

Every paper, question, grade and ranking here is invented.
"""

import json
from dataclasses import replace

import pytest

from app.extraction.chunking import chunk_pages
from app.extraction.pdf import ExtractedPage
from app.services import sparse_search
from benchmark import annotation, plan, pooling, prepare, runner, workspace
from benchmark.adapters import PROFILES, System, memory_store
from benchmark.diagnostics import nonzero_statistics
from benchmark.integrity import REPO_ROOT, DatasetError
from benchmark.loader import load_labels
from benchmark.passages import build_passages
from test_benchmark import SHA, Fixture, metadata_row, write_json
from test_benchmark_runner import CODE, Fixed

# 25 one-passage pages for paper-a, so a ranking can be longer than the pool.
PASSAGES = {
    paper_id: build_passages(paper_id, SHA[paper_id], chunk_pages([
        ExtractedPage(n, f"Invented {paper_id} passage {n}.")
        for n in range(1, count + 1)
    ]))
    for paper_id, count in (("paper-a", 25), ("paper-b", 3), ("paper-c", 3))
}
A, B, C = (PASSAGES[k] for k in ("paper-a", "paper-b", "paper-c"))


def ids(*passages):
    return [p.passage_id for p in passages]


class Bench:
    def __init__(self, root):
        data = self.data = Fixture(root)
        every = [*A, *B, *C]
        data.metadata = [metadata_row(p) for p in every]
        data.texts = [{"passage_id": p.passage_id, "text": p.text} for p in every]
        for paper in data.papers:
            paper["page_count"] = 25
        data.write_corpus()
        self.public, self.private = data.public, data.private
        self.record = root / "private_hashes.json"
        self.runs = self.private / "runs"
        workspace.init(self.private)
        self.questions("dev", [("q1", ["paper-a"]), ("q2", ["paper-a", "paper-b"])])

    def questions(self, split, rows, wording="ILLUSTRATIVE"):
        path = self.private / split / "questions.json"
        write_json(path, {**self.data.versions(split), "questions": [
            {
                "question_id": qid, "question_version": "1",
                "question": f"{wording} question {qid}?", "question_type": "factual",
                "question_writer": "writer", "question_reviewer": "checker",
                "required_paper_ids": required,
            }
            for qid, required in rows
        ]})
        self.record.unlink(missing_ok=True)
        self.hash(*sorted(self.private.glob("*/questions.json")))

    def hash(self, *extra):
        workspace.add_hashes(
            self.record, self.private,
            [self.private / "passages.text.jsonl", *extra], "v1",
        )

    def dataset(self, split="dev"):
        return runner.load_dataset(runner.DatasetPaths(
            public_dir=self.public, private_dir=self.private,
            hash_record=self.record, split=split,
            questions=self.private / split / "questions.json",
            dev_questions=self.private / "dev" / "questions.json",
        ), allow_test=split == "test")

    def run(self, system, answers, profile="standard", split="dev", **kwargs):
        """answers: passages every question gets, best first."""
        dataset = self.dataset(split)
        pairs = [(p.passage_id, 100.0 - n) for n, p in enumerate(answers)]
        built = System(system, memory_store(dataset.corpus), Fixed(*pairs))
        return runner.run_retrieval(
            dataset, built, PROFILES[profile], self.runs,
            repeats=1, code=CODE, **kwargs,
        )

    def pool(self, *runs, **kwargs):
        kwargs.setdefault("allow_partial", True)
        return pooling.build_pool(self.dataset(), runs, self.private, **kwargs)

    def standard_pool(self):
        """Complete. The other systems find only A[0], which adds no passage."""
        return self.pool(
            self.run("bm25", [A[0], A[1], C[0]]),
            self.run("splade", [A[0], B[0]]),
            *[self.run(s, [A[0]]) for s in pooling.REQUIRED_SYSTEMS
              if s not in ("bm25", "splade")],
            allow_partial=False,
        )

    def annotate(self, pool, annotator, grades, label_version="v1", note="why"):
        """grades: passage -> grade; everything else in the sheet gets 0."""
        path = annotation.make_sheet(pool, self.private, annotator, label_version)
        sheet = read(path)
        by_id = {p.passage_id: g for p, g in grades.items()}
        for question in sheet["questions"]:
            for passage in question["passages"]:
                grade = by_id.get(passage["passage_id"], 0)
                passage.update(grade=grade, note=note if grade == 1 else None)
        write(path, sheet)
        return annotation.submit(path, self.private)

    def two_annotators(self):
        """They differ on A[1]: 1 against 2."""
        pool = self.standard_pool()
        return pool, [
            self.annotate(pool, "one", {A[0]: 2, A[1]: 1, B[0]: 2}),
            self.annotate(pool, "two", {A[0]: 2, A[1]: 2, B[0]: 2}),
        ]

    def agreement(self, files, label_version="v1"):
        return annotation.freeze_agreement(files, self.private, "dev", label_version)

    def adjudicate(self, files, *, edit=None, grouping="joint", label_version="v1",
                   previous=None):
        """Fill in the template the way two developers would."""
        path = annotation.adjudication_template(
            self.dataset(), self.private, self.agreement(files, label_version),
            previous=previous,
        )
        decisions = read(path)
        for question in decisions["questions"]:
            question["grouping_status"] = grouping
            for row in question["judgments"]:
                if row["resolution_status"] is None:
                    row.update(
                        resolution_status="joint", adjudicated_grade=1,
                        adjudicator="joint", disagreement_rationale="incomplete",
                    )
                if row["adjudicated_grade"] and row["evidence_group"] is None:
                    row["evidence_group"] = f"g-{row['passage_id'][:4]}-" + (
                        row["passage_id"].split(":")[1]
                    )
        if edit:
            edit(decisions)
        write(path, decisions)
        return path

    def build(self, path):
        return annotation.build_labels(self.dataset(), self.private, path, "a1")

    def labels(self, path):
        dataset = self.dataset()
        return load_labels(
            path, dataset.corpus, dataset.questions,
            workspace.label_sources(self.private, path),
        )


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def bench(tmp_path):
    return Bench(tmp_path)


# ----- pooling ----------------------------------------------------------------


def test_pool_takes_the_top_20_deduplicates_and_keeps_provenance(bench):
    pool = bench.pool(
        bench.run("bm25", A[:25]), bench.run("splade", [A[0], B[0]]),
        bench.run("bm25_bge_splade", [C[0]]),
    )
    record = read(pool / "pool.json")
    q1 = record["questions"][0]
    by_id = {p["passage_id"]: p["retrieved_by"] for p in q1["passages"]}

    assert sorted(by_id) == sorted(ids(*A[:20], B[0], C[0]))
    assert [(s["system"], s["rank"]) for s in by_id[A[0].passage_id]] == [
        ("bm25", 1), ("splade", 1),
    ]
    assert not record["complete"] and "bge" in record["missing_systems"]


def test_blind_view_shows_no_system_rank_or_score(bench):
    pool = bench.standard_pool()
    sheet = annotation.make_sheet(pool, bench.private, "one", "v1")

    for path in (pool / "blind.json", sheet):
        text = path.read_text()
        for word in ("bm25", "splade", "score", "rank", "retrieved", "system", "run_id"):
            if path == sheet:
                text = text.replace(annotation.GUIDE, "")
            assert word not in text
    for question in read(sheet)["questions"]:
        for passage in question["passages"]:
            assert set(passage) == {"passage_id", "text", "grade", "note"}
            assert passage["grade"] is None


def test_pool_order_is_reproducible_and_seeded(bench):
    run = bench.run("bm25", A[:12])

    def order(seed):
        record = read(bench.pool(run, seed=seed) / "pool.json")
        return [p["passage_id"] for p in record["questions"][0]["passages"]]

    assert order(1) == order(1)
    assert order(1) != order(2) and sorted(order(1)) == sorted(order(2))


def test_primary_pool_needs_every_system_and_the_standard_profile(bench):
    with pytest.raises(DatasetError, match="no run for: .*bm25_bge"):
        bench.pool(bench.run("bm25", [A[0]]), allow_partial=False)

    every = [bench.run(s, [A[0]]) for s in pooling.REQUIRED_SYSTEMS]
    assert read(bench.pool(*every, allow_partial=False) / "pool.json")["complete"]

    with pytest.raises(DatasetError, match="standard profile"):
        bench.pool(bench.run("bm25", [A[0]], "api_parity"))
    with pytest.raises(DatasetError, match="second run of bm25"):
        bench.pool(every[0], bench.run("bm25", [A[1]]))


def test_writer_passages_and_unknown_references(bench):
    run = bench.run("bm25", [A[0]])
    pool = bench.pool(run, writer_passages={"q1": ids(C[2])})
    assert C[2].passage_id in (pool / "blind.json").read_text()

    with pytest.raises(DatasetError, match="unknown passage_id"):
        bench.pool(run, writer_passages={"q1": ["nowhere"]})
    with pytest.raises(DatasetError, match="unknown question"):
        bench.pool(run, writer_passages={"q9": []})


def test_runs_of_changed_questions_are_not_pooled(bench):
    run = bench.run("bm25", [A[0]])
    bench.questions("dev", [("q1", ["paper-a"]), ("q2", ["paper-a", "paper-b"])], "New")

    with pytest.raises(DatasetError, match="changed without a new version"):
        bench.pool(run)


# ----- independent annotation -------------------------------------------------


@pytest.mark.parametrize("change, message", [
    (dict(grade=None), "no grade"),
    (dict(grade=3), "integer 0, 1 or 2"),
    (dict(grade="2"), "integer 0, 1 or 2"),
    (dict(grade=True), "integer 0, 1 or 2"),
    (dict(grade=1, note=" "), "needs a note"),
    (dict(text="edited"), "differ from the pool"),
    (dict(passage_id="nowhere"), "differ from the pool"),
])
def test_invalid_sheets_are_refused(bench, change, message):
    path = annotation.make_sheet(bench.standard_pool(), bench.private, "one", "v1")
    sheet = read(path)
    for question in sheet["questions"]:
        for passage in question["passages"]:
            passage.update(grade=0)
    sheet["questions"][0]["passages"][0].update(change)
    write(path, sheet)

    with pytest.raises(DatasetError, match=message):
        annotation.submit(path, bench.private)
    # A blank is never turned into a 0: nothing was written.
    assert workspace.original_files(bench.private, "dev") == []


def test_originals_are_separate_and_never_overwritten(bench):
    pool, (one, two) = bench.two_annotators()
    before = one.read_bytes()

    assert one != two and '"two"' not in one.read_text()
    assert one.with_name("dev.v1.one.notes.jsonl").read_text().count("why") == 2
    with pytest.raises(DatasetError, match="never overwritten"):
        annotation.make_sheet(pool, bench.private, "one", "v1")
    with pytest.raises(DatasetError, match="never overwritten"):
        annotation.submit(
            bench.private / "annotations" / "sheets" / "dev.v1.one.json", bench.private
        )
    assert one.read_bytes() == before


def test_names_cannot_escape_the_directory(bench):
    with pytest.raises(DatasetError, match="letters, digits"):
        annotation.make_sheet(bench.standard_pool(), bench.private, "../x", "v1")


# ----- agreement and adjudication ---------------------------------------------


def test_agreement_is_recorded_before_adjudication(bench):
    _, files = bench.two_annotators()
    result = read(bench.agreement(files))

    # Each question pools A0, A1, B0 and C0, so 8 judgments. Both give A0 and B0
    # a 2 (four cells) and C0 a 0 (two); they differ on A1 (two).
    assert result["judgments"] == 8
    assert result["table"] == [[2, 0, 0], [0, 0, 2], [0, 0, 4]]
    # Rows 2, 2, 4; columns 2, 0, 6. Weighted observed 2, expected 24 + 16 + 16.
    assert result["linear_weighted_kappa"] == pytest.approx(1 - 2 * 8 / 56)
    assert [d["grades"] for d in result["disagreements"]] == [{"one": 1, "two": 2}] * 2


def test_template_leaves_disagreements_and_grouping_blank(bench):
    _, files = bench.two_annotators()
    path = annotation.adjudication_template(
        bench.dataset(), bench.private, bench.agreement(files)
    )
    question = read(path)["questions"][0]
    rows = {r["passage_id"]: r for r in question["judgments"]}

    assert question["grouping_status"] is None
    assert rows[A[0].passage_id]["adjudicated_grade"] == 2
    assert rows[A[1].passage_id]["resolution_status"] is None
    assert rows[A[1].passage_id]["adjudicated_grade"] is None
    with pytest.raises(DatasetError, match="grouping_status has not been set"):
        bench.build(path)


def test_labels_are_built_from_the_originals(bench):
    _, files = bench.two_annotators()
    path = bench.build(bench.adjudicate(files))
    labels = bench.labels(path)
    judgment = next(
        j for j in labels.questions[0].judgments if j.passage_id == A[1].passage_id
    )

    assert [a.grade for a in judgment.annotations] == [1, 2]
    assert (judgment.resolution_status, judgment.adjudicated_grade) == ("joint", 1)
    assert [q.primary_scoring.status for q in labels.questions] == ["included"] * 2
    assert workspace.validate(bench.public, bench.private)[0] == []


def rows_of(decisions, passage):
    return [
        r for q in decisions["questions"] for r in q["judgments"]
        if r["passage_id"] == passage.passage_id
    ]


@pytest.mark.parametrize("edit, message", [
    (lambda d: rows_of(d, A[1])[0].update(grades={"one": 2, "two": 2}),
     "differ from the original files"),
    (lambda d: rows_of(d, A[1])[0].update(resolution_status=None),
     "not adjudicated"),
    (lambda d: rows_of(d, A[1])[0].update(
        resolution_status="agreed", adjudicator=None, disagreement_rationale=None),
     "resolution_status 'agreed'"),
    (lambda d: d["questions"][0]["judgments"].pop(), "differ from the original"),
    (lambda d: rows_of(d, B[0])[0].update(
        evidence_group=rows_of(d, A[0])[0]["evidence_group"]), "spans two papers"),
    (lambda d: rows_of(d, A[0])[0].update(evidence_group=None),
     "needs an evidence_group"),
])
def test_invalid_adjudication_writes_no_label_file(bench, edit, message):
    _, files = bench.two_annotators()
    path = bench.adjudicate(files, edit=edit)

    with pytest.raises(DatasetError, match=message):
        bench.build(path)
    assert list((bench.private / "dev").glob("*labels*")) == []


def test_unresolved_judgments_and_grouping_are_kept_and_exclude(bench):
    _, files = bench.two_annotators()

    def unresolved(decisions):
        for row in rows_of(decisions, A[1]):
            row.update(
                resolution_status="unresolved", adjudicated_grade=None,
                adjudicator=None, evidence_group=None,
            )

    labels = bench.labels(bench.build(bench.adjudicate(files, edit=unresolved)))
    assert labels.questions[0].primary_scoring.reasons == ["unresolved_judgment"]


def test_unresolved_grouping_excludes(bench):
    _, files = bench.two_annotators()

    def ungrouped(decisions):
        for row in rows_of(decisions, A[1]):
            row["evidence_group"] = None

    path = bench.adjudicate(files, grouping="unresolved", edit=ungrouped)
    scoring = bench.labels(bench.build(path)).questions[0].primary_scoring

    assert scoring.reasons == ["unresolved_grouping"]
    assert scoring.ungrouped_passage_ids == ids(A[1])


def test_originals_changed_after_agreement_are_detected(bench):
    _, files = bench.two_annotators()
    path = bench.adjudicate(files)
    with open(files[0], "a", encoding="utf-8") as handle:
        handle.write("\n")

    with pytest.raises(DatasetError, match="changed since agreement"):
        bench.build(path)


def test_supplementary_round_makes_a_new_version_and_keeps_the_first(bench):
    _, files = bench.two_annotators()
    first = bench.build(bench.adjudicate(files))
    before = first.read_bytes()

    later = bench.run("bge", [A[0], C[1]])
    pool = bench.pool(later, supplementary_to=bench.labels(first))
    assert {
        p["passage_id"]
        for q in read(pool / "pool.json")["questions"] for p in q["passages"]
    } == set(ids(C[1]))

    bench.annotate(pool, "one", {}, "v2")
    bench.annotate(pool, "two", {}, "v2")
    second = bench.build(bench.adjudicate(
        workspace.original_files(bench.private, "dev"),
        label_version="v2", previous=bench.labels(first),
    ))

    assert len(bench.labels(second).questions[0].judgments) == 5
    assert first.read_bytes() == before
    with pytest.raises(DatasetError, match="never overwritten"):
        bench.adjudicate(files)


def test_built_labels_score_a_run(bench):
    _, files = bench.two_annotators()
    path = bench.build(bench.adjudicate(files))
    run = bench.run("bm25", [A[0], C[2]])
    dataset = replace(bench.dataset(), labels=bench.labels(path))

    report = read(runner.score_run(run, dataset) / "results.json")

    assert report["label_version"] == "v1"
    # C[2] was never judged: it is reported, not treated as irrelevant.
    assert any("unjudged" in r for r in report["status_reasons"])


# ----- validation, privacy and hashes -----------------------------------------


def test_validation_finds_problems(bench):
    _, (one, _) = bench.two_annotators()
    assert workspace.validate(bench.public, bench.private)[0] == []

    line = one.read_text().splitlines()[0]
    one.write_text(one.read_text() + line + "\n" + line.replace(":p1:", ":p99:") + "\n")
    bench.questions("test", [("q1", ["paper-a"])])

    problems, checked = workspace.validate(bench.public, bench.private)
    text = "\n".join(problems)
    assert "graded twice" in text and "unknown passage_id" in text
    assert not any("test" in c for c in checked)

    text = "\n".join(
        workspace.validate(bench.public, bench.private, allow_test=True)[0]
    )
    assert "question_id used in both splits" in text
    assert "required paper used in both splits" in text


def test_validation_checks_offsets(bench):
    bench.data.write_corpus(extraction={
        "pymupdf_version": "0", "extractor_commit": "0", "max_chars": 5, "overlap": 0,
    })
    problems, _ = workspace.validate(bench.public, bench.private)

    assert any("wider than max_chars" in p for p in problems)


@pytest.mark.parametrize("action", [
    lambda d: workspace.init(d),
    lambda d: workspace.write_new(d / "x.json", "{}"),
])
def test_private_files_cannot_go_where_git_would_see_them(action):
    public = REPO_ROOT / "backend" / "evaluation" / "private-test"

    with pytest.raises(DatasetError, match="private"):
        action(public)
    assert not public.exists()


def test_hash_record_only_grows(bench):
    text = bench.private / "passages.text.jsonl"
    before = read(bench.record)
    assert workspace.add_hashes(bench.record, bench.private, [text], "v9") == []
    assert read(bench.record) == before

    text.write_text(text.read_text() + "\n")
    with pytest.raises(DatasetError, match="changed since version v1"):
        workspace.add_hashes(bench.record, bench.private, [text], "v2")
    assert read(bench.record) == before


# ----- test-split safeguards --------------------------------------------------


def frozen(*systems, sha="1" * 64, revisions=None):
    return plan.FrozenPlan(plan.TestPlanFile(
        benchmark_version="b1", systems=list(systems), profiles=["standard"],
        primary_comparisons=[], model_revisions=revisions or {},
    ), sha)


@pytest.fixture
def held_out(bench):
    bench.questions("test", [("t1", ["paper-c"])])

    def run(system, test_plan=None, **kwargs):
        return bench.run(system, [C[0]], split="test", plan=test_plan, **kwargs)

    bench.test_run = run
    return bench


@pytest.mark.parametrize("system", ["bm25", "bm25_bge_splade", "bm25_bge_splade+ce"])
def test_no_test_run_without_a_plan_that_declares_it(held_out, system):
    with pytest.raises(runner.RunError, match="test plan"):
        held_out.test_run(system)
    with pytest.raises(runner.RunError, match="not declared"):
        held_out.test_run(system, frozen("splade"))
    assert list((held_out.runs / "test").iterdir()) == []

    record = read(held_out.test_run(system, frozen(system)) / "run.json")
    assert record["test_plan"]["systems"] == [system]


def test_three_way_cannot_be_declared_after_test_runs(held_out):
    held_out.test_run("bm25", frozen("bm25"))
    later = frozen("bm25", "splade", "bm25_bge_splade", sha="2" * 64)

    with pytest.raises(runner.RunError, match="not declared before the first"):
        held_out.test_run("bm25_bge_splade", later)

    # Another system under a changed plan may run, but only as exploratory.
    record = read(held_out.test_run("splade", later) / "run.json")
    assert record["run_status_reasons"] == [
        "test plan changed after test output was produced"
    ]


def test_plan_pins_model_revisions_and_profiles(held_out, monkeypatch):
    class Modelled(Fixed):
        def models(self):
            return [{"role": "encoder", "id": "m", "revision": "r2", "license": None}]

    dataset = held_out.dataset("test")
    built = System("splade", memory_store(dataset.corpus), Modelled())

    def attempt(test_plan, profile="standard"):
        return runner.run_retrieval(
            dataset, built, PROFILES[profile], held_out.runs,
            repeats=1, code=CODE, plan=test_plan,
        )

    with pytest.raises(runner.RunError, match="revision"):
        attempt(frozen("splade", revisions={"m": "r1"}))
    with pytest.raises(runner.RunError, match="not declared"):
        attempt(frozen("splade", revisions={"m": "r2"}), "api_parity")
    attempt(frozen("splade", revisions={"m": "r2"}))


def committable_plan():
    """What load_test_plan accepts: every required system, profile and model."""
    return {
        "benchmark_version": "b1",
        "systems": list(pooling.REQUIRED_SYSTEMS),
        "profiles": ["standard", "api_parity"],
        "primary_comparisons": [],
        "model_revisions": {
            **{m: "r1" for m in plan.REQUIRED_MODELS},
            sparse_search.MODEL_NAME: sparse_search.MODEL_REVISION,
        },
    }


@pytest.mark.parametrize("change, message", [
    (lambda p: p["systems"].remove("splade+ce"), "system is not declared: splade"),
    (lambda p: p["profiles"].remove("api_parity"), "profile is not declared"),
    (lambda p: p["profiles"].remove("standard"), "profile is not declared"),
    (lambda p: p["model_revisions"].pop(plan.REQUIRED_MODELS[0]), "not pinned"),
    (lambda p: p["model_revisions"].update({sparse_search.MODEL_NAME: "r2"}),
     "differs from the one"),
])
def test_an_incomplete_plan_is_refused_before_any_run(
    tmp_path, monkeypatch, change, message
):
    monkeypatch.setattr(plan, "is_committed", lambda p: True)
    content = committable_plan()
    change(content)
    write(tmp_path / "plan.json", content)

    with pytest.raises(DatasetError, match=message):
        plan.load_test_plan(tmp_path / "plan.json")


def test_a_wrong_pin_for_another_model_stops_the_first_run(held_out, monkeypatch):
    monkeypatch.setattr(runner, "cached_revision", lambda model_id: "r1")

    with pytest.raises(runner.RunError, match="later-model"):
        held_out.test_run("bm25", frozen("bm25", revisions={"later-model": "r2"}))
    assert list((held_out.runs / "test").iterdir()) == []

    held_out.test_run("bm25", frozen("bm25", revisions={"later-model": "r1"}))


def test_plan_must_be_committed(tmp_path, monkeypatch):
    path = tmp_path / "plan.json"
    complete = committable_plan()
    write(path, complete)

    assert not plan.is_committed(path)
    with pytest.raises(DatasetError, match="committed"):
        plan.load_test_plan(path)

    monkeypatch.setattr(plan, "is_committed", lambda p: True)
    assert plan.load_test_plan(path).plan.systems == complete["systems"]

    bad = committable_plan()
    bad["primary_comparisons"] = [
        {"system_a": "bm25", "system_b": "bm25_bge_splade", "profile": "standard"}
    ]
    write(path, bad)
    with pytest.raises(DatasetError, match="undeclared"):
        plan.load_test_plan(path)


def test_revised_question_marks_results_exploratory(bench):
    _, files = bench.two_annotators()
    path = bench.build(bench.adjudicate(files))
    earlier = bench.run("bm25", [A[0]])
    bench.questions("dev", [("q1", ["paper-a"]), ("q2", ["paper-a", "paper-b"])], "New")
    later = bench.run("bm25", [A[0]])

    assert runner.revised_questions(
        later.parent, read(later / "run.json")
    ) == ["q1", "q2"]
    # The earlier run is marked too, when it is next scored.
    assert runner.revised_questions(earlier.parent, read(earlier / "run.json"))
    assert path.is_file()


def test_nonzero_statistics_hand_calculated():
    assert nonzero_statistics(list(range(1, 11)), cap=10) == {
        "passages": 10, "cap": 10, "mean": 5.5, "median": 5.5, "p90": 9,
        "max": 10, "percent_at_cap": 10.0,
    }
    with pytest.raises(ValueError):
        nonzero_statistics([], cap=10)


# ----- command line -----------------------------------------------------------


def test_command_line_workflow(bench, capsys):
    base = [
        "--public-dir", str(bench.public), "--private-dir", str(bench.private),
        "--hash-record", str(bench.record),
    ]

    def cli(*args, code=0):
        command, *rest = args
        assert prepare.main([command, *base, *rest]) == code, capsys.readouterr()
        return capsys.readouterr().out.strip()

    runs = [str(bench.run(s, [A[0], A[1]])) for s in pooling.REQUIRED_SYSTEMS]
    pool = cli("pool", "--split", "dev", "--runs", *runs)

    for annotator in ("one", "two"):
        sheet = cli("sheet", "--pool", pool, "--annotator", annotator,
                    "--label-version", "v1")
        cli("submit", sheet, code=2)  # blank grades
        path = bench.private / "annotations" / "sheets" / f"dev.v1.{annotator}.json"
        filled = read(path)
        for question in filled["questions"]:
            for passage in question["passages"]:
                passage["grade"] = 2
        write(path, filled)
        cli("submit", sheet)

    out = cli("agreement", "--split", "dev", "--label-version", "v1")
    assert "4 judgments, 0 disagreements" in out
    decisions = cli("adjudicate", "--split", "dev", "--agreement", out.splitlines()[0])
    filled = read(bench.private / "dev" / "adjudication.v1.json")
    for question in filled["questions"]:
        question["grouping_status"] = "joint"
        for n, row in enumerate(question["judgments"]):
            row["evidence_group"] = f"g{n}"
    write(bench.private / "dev" / "adjudication.v1.json", filled)
    labels = cli("labels", "--split", "dev", "--adjudication", decisions,
                 "--annotation-version", "a1")

    assert "problem" not in cli("validate")
    cli("record", "--version", "v1", labels)
    cli("record", "--version", "v1",
        str(bench.private / "test" / "questions.json"), code=2)
    cli("sheet", "--pool", pool, "--annotator", "one", "--label-version", "v1", code=2)
