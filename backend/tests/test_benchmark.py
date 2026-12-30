"""Benchmark data layer tests.

Every paper, passage, question and grade here is invented to exercise the format.
"""

import copy
import json
from pathlib import Path

import pymupdf
import pytest

from app.extraction.chunking import chunk_pages
from app.extraction.pdf import ExtractedPage
from app.services.document_ingestion import process_pdf
from benchmark import integrity, loader
from benchmark.integrity import DatasetError, corpus_hash, record_hashes, verify_hashes
from benchmark.passages import build_passages, make_passage_id, parse_passage_id

SHA = {"paper-a": "a" * 64, "paper-b": "b" * 64, "paper-c": "c" * 64}
PAGES = {
    "paper-a": ["Alpha method uses gates.", "Shared header text."],
    "paper-b": ["Beta method uses attention.", "Shared header text."],
    "paper-c": ["Gamma method uses trees.", "Gamma reports an error of one."],
}


def passages_for(paper_id):
    pages = [ExtractedPage(n, text) for n, text in enumerate(PAGES[paper_id], 1)]
    return build_passages(paper_id, SHA[paper_id], chunk_pages(pages))


A1, A2 = passages_for("paper-a")
B1, B2 = passages_for("paper-b")
C1, C2 = passages_for("paper-c")
ALL = [A1, A2, B1, B2, C1, C2]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def paper(paper_id):
    return {
        "paper_id": paper_id,
        "title": f"Synthetic {paper_id}",
        "doi": f"10.0000/{paper_id}",
        "openalex_id": None,
        "license_id": "CC-BY-4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "source_url": "https://example.org/x.pdf",
        "retrieval_date": "2026-01-02",
        "pdf_sha256": SHA[paper_id],
        "page_count": 2,
        "rights_review_status": "approved",
        "rights_reviewer": "reviewer",
        "rights_review_date": "2026-01-03",
        "license_evidence_source": "synthetic fixture",
    }


def metadata_row(p):
    return {k: v for k, v in vars(p).items() if k != "text"}


class Fixture:
    """A corpus, one question split, its labels and two annotation files."""

    def __init__(self, root: Path):
        self.public = root / "public"
        self.private = root / "private"
        self.papers = [paper(i) for i in PAGES]
        self.metadata = [metadata_row(p) for p in ALL]
        self.texts = [{"passage_id": p.passage_id, "text": p.text} for p in ALL]
        self.hash = None

        def question(qid, required, kind="factual"):
            return {
                "question_id": qid,
                "question_version": "1",
                "question": f"ILLUSTRATIVE question {qid}?",
                "question_type": kind,
                "question_writer": "writer",
                "question_reviewer": "checker",
                "required_paper_ids": required,
            }

        self.questions = [
            question("q1", ["paper-a"]),
            question("q2", ["paper-a", "paper-b"], "comparison"),
        ]

        def judgment(p, first, second, group, **extra):
            record = {
                "passage_id": p.passage_id,
                "annotations": [
                    {"annotator": "one", "grade": first},
                    {"annotator": "two", "grade": second},
                ],
                "resolution_status": "agreed",
                "adjudicated_grade": first,
                "adjudicator": None,
                "disagreement_rationale": None,
                "evidence_group": group,
            }
            record.update(extra)
            return record

        def labeled(source, positive, judgments):
            return {
                **copy.deepcopy(source),
                "positive_paper_ids": positive,
                "primary_scoring": {
                    "status": "included",
                    "reasons": [],
                    "unresolved_passage_ids": [],
                    "missing_paper_ids": [],
                    "ungrouped_passage_ids": [],
                },
                "grouping_status": "joint",
                "judgments": judgments,
            }

        self.labels = [
            labeled(
                self.questions[0],
                ["paper-a"],
                [judgment(A1, 2, 2, "g1"), judgment(C1, 0, 0, None)],
            ),
            labeled(
                self.questions[1],
                ["paper-a", "paper-b"],
                [judgment(A1, 2, 2, "g1"), judgment(B1, 2, 2, "g2")],
            ),
        ]

    # ----- writing ----------------------------------------------------------

    def write_corpus(self, **manifest_changes):
        write_jsonl(self.public / "passages.metadata.jsonl", self.metadata)
        self.hash = corpus_hash(json.dumps(r) for r in self.metadata)
        manifest = {
            "corpus_version": "v-test",
            "corpus_hash": self.hash,
            "extraction": {
                "pymupdf_version": "0",
                "extractor_commit": "0",
                "max_chars": 1200,
                "overlap": 150,
            },
            "papers": self.papers,
            **manifest_changes,
        }
        write_json(self.public / "manifest.json", manifest)
        write_jsonl(self.private / "passages.text.jsonl", self.texts)

    def versions(self, split):
        return {
            "benchmark_version": "b1",
            "corpus_version": "v-test",
            "corpus_hash": self.hash,
            "question_set_version": "qs1",
            "split": split,
        }

    def corpus(self):
        self.write_corpus()
        return loader.load_corpus(self.public, self.private)

    def question_set(self, corpus, split="dev", **kwargs):
        path = self.private / split / "questions.json"
        write_json(path, {**self.versions(split), "questions": self.questions})
        return loader.load_questions(path, corpus, split, **kwargs)

    def annotation_paths(self, split="dev"):
        paths = []
        for index, annotator in enumerate(("one", "two")):
            rows = [
                {
                    "annotator": annotator,
                    "split": split,
                    "label_version": "l1",
                    "question_id": q["question_id"],
                    "question_version": q["question_version"],
                    "passage_id": j["passage_id"],
                    "grade": j["annotations"][index]["grade"],
                }
                for q in self.labels
                for j in q["judgments"]
            ]
            path = self.private / "annotations" / f"{annotator}.jsonl"
            write_jsonl(path, rows)
            paths.append(path)
        return paths

    def load_labels(self, split="dev", annotations=None, **kwargs):
        corpus = self.corpus()
        questions = self.question_set(corpus, split, **kwargs)
        path = self.private / split / "labels.json"
        write_json(path, {
            **self.versions(split),
            "annotation_version": "a1",
            "label_version": "l1",
            "questions": self.labels,
        })
        return loader.load_labels(
            path, corpus, questions, annotations or self.annotation_paths(split), **kwargs
        )


@pytest.fixture
def data(tmp_path):
    return Fixture(tmp_path)


def problems(action):
    with pytest.raises(DatasetError) as error:
        action()
    return "\n".join(error.value.problems)


# ----- stable passage IDs ----------------------------------------------------


def test_passage_id_follows_the_design_format():
    assert A1.passage_id == f"{'a' * 64}:p1:c0-{len(PAGES['paper-a'][0])}"
    assert parse_passage_id(A1.passage_id) == ("a" * 64, 1, 0, A1.char_end)
    assert (A1.paper_id, A1.page_number) == ("paper-a", 1)


def test_identical_text_gets_distinct_ids_and_one_hash():
    assert A2.passage_id != B2.passage_id
    assert A2.text_sha256 == B2.text_sha256


def test_ids_are_identical_across_extraction_runs(tmp_path):
    pdf = tmp_path / "synthetic.pdf"
    document = pymupdf.open()
    for _ in range(2):
        page = document.new_page()
        page.insert_textbox((50, 50, 545, 790), "Synthetic sentence. " * 150, fontsize=10)
    document.save(pdf)
    document.close()

    first = build_passages("p", "d" * 64, process_pdf(pdf).chunks)
    second = build_passages("p", "d" * 64, process_pdf(pdf).chunks)

    assert first == second
    assert len({p.passage_id for p in first}) == len(first) > 2
    pages = {n: page.get_text("text").strip() for n, page in enumerate(pymupdf.open(pdf), 1)}
    for p in first:
        assert p.text == pages[p.page_number][p.char_start:p.char_end].strip()


def test_dropping_a_chunk_leaves_other_ids_unchanged():
    chunks = chunk_pages([ExtractedPage(1, "one"), ExtractedPage(2, "two")])
    both = build_passages("p", "d" * 64, chunks)

    assert build_passages("p", "d" * 64, chunks[1:]) == both[1:]


@pytest.mark.parametrize(
    "arguments", [("A" * 64, 1, 0, 5), ("a" * 64, 0, 0, 5), ("a" * 64, 1, 5, 5)]
)
def test_invalid_passage_id_parts_are_rejected(arguments):
    with pytest.raises(ValueError):
        make_passage_id(*arguments)


def test_repeated_span_is_rejected():
    chunks = chunk_pages([ExtractedPage(1, "one")])

    with pytest.raises(ValueError, match="share the span"):
        build_passages("p", "d" * 64, chunks * 2)


# ----- corpus ----------------------------------------------------------------


def test_valid_corpus_loads_and_warns_about_size(data):
    corpus = data.corpus()

    assert len(corpus.passages) == 6
    assert corpus.passages[C2.passage_id].text == C2.text
    assert corpus.warnings == ("3 papers; the design calls for 15 to 20",)


def test_corpus_hash_ignores_line_order():
    lines = [json.dumps(metadata_row(p)) for p in ALL]

    assert corpus_hash(lines) == corpus_hash(lines[::-1])


def test_unicode_line_separator_inside_text_survives(data):
    changed = "Alpha\u2028method."
    data.texts[0]["text"] = changed
    data.metadata[0]["text_sha256"] = loader.text_sha256(changed)
    path = data.private / "passages.text.jsonl"
    data.write_corpus()
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in data.texts),
        encoding="utf-8",
    )

    corpus = loader.load_corpus(data.public, data.private)
    assert corpus.passages[A1.passage_id].text == changed


@pytest.mark.parametrize(
    "change, expected",
    [
        (lambda d: d.texts[0].update(text="edited"), "does not match text_sha256"),
        (lambda d: d.texts.pop(), "no local text"),
        (lambda d: d.texts.append(dict(d.texts[0])), "duplicate passage_id in text"),
        (lambda d: d.metadata.append(dict(d.metadata[0])), "duplicate passage_id"),
        (lambda d: d.metadata[0].update(page_number=2), "disagrees with its own"),
        (lambda d: d.metadata[0].update(paper_id="nobody"), "not in the manifest"),
        (lambda d: d.papers[0].update(page_count=1), "past the last page"),
        (lambda d: d.papers[0].update(pdf_sha256="f" * 64), "not the paper's PDF"),
        (lambda d: d.papers.append(dict(d.papers[0])), "duplicate paper_id"),
        (lambda d: d.papers[0].update(rights_review_status="pending"), "not approved"),
        (lambda d: d.papers[0].update(license_id="CC-BY-NC-4.0"), "license_id"),
        (lambda d: d.papers[0].pop("source_url"), "source_url: Field required"),
        (lambda d: d.papers[0].update(rights_reviewer=None), "needs a reviewer"),
        (lambda d: d.papers[0].update(doi=None), "doi or an openalex_id"),
        (lambda d: d.metadata[0].update(text="leak"), "Extra inputs"),
    ],
)
def test_broken_corpus_is_rejected(data, change, expected):
    change(data)

    assert expected in problems(data.corpus)


def test_changed_metadata_is_detected(data):
    data.write_corpus()
    data.metadata[0]["text_sha256"] = "0" * 64
    write_jsonl(data.public / "passages.metadata.jsonl", data.metadata)

    message = problems(lambda: loader.load_corpus(data.public, data.private))
    assert "does not match corpus_hash" in message


def test_duplicate_json_keys_are_rejected(data):
    data.write_corpus()
    path = data.public / "manifest.json"
    path.write_text(
        path.read_text().replace('"corpus_version"', '"corpus_hash": "x", "corpus_version"')
    )

    message = problems(lambda: loader.load_corpus(data.public, data.private))
    assert "duplicate JSON key" in message


def test_private_files_inside_the_repository_must_be_ignored_by_git():
    with pytest.raises(DatasetError, match="must be under"):
        integrity.require_private(integrity.REPO_ROOT / "backend" / "evaluation" / "x")

    integrity.require_private(integrity.PRIVATE_DIR / "benchmark" / "v1")


# ----- recorded hashes -------------------------------------------------------


def test_recorded_hashes_detect_changes_and_omissions(data, tmp_path):
    data.write_corpus()
    record = tmp_path / "private_hashes.json"
    name = "private/passages.text.jsonl"
    write_json(record, record_hashes(tmp_path, {name: "v1"}).model_dump())

    verify_hashes(record, tmp_path, required=[name])

    missing = problems(lambda: verify_hashes(record, tmp_path, required=["other.json"]))
    assert "no recorded hash" in missing

    (tmp_path / name).write_text("changed", encoding="utf-8")
    assert "changed since version v1" in problems(lambda: verify_hashes(record, tmp_path))

    (tmp_path / name).unlink()
    assert "missing" in problems(lambda: verify_hashes(record, tmp_path))


# ----- questions and splits --------------------------------------------------


@pytest.mark.parametrize(
    "change, expected",
    [
        (lambda q: q.append(dict(q[0])), "duplicate question_id"),
        (lambda q: q[0].update(required_paper_ids=["nobody"]), "not in the corpus"),
        (lambda q: q[0].update(required_paper_ids=[]), "required_paper_ids"),
        (lambda q: q[0].update(question_reviewer="writer"), "must differ"),
        (lambda q: q[0].update(question_type="other"), "question_type"),
        (lambda q: q[0].pop("question_writer"), "question_writer: Field required"),
    ],
)
def test_broken_question_set_is_rejected(data, change, expected):
    change(data.questions)

    assert expected in problems(lambda: data.question_set(data.corpus()))


def test_test_split_needs_an_explicit_opt_in(data):
    corpus = data.corpus()

    assert "held out" in problems(lambda: data.question_set(corpus, "test"))
    assert data.question_set(corpus, "test", allow_test=True).split == "test"


def test_required_papers_and_ids_cannot_cross_splits(data):
    corpus = data.corpus()
    dev = data.question_set(corpus)
    test = data.question_set(corpus, "test", allow_test=True)

    message = problems(lambda: loader.check_split_separation(dev, test))
    assert "question_id used in both splits: q1" in message
    assert "required paper used in both splits: paper-a" in message

    data.questions = [dict(data.questions[0], question_id="t1",
                           required_paper_ids=["paper-c"])]
    loader.check_split_separation(dev, data.question_set(corpus, "test", allow_test=True))


def test_split_mismatch_is_rejected(data):
    corpus = data.corpus()
    path = data.private / "dev" / "questions.json"
    write_json(path, {**data.versions("test"), "questions": data.questions})

    message = problems(lambda: loader.load_questions(path, corpus, "dev"))
    assert "expected 'dev'" in message


def test_public_question_file_holds_only_public_fields(data, tmp_path):
    corpus = data.corpus()
    frozen = data.question_set(corpus)
    public = {
        "benchmark_version": "b1",
        "corpus_version": "v-test",
        "question_set_version": "qs1",
        "questions": [
            {k: q[k] for k in ("question_id", "question_version", "question", "question_type")}
            for q in data.questions
        ],
    }
    path = tmp_path / "dev.questions.json"

    write_json(path, public)
    loader.check_public_questions(path, frozen, corpus)

    public["questions"][0]["required_paper_ids"] = ["paper-a"]
    write_json(path, public)
    message = problems(lambda: loader.check_public_questions(path, frozen, corpus))
    assert "required_paper_ids: Extra inputs" in message


# ----- labels ----------------------------------------------------------------


def test_valid_labels_load(data):
    labels = data.load_labels()

    assert [q.question_id for q in loader.eligible_questions(labels)] == ["q1", "q2"]


@pytest.mark.parametrize("grade", [3, -1, "2", 2.0, True, None])
def test_invalid_grades_are_rejected(data, grade):
    data.labels[0]["judgments"][0]["annotations"][0]["grade"] = grade

    assert "grade" in problems(data.load_labels)


@pytest.mark.parametrize(
    "change, expected",
    [
        (lambda q: q[0]["judgments"][0].update(passage_id=make_passage_id("e" * 64, 1, 0, 1)),
         "unknown passage_id"),
        (lambda q: q[0]["judgments"].append(q[0]["judgments"][0]), "duplicate judgment"),
        (lambda q: q[0]["judgments"][0].update(adjudicated_grade=1), "resolution_status"),
        (lambda q: q[0]["judgments"][0]["annotations"][1].update(annotator="one"),
         "different annotators"),
        (lambda q: q[0]["judgments"][1].update(evidence_group="g9"), "no evidence_group"),
        (lambda q: q[0]["judgments"][0].update(evidence_group=None),
         "needs an evidence_group"),
        (lambda q: q[1]["judgments"][1].update(evidence_group="g1"), "spans two papers"),
        (lambda q: q[0].update(positive_paper_ids=[]), "positive_paper_ids"),
        (lambda q: q[0].update(required_paper_ids=["paper-c"]), "differs from the frozen"),
        (lambda q: q[0].update(question="Changed?"), "question differs"),
        (lambda q: q[0]["primary_scoring"].update(status="excluded"), "primary_scoring"),
        (lambda q: q.pop(), "no label record"),
    ],
)
def test_broken_labels_are_rejected(data, change, expected):
    change(data.labels)

    assert expected in problems(data.load_labels)


def test_unresolved_judgment_excludes_the_question(data):
    question = data.labels[0]
    question["judgments"][0].update(
        annotations=[{"annotator": "one", "grade": 2}, {"annotator": "two", "grade": 1}],
        resolution_status="unresolved",
        adjudicated_grade=None,
        disagreement_rationale="ILLUSTRATIVE: still open",
        evidence_group=None,
    )
    question["positive_paper_ids"] = []
    question["primary_scoring"] = {
        "status": "excluded",
        "reasons": ["unresolved_judgment", "missing_required_evidence"],
        "unresolved_passage_ids": [A1.passage_id],
        "missing_paper_ids": ["paper-a"],
        "ungrouped_passage_ids": [],
    }

    labels = data.load_labels()
    assert [q.question_id for q in loader.eligible_questions(labels)] == ["q2"]


def test_labels_must_match_the_original_annotation_files(data):
    paths = data.annotation_paths()
    rows = [json.loads(line) for line in paths[0].read_text().splitlines()]
    rows[0]["grade"] = 1
    write_jsonl(paths[0], rows)

    message = problems(lambda: data.load_labels(annotations=paths))
    assert "differs from the original annotation" in message


def test_error_messages_do_not_echo_private_values(data):
    data.labels[0]["judgments"][0]["disagreement_rationale"] = 12345678

    assert "12345678" not in problems(data.load_labels)


def test_test_labels_need_the_opt_in(data):
    labels = data.load_labels("test", allow_test=True)

    assert labels.split == "test"
    assert loader.reporting_tier(labels) == "no_primary_comparison"


# ----- clusters --------------------------------------------------------------


def test_clusters_join_questions_that_chain_through_papers(data):
    def question(qid, *papers):
        return loader.FrozenQuestion(
            question_id=qid, question_version="1", question="?",
            question_type="factual", question_writer="w", question_reviewer="r",
            required_paper_ids=list(papers),
        )

    clusters = loader.target_paper_clusters(
        [question("1", "a"), question("2", "b"), question("3", "c"), question("4", "a", "b")]
    )

    assert sorted(sorted(c) for c in clusters) == [["1", "2", "4"], ["3"]]
