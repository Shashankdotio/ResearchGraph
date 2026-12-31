"""Draft question checks. All wording here is invented toy text."""

import json

import pytest

from benchmark import prepare
from benchmark.integrity import REPO_ROOT, DatasetError
from benchmark.questions import DraftSet, check_drafts, load_drafts


def draft(number, kind, papers=("B1",), text=None, **changes):
    if kind == "comparison" and papers == ("B1",):
        papers = ("B1", "B2")
    return {
        "question_id": f"q{number}",
        "question_version": "1",
        "question_type": kind,
        "question": f"Toy question number {number}?" if text is None else text,
        "required_paper_ids": list(papers),
        "source_notes": [{"paper_id": p, "location": "toy"} for p in papers],
        "cautions": [],
        "source_material_needed": None,
        "question_writer": None,
        "question_reviewer": None,
    } | changes


def full_set():
    kinds = ["factual"] * 5 + ["method"] * 5 + ["result"] * 4
    kinds += ["comparison"] * 4 + ["mismatch"] * 2
    return {
        "split": "dev",
        "status": "draft",
        "questions": [draft(i, k) for i, k in enumerate(kinds)],
    }


def check(data, sources=None):
    return check_drafts(DraftSet.model_validate(data), sources)


def test_full_set_passes():
    assert check(full_set()) == []


def test_missing_slot_is_reported():
    data = full_set()
    data["questions"].pop()
    assert check(data) == ["mismatch: 1 slots, wanted 2"]


def test_repeated_id_and_wording_are_reported():
    data = full_set()
    data["questions"][1] = dict(data["questions"][0])
    assert check(data) == ["1 repeated question_id", "1 repeated wording"]


def test_dev_may_not_starve_the_test_split():
    data = full_set()
    for question, paper in zip(data["questions"], ("A1", "A5", "B3", "B4", "B5", "C1", "C2")):
        question["required_paper_ids"] = [paper]
        question["source_notes"] = [{"paper_id": paper, "location": "toy"}]
    assert any("leaving" in p for p in check(data))


@pytest.mark.parametrize("changes", [
    {"required_paper_ids": ["C6"], "source_notes": [{"paper_id": "C6", "location": "x"}]},
    {"required_paper_ids": []},
    {"required_paper_ids": ["B1", "B1"]},
    {"source_notes": []},
    {"required_paper_ids": ["B1", "B2"]},
    {"question_writer": "a", "question_reviewer": "a"},
    {"question": ""},
    {"relevance_grade": 2},
])
def test_bad_factual_draft_is_refused(changes):
    data = full_set()
    data["questions"][0] |= changes
    with pytest.raises(ValueError):
        DraftSet.model_validate(data)


def test_comparison_needs_two_papers():
    with pytest.raises(ValueError):
        DraftSet.model_validate({
            "split": "dev", "status": "draft",
            "questions": [draft(1, "comparison", papers=("B2",))],
        })


def test_blank_slot_naming_its_material_is_allowed():
    data = full_set()
    data["questions"][0] |= {
        "question": "", "required_paper_ids": [], "source_notes": [],
        "source_material_needed": "full text of B1",
    }
    assert check(data) == []


def test_copied_wording_is_reported_without_repeating_it():
    data = full_set()
    data["questions"][0]["question"] = "Does the red fox jump over the lazy dog?"
    sources = {
        "B1": "Here THE red fox, jump over the lazy dog today.",
        "B2": "nothing shared",
    }
    assert check(data, sources) == ["q0: copies wording from B1"]


def test_missing_source_text_is_reported():
    assert "q0: no source text for B1" in check(full_set(), {})


def test_drafts_are_refused_in_a_public_directory():
    # Refused before the file is read, so nothing is written to the repository.
    with pytest.raises(DatasetError, match="private"):
        load_drafts(REPO_ROOT / "docs" / "question_drafts.json")


def test_command_prints_ids_only(tmp_path, capsys):
    path = tmp_path / "dev" / "question_drafts.json"
    path.parent.mkdir()
    path.write_text(json.dumps(full_set()))
    code = prepare.main(["check-drafts", "--split", "dev", "--private-dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert code == 0
    assert "20 slots, 20 drafted" in out
    assert "Toy question" not in out


def test_command_needs_flag_for_test_drafts(tmp_path):
    assert prepare.main(
        ["check-drafts", "--split", "test", "--private-dir", str(tmp_path)]
    ) == 2
