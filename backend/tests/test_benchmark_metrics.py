"""Metrics layer tests.

Everything here is invented. Expected values are worked out by hand in the
comments; no number below is a result of any real system.
"""

import csv
import io
import json
import math
import random

import pytest

from app.services.sparse_search import SparseSearchResult
from benchmark.agreement import annotator_agreement, linear_weighted_kappa
from benchmark.comparison import (
    PrimaryComparison,
    cluster_bootstrap_interval,
    cluster_randomization_test,
    compare,
)
from benchmark.evaluation import ScoredPassage, SystemRun, evaluate, ranked
from benchmark.integrity import DatasetError
from benchmark.loader import Corpus, derive_primary_scoring
from benchmark.metrics import METRIC_NAMES, Judged, score_question
from benchmark.passages import Passage
from benchmark.schema import CorpusManifest, LabeledQuestion, LabelSet

HASH = "0" * 64


def log2(x):
    return math.log2(x)


def score(ranking, judged, required=("A",)):
    """Passage IDs start with their paper's letter, so A1 is in paper A."""
    judged = {k: Judged(*v) for k, v in judged.items()}
    paper_of = {p: p[0] for p in [*ranking, *judged]}
    return score_question(ranking, judged, paper_of, list(required))


# ----- per-question metrics ---------------------------------------------------


def test_perfect_retrieval():
    judged = {"A1": (2, "g1"), "A2": (1, "g2")}
    result = score(["A1", "A2"], judged)

    assert result == {
        **dict.fromkeys(METRIC_NAMES, 1.0),
        "distinct_papers_at_10": 1.0,
    }


def test_zero_relevant_results():
    result = score(["C1", "C2"], {"A1": (2, "g1"), "C1": (0, None)})

    assert result["judged_at_10"] == 0.5
    assert result["distinct_papers_at_10"] == 1.0
    for name in (
        "recall_at_10", "recall_at_20", "ndcg_at_10", "mrr_at_10",
        "recall_at_10_grade2", "paper_coverage_at_10", "all_papers_found_at_10",
    ):
        assert result[name] == 0.0


def test_worked_example():
    # Groups: g1 (grade 2: A1, A2), g2 (grade 1: A3), g3 (grade 2: B1).
    judged = {
        "A1": (2, "g1"), "A2": (2, "g1"), "A3": (1, "g2"),
        "B1": (2, "g3"), "C1": (0, None),
    }
    # Ranks 1-4, then six unjudged passages to rank 10, then B1 at rank 11.
    ranking = ["C1", "A1", "A2", "A3", "C2", "D1", "D2", "D3", "D4", "D5", "B1"]
    result = score(ranking, judged, required=("A", "B"))

    # g1 at rank 2 and g2 at rank 4. A2 repeats g1: no gain, still uses rank 3.
    dcg = 3 / log2(3) + 1 / log2(5)        # 1.892789 + 0.430677 = 2.323466
    ideal = 3 / log2(2) + 3 / log2(3) + 1 / log2(4)    # 3 + 1.892789 + 0.5

    assert result["recall_at_10"] == pytest.approx(2 / 3)
    assert result["recall_at_20"] == 1.0
    assert result["recall_at_10_grade2"] == 0.5
    assert result["ndcg_at_10"] == pytest.approx(dcg / ideal)
    assert result["ndcg_at_10"] == pytest.approx(0.430847, abs=1e-6)
    assert result["mrr_at_10"] == 0.5
    assert result["judged_at_10"] == 0.4                # C1, A1, A2, A3
    assert result["distinct_papers_at_10"] == 3.0       # C, A, D
    assert result["paper_coverage_at_10"] == 0.5        # B1 is at rank 11
    assert result["all_papers_found_at_10"] == 0.0


def test_grade2_recall_ignores_partial_evidence():
    judged = {"A1": (2, "g1"), "A2": (1, "g2"), "A3": (1, "g3")}
    result = score(["A2", "A3"], judged)

    assert result["recall_at_10"] == pytest.approx(2 / 3)
    assert result["recall_at_10_grade2"] == 0.0
    # Partial evidence does not cover a required paper.
    assert result["paper_coverage_at_10"] == 0.0


def test_repeated_group_members_earn_credit_once():
    judged = {"A1": (2, "g1"), "A2": (2, "g1"), "A3": (2, "g2")}
    result = score(["A1", "A2", "A3"], judged)

    assert result["recall_at_10"] == 1.0
    # g2 is first found at rank 3, not rank 2.
    assert result["ndcg_at_10"] == pytest.approx(
        (3 + 3 / log2(4)) / (3 + 3 / log2(3))
    )


def test_group_is_found_through_any_member():
    result = score(["A2"], {"A1": (2, "g1"), "A2": (2, "g1")})

    assert result["recall_at_10"] == 1.0
    assert result["paper_coverage_at_10"] == 1.0


def test_several_groups_in_one_paper_and_duplicate_papers():
    judged = {"A1": (2, "g1"), "A2": (2, "g2"), "A3": (2, "g3"), "A4": (2, "g4")}
    result = score(["A1", "A2", "A3"], judged)

    assert result["recall_at_10"] == 0.75
    assert result["distinct_papers_at_10"] == 1.0
    assert result["paper_coverage_at_10"] == 1.0


def test_several_required_papers():
    judged = {"A1": (2, "g1"), "B1": (2, "g2"), "C1": (2, "g3"), "D1": (2, "g4")}
    result = score(["A1", "B1"], judged, required=("A", "B", "C"))

    assert result["paper_coverage_at_10"] == pytest.approx(2 / 3)
    assert result["all_papers_found_at_10"] == 0.0

    # D is relevant but not required, so it does not affect coverage.
    result = score(["A1", "B1", "C1"], judged, required=("A", "B", "C"))
    assert result["all_papers_found_at_10"] == 1.0
    assert result["recall_at_10"] == 0.75


def test_fewer_than_ten_results():
    result = score(["A1", "C1", "C2"], {"A1": (2, "g1"), "C1": (0, None)})

    assert result["judged_at_10"] == pytest.approx(2 / 3)
    assert result["recall_at_20"] == 1.0


def test_no_results():
    result = score([], {"A1": (2, "g1")})

    assert result["judged_at_10"] == 1.0
    assert result["recall_at_20"] == 0.0
    assert result["distinct_papers_at_10"] == 0.0


def test_cutoff_boundaries():
    judged = {"A1": (2, "g1")}
    fillers = [f"C{i}" for i in range(30)]

    at_10 = score([*fillers[:9], "A1"], judged)
    at_11 = score([*fillers[:10], "A1"], judged)
    at_21 = score([*fillers[:20], "A1"], judged)

    assert (at_10["recall_at_10"], at_10["mrr_at_10"]) == (1.0, 0.1)
    assert at_10["ndcg_at_10"] == pytest.approx(1 / log2(11))
    assert (at_11["recall_at_10"], at_11["mrr_at_10"], at_11["recall_at_20"]) == (0, 0, 1)
    assert at_21["recall_at_20"] == 0.0


def test_more_relevant_groups_than_the_cutoff():
    judged = {f"A{i}": (2, f"g{i}") for i in range(12)}
    result = score([f"A{i}" for i in range(12)], judged)

    assert result["recall_at_10"] == pytest.approx(10 / 12)
    assert result["recall_at_20"] == 1.0
    assert result["ndcg_at_10"] == pytest.approx(1.0)    # ideal is cut at 10 too


@pytest.mark.parametrize("ranking, judged", [
    (["A1", "A1"], {"A1": (2, "g1")}),           # repeated passage
    (["A1"], {"A1": (0, None)}),                 # nothing relevant judged
    (["A1"], {"A1": (1, "g1")}),                 # no grade-2 group
    (["A1"], {"A1": (2, None)}),                 # positive without a group
])
def test_unscorable_input(ranking, judged):
    with pytest.raises(ValueError):
        score(ranking, judged)


# ----- synthetic corpus and labels --------------------------------------------


def make_corpus(ids):
    passages = {
        i: Passage(i, i[0:3], HASH, 1, 0, 1, HASH, "x") for i in ids
    }
    manifest = CorpusManifest.model_validate({
        "corpus_version": "v1",
        "corpus_hash": HASH,
        "extraction": {
            "pymupdf_version": "0", "extractor_commit": "0",
            "max_chars": 10, "overlap": 0,
        },
        "papers": [{
            "paper_id": "p01", "title": "t", "doi": "10.0000/x", "openalex_id": None,
            "license_id": "CC0-1.0", "license_url": "u", "source_url": "u",
            "retrieval_date": "2026-01-01", "pdf_sha256": HASH, "page_count": 1,
            "rights_review_status": "pending", "rights_reviewer": None,
            "rights_review_date": None, "license_evidence_source": "synthetic",
        }],
    }, strict=False)
    return Corpus(manifest, {}, passages, ())


def judgment(passage_id, grade, group=None, second=None):
    agreed = second is None or second == grade
    return {
        "passage_id": passage_id,
        "annotations": [
            {"annotator": "one", "grade": grade},
            {"annotator": "two", "grade": grade if agreed else second},
        ],
        "resolution_status": "agreed" if agreed else "unresolved",
        "adjudicated_grade": grade if agreed else None,
        "adjudicator": None,
        "disagreement_rationale": None if agreed else "synthetic",
        "evidence_group": group if agreed else None,
    }


def question(corpus, qid, required, judgments):
    record = LabeledQuestion.model_validate({
        "question_id": qid, "question_version": "1", "question": f"ILLUSTRATIVE {qid}?",
        "question_type": "factual", "question_writer": "w", "question_reviewer": "r",
        "required_paper_ids": required, "positive_paper_ids": [],
        "primary_scoring": {
            "status": "included", "reasons": [], "unresolved_passage_ids": [],
            "missing_paper_ids": [], "ungrouped_passage_ids": [],
        },
        "grouping_status": "joint", "judgments": judgments,
    })
    return record.model_copy(
        update={"primary_scoring": derive_primary_scoring(record, corpus)}
    )


def label_set(questions, split="test"):
    return LabelSet(
        benchmark_version="b1", corpus_version="v1", corpus_hash=HASH,
        question_set_version="q1", annotation_version="a1", label_version="l1",
        split=split, questions=questions,
    )


def run(labels, rankings, system="bm25", profile="standard"):
    """rankings: question_id to passage IDs, best first."""
    return SystemRun(
        system=system, profile=profile, split=labels.split, corpus_hash=HASH,
        question_set_version="q1",
        rankings={
            qid: [ScoredPassage(p, 100.0 - n) for n, p in enumerate(ids)]
            for qid, ids in rankings.items()
        },
    )


@pytest.fixture
def small():
    """q1 scored, q2 scored (two papers), q3 unresolved, q4 nothing relevant."""
    corpus = make_corpus(["p01-hit", "p01-miss", "p02-hit", "p03-hit", "p04-new"])
    labels = label_set([
        question(corpus, "q1", ["p01"], [
            judgment("p01-hit", 2, "g1"), judgment("p01-miss", 0),
        ]),
        question(corpus, "q2", ["p01", "p02"], [
            judgment("p01-hit", 2, "g1"), judgment("p02-hit", 2, "g2"),
        ]),
        question(corpus, "q3", ["p03"], [judgment("p03-hit", 2, second=1)]),
        question(corpus, "q4", ["p03"], [judgment("p01-miss", 0)]),
    ])
    rankings = {
        "q1": ["p01-miss", "p01-hit"],
        "q2": ["p01-hit"],
        "q3": ["p03-hit"],
        "q4": ["p01-miss"],
    }
    return corpus, labels, rankings


def test_aggregation_and_exclusions(small):
    corpus, labels, rankings = small
    result = evaluate(run(labels, rankings), corpus, labels)

    # q1: recall 1, MRR 1/2. q2: recall 1/2, MRR 1. Macro-average of the two.
    assert result.metrics["recall_at_10"] == 0.75
    assert result.metrics["mrr_at_10"] == 0.75
    assert result.multi_paper_metrics["recall_at_10"] == 0.5
    assert result.multi_paper_metrics["all_papers_found_at_10"] == 0.0

    summary = result.scoring_summary()
    assert summary["eligible_questions"] == 2
    assert summary["excluded_question_count"] == 2
    assert summary["unresolved_judgments"] == 1
    assert [(e["question_id"], e["reasons"]) for e in summary["excluded_questions"]] == [
        ("q3", ["unresolved_judgment", "missing_required_evidence"]),
        ("q4", ["missing_required_evidence"]),
    ]
    # q1 and q2 share p01: one cluster.
    assert result.clusters == (("q1", "q2"),)

    q3 = result.questions[2]
    assert q3.metrics is None and [r.passage_id for r in q3.ranking] == ["p03-hit"]


def test_no_eligible_questions(small):
    corpus, labels, _ = small
    only = label_set(labels.questions[2:])
    result = evaluate(run(only, {"q3": [], "q4": []}), corpus, only)

    assert result.metrics == dict.fromkeys(METRIC_NAMES)
    assert result.reporting_tier == "no_primary_comparison"
    assert result.status == "exploratory"


def test_unjudged_passages_are_listed_and_stay_in_the_ranking(small):
    corpus, labels, rankings = small
    rankings["q1"] = ["p04-new", "p01-hit"]
    result = evaluate(run(labels, rankings), corpus, labels)
    q1 = result.questions[0]

    assert q1.unjudged_passage_ids == ("p04-new",)
    assert q1.metrics["mrr_at_10"] == 0.5
    assert q1.metrics["judged_at_10"] == 0.5
    assert result.scoring_summary()["questions_with_unjudged_passages"] == 1
    assert any("unjudged" in r for r in result.status_reasons)


def test_ties_are_broken_by_passage_id(small):
    corpus, labels, rankings = small
    tied = run(labels, rankings)
    tied.rankings["q1"] = [ScoredPassage("p01-miss", 1.0), ScoredPassage("p01-hit", 1.0)]
    result = evaluate(tied, corpus, labels)

    # "p01-hit" sorts before "p01-miss".
    assert [r.passage_id for r in result.questions[0].ranking] == ["p01-hit", "p01-miss"]
    assert result.questions[0].metrics["mrr_at_10"] == 1.0


def test_input_order_does_not_change_the_output(small):
    corpus, labels, rankings = small
    first = run(labels, rankings)
    shuffled = SystemRun(**{
        **vars(first),
        "rankings": {
            qid: list(reversed(results))
            for qid, results in reversed(list(first.rankings.items()))
        },
    })

    assert evaluate(first, corpus, labels).to_json() == (
        evaluate(shuffled, corpus, labels).to_json()
    )


def test_accepts_sparse_retriever_results():
    results = [SparseSearchResult("b", 1.0, 2), SparseSearchResult("a", 2.0, 1)]

    assert ranked(results) == (ScoredPassage("a", 2.0), ScoredPassage("b", 1.0))


def test_json_and_csv_export(small):
    corpus, labels, rankings = small
    result = evaluate(run(labels, rankings), corpus, labels)

    exported = json.loads(result.to_json())
    assert exported["metrics"]["recall_at_10"] == 0.75
    assert exported["retrieval_config"] == {"profile": "standard"}
    assert exported["per_question"][2]["metrics"] is None

    rows = list(csv.DictReader(io.StringIO(result.to_csv())))
    assert [r["question_id"] for r in rows] == ["q1", "q2", "q3", "q4"]
    assert rows[1]["recall_at_10"] == "0.5"
    assert rows[2]["recall_at_10"] == ""
    assert rows[2]["exclusion_reasons"] == "unresolved_judgment;missing_required_evidence"


@pytest.mark.parametrize("change, message", [
    ({"system": "tfidf"}, "unknown system"),
    ({"profile": "custom"}, "unknown profile"),
    ({"split": "dev"}, "disagree on split"),
    ({"corpus_hash": "1" * 64}, "disagree on corpus_hash"),
    ({"question_set_version": "q2"}, "disagree on question_set_version"),
])
def test_invalid_run_header(small, change, message):
    corpus, labels, rankings = small
    bad = SystemRun(**{**vars(run(labels, rankings)), **change})

    with pytest.raises(DatasetError, match=message):
        evaluate(bad, corpus, labels)


@pytest.mark.parametrize("results, message", [
    ([ScoredPassage("zzz", 1.0)], "not a passage"),
    ([ScoredPassage("p01-hit", 1.0)] * 2, "returned twice"),
    ([ScoredPassage("p01-hit", float("nan"))], "finite number"),
    ([ScoredPassage("p01-hit", float("inf"))], "finite number"),
    ([ScoredPassage("p01-hit", "1")], "finite number"),
])
def test_invalid_rankings(small, results, message):
    corpus, labels, rankings = small
    bad = run(labels, rankings)
    bad.rankings["q1"] = results

    with pytest.raises(DatasetError, match=message):
        evaluate(bad, corpus, labels)


def test_incomplete_and_extra_rankings(small):
    corpus, labels, rankings = small

    missing = {k: v for k, v in rankings.items() if k != "q3"}
    with pytest.raises(DatasetError, match="q3: no ranking"):
        evaluate(run(labels, missing), corpus, labels)

    with pytest.raises(DatasetError, match="not in the labels"):
        evaluate(run(labels, {**rankings, "q9": []}), corpus, labels)


def test_stale_primary_scoring_is_rejected(small):
    corpus, labels, rankings = small
    included = labels.questions[0].primary_scoring
    forged = label_set([
        q.model_copy(update={"primary_scoring": included}) if q.question_id == "q4" else q
        for q in labels.questions
    ])

    with pytest.raises(DatasetError, match="primary_scoring"):
        evaluate(run(forged, rankings), corpus, forged)


def test_generator_rankings_are_read_once(small):
    corpus, labels, rankings = small
    lazy = run(labels, rankings)
    lazy.rankings["q1"] = (r for r in lazy.rankings["q1"])

    assert evaluate(lazy, corpus, labels).metrics["recall_at_10"] == 0.75


def test_questions_over_the_cutoff_are_counted():
    ids = [f"p01-{i:02}" for i in range(12)]
    corpus = make_corpus(ids)
    labels = label_set([question(
        corpus, "q1", ["p01"], [judgment(i, 2, i) for i in ids]
    )])
    result = evaluate(run(labels, {"q1": ids}), corpus, labels)
    summary = result.scoring_summary()

    assert summary["questions_over_10_relevant_groups"] == 1
    assert summary["questions_over_20_relevant_groups"] == 0
    assert result.metrics["recall_at_10"] == pytest.approx(10 / 12)


# ----- uncertainty ------------------------------------------------------------


def test_randomization_hand_calculated():
    # Totals 2, 0.5, 0; observed 2.5. Of 8 sign patterns, the 4 where the first
    # two signs match reach 2.5.
    assert cluster_randomization_test([[1, 1], [0.5], [0]], seed=0) == (0.5, "exact")
    # Four one-question clusters: only all-plus and all-minus, 2 of 16.
    assert cluster_randomization_test([[1]] * 4, seed=0) == (0.125, "exact")
    # The same four differences in one cluster can only be swapped together.
    assert cluster_randomization_test([[1, 1, 1, 1]], seed=0) == (1.0, "exact")


def test_randomization_monte_carlo_is_reproducible():
    clusters = [[0.1 * i] for i in range(1, 18)]
    p, method = cluster_randomization_test(clusters, seed=7)

    assert method == "monte_carlo"
    assert 0 < p < 0.01
    assert cluster_randomization_test(clusters, seed=7) == (p, method)


def test_bootstrap_resamples_whole_clusters():
    # Two clusters: resampled means are 0 or 1 (each 1/4) or the pooled mean.
    assert cluster_bootstrap_interval([[1], [0]], seed=1) == (0.0, 1.0)
    assert cluster_bootstrap_interval([[1, 1, 1], [0]], seed=1) == (0.0, 1.0)
    assert cluster_bootstrap_interval([[0.25, 0.25], [0.25]], seed=1) == (0.25, 0.25)
    assert cluster_bootstrap_interval([[1, 0, 1]], seed=1) is None


def test_bootstrap_is_reproducible():
    rng = random.Random(3)
    clusters = [[rng.random() for _ in range(3)] for _ in range(12)]
    first = cluster_bootstrap_interval(clusters, seed=5, resamples=500)

    assert cluster_bootstrap_interval(clusters, seed=5, resamples=500) == first
    assert cluster_bootstrap_interval(clusters, seed=6, resamples=500) != first


def paired(split="test", clusters=10, questions=20):
    """System a always finds the evidence; system b never does."""
    ids = [f"p{n:02}-{kind}" for n in range(clusters) for kind in ("hit", "miss")]
    corpus = make_corpus(ids)
    names = [f"q{i:02}" for i in range(questions)]
    papers = {name: f"p{i % clusters:02}" for i, name in enumerate(names)}
    labels = label_set([
        question(corpus, name, [paper], [
            judgment(f"{paper}-hit", 2, "g1"), judgment(f"{paper}-miss", 0),
        ])
        for name, paper in papers.items()
    ], split)
    a = run(labels, {n: [f"{p}-hit"] for n, p in papers.items()}, "bm25")
    b = run(labels, {n: [f"{p}-miss"] for n, p in papers.items()}, "bge")
    return evaluate(a, corpus, labels), evaluate(b, corpus, labels)


DECLARED = [PrimaryComparison("bge", "bm25")]


def test_primary_tier_comparison():
    a, b = paired()
    result = compare(a, b, declared=DECLARED)

    assert a.status == "official" and a.reporting_tier == "primary"
    assert result.mean_difference == 1.0
    assert result.interval == (1.0, 1.0)
    assert result.cluster_sizes == (2,) * 10
    # Ten clusters: only all-kept and all-swapped are as extreme.
    assert (result.p_value, result.test_method) == (2 / 1024, "exact")
    assert result == compare(a, b, declared=DECLARED)


def test_no_test_without_declaration_or_on_secondary_metrics():
    a, b = paired()

    assert compare(a, b).p_value is None
    assert compare(a, b, metric="ndcg_at_10", declared=DECLARED).p_value is None
    api_only = [PrimaryComparison("bge", "bm25", "api_parity")]
    assert compare(a, b, declared=api_only).p_value is None


def test_exploratory_tier_has_interval_but_no_test():
    a, b = paired(clusters=4)
    result = compare(a, b, declared=DECLARED)

    assert result.reporting_tier == "exploratory"
    assert result.interval == (1.0, 1.0) and result.p_value is None
    assert result.cluster_count == 4
    assert any("Few clusters" in c for c in result.caveats)


def test_too_few_questions_gives_differences_only():
    a, b = paired(clusters=9, questions=9)
    result = compare(a, b, declared=DECLARED)

    assert result.mean_difference == 1.0
    assert result.interval is None and result.p_value is None


def test_development_split_has_no_test():
    a, b = paired(split="dev")
    result = compare(a, b, declared=DECLARED)

    assert result.p_value is None and result.reporting_tier is None
    assert a.status == "exploratory"


@pytest.mark.parametrize("field, value", [
    ("profile", "api_parity"), ("label_version", "l2"), ("split", "dev"),
])
def test_mismatched_results_are_not_compared(field, value):
    a, b = paired()
    changed = type(b)(**{**vars(b), field: value})

    with pytest.raises(DatasetError, match=field):
        compare(a, changed)


# ----- agreement --------------------------------------------------------------


def test_linear_weighted_kappa_hand_calculated():
    # Rows 3, 2, 1; columns 2, 2, 2. Observed weighted count 2, expected 32.
    # kappa = 1 - 2 * 6 / 32 = 0.625
    table = [[2, 1, 0], [0, 1, 1], [0, 0, 1]]

    assert linear_weighted_kappa(table) == 0.625
    assert linear_weighted_kappa([[5, 0, 0], [0, 0, 0], [0, 0, 0]]) is None
    assert linear_weighted_kappa([[0] * 3] * 3) is None


def test_agreement_uses_original_grades(small):
    _, labels, _ = small
    result = annotator_agreement(labels)

    assert result.annotators == ("one", "two")
    assert result.table == ((2, 0, 0), (0, 0, 0), (0, 1, 3))
    assert result.judgments == 6
