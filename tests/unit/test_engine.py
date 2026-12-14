from __future__ import annotations

import math

import pytest

from retrieval_lab.evaluation.engine import (
    aggregate_metrics,
    content_hash,
    evaluate_cutoff_rankings,
    evaluate_ranking,
)
from retrieval_lab.exceptions import EvaluationError


def test_evaluate_cutoff_rankings_rejects_missing_cutoff_ranking() -> None:
    with pytest.raises(EvaluationError, match="cutoff ranking is missing"):
        evaluate_cutoff_rankings(
            query_id="q1",
            retrieved_ids=["a"],
            retrieved_ids_by_cutoff={1: ["a"]},
            relevance_grades={"a": 1},
            top_k=(1, 3),
        )


def test_evaluate_cutoff_rankings_reports_r_precision_from_evidence_ranking() -> None:
    evaluation = evaluate_cutoff_rankings(
        query_id="q1",
        retrieved_ids=["b", "a"],
        retrieved_ids_by_cutoff={1: ["b"], 2: ["b", "a"]},
        relevance_grades={"a": 1, "b": 1},
        top_k=(1, 2),
    )

    assert evaluation.metrics_by_cutoff[1]["r_precision"] == 1.0
    assert evaluation.metrics_by_cutoff[2]["r_precision"] == 1.0


def test_evaluate_ranking_reports_rbp_per_cutoff() -> None:
    evaluation = evaluate_ranking(
        query_id="q1",
        retrieved_ids=["b", "a"],
        relevance_grades={"a": 1, "b": 1},
        top_k=(1, 2),
    )

    # Default persistence 0.95: rank 1 scores 0.05, rank 2 adds 0.05 * 0.95.
    assert evaluation.metrics_by_cutoff[1]["rbp"] == pytest.approx(0.05)
    assert evaluation.metrics_by_cutoff[2]["rbp"] == pytest.approx(0.05 * 1.95)


def test_evaluate_cutoff_rankings_reports_rbp_from_each_cutoff_ranking() -> None:
    evaluation = evaluate_cutoff_rankings(
        query_id="q1",
        retrieved_ids=["b", "a"],
        retrieved_ids_by_cutoff={1: ["b"], 2: ["b"]},
        relevance_grades={"a": 1, "b": 1},
        top_k=(1, 2),
    )

    # The cutoff-2 ranking is shorter than the evidence ranking, so an RBP
    # computed from the evidence ranking (0.05 * 1.95) would differ.
    assert evaluation.metrics_by_cutoff[1]["rbp"] == pytest.approx(0.05)
    assert evaluation.metrics_by_cutoff[2]["rbp"] == pytest.approx(0.05)


def test_evaluate_ranking_reports_err_per_cutoff() -> None:
    evaluation = evaluate_ranking(
        query_id="q1",
        retrieved_ids=["b", "a"],
        relevance_grades={"a": 2, "b": 1},
        top_k=(1, 2),
    )

    # g_max = 2: R(b) = 1/4 at rank 1; R(a) = 3/4 at rank 2, discounted
    # by the 3/4 of users not satisfied at rank 1.
    assert evaluation.metrics_by_cutoff[1]["err"] == pytest.approx(0.25)
    assert evaluation.metrics_by_cutoff[2]["err"] == pytest.approx(0.25 + 0.28125)


def test_evaluate_cutoff_rankings_reports_err_from_each_cutoff_ranking() -> None:
    evaluation = evaluate_cutoff_rankings(
        query_id="q1",
        retrieved_ids=["b", "a"],
        retrieved_ids_by_cutoff={1: ["b"], 2: ["b"]},
        relevance_grades={"a": 2, "b": 1},
        top_k=(1, 2),
    )

    # The cutoff rankings hold only b, so an ERR computed from the
    # evidence ranking (0.25 + 0.75 * 0.75 / 2 at cutoff 2) would differ.
    assert evaluation.metrics_by_cutoff[1]["err"] == pytest.approx(0.25)
    assert evaluation.metrics_by_cutoff[2]["err"] == pytest.approx(0.25)


def test_evaluate_ranking_reports_dcg_per_cutoff() -> None:
    evaluation = evaluate_ranking(
        query_id="q1",
        retrieved_ids=["b", "a"],
        relevance_grades={"a": 2, "b": 1},
        top_k=(1, 2),
    )

    # Gains: b contributes (2**1 - 1) / log2(2) = 1 at rank 1; a adds
    # (2**2 - 1) / log2(3) at rank 2. DCG is not normalized, so the
    # cutoff-2 value exceeds 1.
    assert evaluation.metrics_by_cutoff[1]["dcg"] == pytest.approx(1.0)
    assert evaluation.metrics_by_cutoff[2]["dcg"] == pytest.approx(
        1.0 + 3.0 / math.log2(3)
    )


def test_evaluate_cutoff_rankings_reports_dcg_from_each_cutoff_ranking() -> None:
    evaluation = evaluate_cutoff_rankings(
        query_id="q1",
        retrieved_ids=["b", "a"],
        retrieved_ids_by_cutoff={1: ["b"], 2: ["b"]},
        relevance_grades={"a": 2, "b": 1},
        top_k=(1, 2),
    )

    # The cutoff rankings hold only b, so a DCG computed from the
    # evidence ranking (1 + 3 / log2(3) at cutoff 2) would differ.
    assert evaluation.metrics_by_cutoff[1]["dcg"] == pytest.approx(1.0)
    assert evaluation.metrics_by_cutoff[2]["dcg"] == pytest.approx(1.0)


def test_evaluate_cutoff_rankings_rejects_invalid_evidence_ranking() -> None:
    with pytest.raises(EvaluationError, match="could not be computed"):
        evaluate_cutoff_rankings(
            query_id="q1",
            retrieved_ids=["a", "a"],
            retrieved_ids_by_cutoff={1: ["a"]},
            relevance_grades={"a": 1},
            top_k=(1,),
        )


def test_aggregate_metrics_rejects_empty_evaluations() -> None:
    with pytest.raises(EvaluationError, match="at least one query evaluation"):
        aggregate_metrics([], (1,))


@pytest.mark.parametrize("value", [float("nan"), object()])
def test_content_hash_rejects_unserializable_values(value: object) -> None:
    with pytest.raises(EvaluationError, match="could not be hashed"):
        content_hash(value)  # type: ignore[arg-type]
