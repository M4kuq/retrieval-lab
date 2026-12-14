from __future__ import annotations

import math
import random

import pytest

from retrieval_lab.metrics import (
    average_precision_at_k,
    discounted_cumulative_gain_at_k,
    expected_reciprocal_rank_at_k,
    f1_at_k,
    hit_rate_at_k,
    ndcg_at_k,
    precision_at_k,
    r_precision,
    rank_biased_precision,
    recall_at_k,
    reciprocal_rank,
)

RETRIEVED = ("d3", "d1", "d2", "d4")
RELEVANT = frozenset({"d1", "d2"})


def test_binary_metrics_match_hand_calculated_example() -> None:
    assert hit_rate_at_k(RETRIEVED, RELEVANT, 1) == 0.0
    assert hit_rate_at_k(RETRIEVED, RELEVANT, 3) == 1.0
    assert recall_at_k(RETRIEVED, RELEVANT, 3) == 1.0
    assert precision_at_k(RETRIEVED, RELEVANT, 3) == pytest.approx(2 / 3)
    assert reciprocal_rank(RETRIEVED, RELEVANT) == 0.5
    assert reciprocal_rank(RETRIEVED, RELEVANT, 1) == 0.0
    assert average_precision_at_k(RETRIEVED, RELEVANT, 3) == pytest.approx(7 / 12)


def test_f1_matches_hand_calculated_example() -> None:
    # At k=3: precision 2/3, recall 1.0, so F1 = 2 * (2/3) / (2/3 + 1) = 0.8.
    assert f1_at_k(RETRIEVED, RELEVANT, 3) == pytest.approx(0.8)
    assert f1_at_k(RETRIEVED, RELEVANT, 1) == 0.0


def test_f1_is_zero_when_precision_and_recall_are_both_zero() -> None:
    assert f1_at_k(("x", "y"), frozenset({"a"}), 2) == 0.0
    assert f1_at_k((), frozenset({"a"}), 2) == 0.0


def test_f1_agrees_with_precision_and_recall() -> None:
    for retrieved, relevant, _, k in _generated_cases():
        precision = precision_at_k(retrieved, relevant, k)
        recall = recall_at_k(retrieved, relevant, k)
        expected = (
            0.0
            if precision + recall == 0.0
            else 2.0 * precision * recall / (precision + recall)
        )
        assert f1_at_k(retrieved, relevant, k) == pytest.approx(expected)
        assert 0.0 <= f1_at_k(retrieved, relevant, k) <= 1.0


def test_r_precision_matches_hand_calculated_example() -> None:
    # R = 2, so only the first two results count: d3 (miss), d1 (hit).
    assert r_precision(RETRIEVED, RELEVANT) == pytest.approx(0.5)
    assert r_precision(("d1", "d2"), RELEVANT) == 1.0
    assert r_precision(("x", "y"), RELEVANT) == 0.0


def test_r_precision_counts_missing_positions_as_non_relevant() -> None:
    assert r_precision(("d1",), frozenset({"d1", "d2", "d3"})) == pytest.approx(1 / 3)
    assert r_precision((), frozenset({"d1"})) == 0.0


def test_r_precision_agrees_with_precision_and_recall_at_r() -> None:
    for retrieved, relevant, _, _ in _generated_cases():
        r = len(relevant)
        assert r_precision(retrieved, relevant) == pytest.approx(
            precision_at_k(retrieved, relevant, r)
        )
        assert r_precision(retrieved, relevant) == pytest.approx(
            recall_at_k(retrieved, relevant, r)
        )
        assert 0.0 <= r_precision(retrieved, relevant) <= 1.0


def test_r_precision_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        r_precision(("a",), set())
    with pytest.raises(ValueError, match="must be unique"):
        r_precision(("a", "a"), {"a"})
    with pytest.raises(ValueError, match="non-empty strings"):
        r_precision(("a",), {""})


def test_rank_biased_precision_matches_hand_calculated_example() -> None:
    # (1 - 0.5) * (1 + 0 + 0.5**2) = 0.625: hits at ranks 1 and 3.
    result = rank_biased_precision(("a", "b", "c"), {"a", "c"}, 3, p=0.5)
    assert result == pytest.approx(0.625)
    assert rank_biased_precision(("x", "y"), {"a"}, 2, p=0.5) == 0.0
    assert rank_biased_precision(("a",), {"a"}, 1, p=0.5) == pytest.approx(0.5)


def test_rank_biased_precision_uses_default_persistence() -> None:
    # Default p = 0.95: a single hit at rank 1 scores 1 - 0.95.
    assert rank_biased_precision(("a", "b"), {"a"}, 2) == pytest.approx(0.05)
    assert rank_biased_precision(("b", "a"), {"a"}, 2) == pytest.approx(0.05 * 0.95)


def test_rank_biased_precision_never_exceeds_one() -> None:
    # With p = 0.09 and twenty hits the unclamped sum rounds to
    # 1.0000000000000002; the metric contract caps the value at 1.0.
    identifiers = tuple(f"d{index}" for index in range(20))
    result = rank_biased_precision(identifiers, frozenset(identifiers), 20, p=0.09)
    assert result == 1.0


def test_expected_reciprocal_rank_matches_hand_calculated_example() -> None:
    # Grades {a: 3, b: 1}: g_max = 3, so R(a) = 7/8 and R(b) = 1/8.
    # ERR@3 for [x, a, b] = 0 + (7/8)/2 + (1/8)(1 - 7/8)/3.
    result = expected_reciprocal_rank_at_k(("x", "a", "b"), {"a": 3, "b": 1}, 3)
    assert result == pytest.approx(7 / 16 + 1 / 192)
    assert expected_reciprocal_rank_at_k(("a",), {"a": 3, "b": 1}, 1) == (
        pytest.approx(7 / 8)
    )


def test_expected_reciprocal_rank_cascade_discounts_later_ranks() -> None:
    # A top-grade hit at rank 1 leaves only 1 - 7/8 of users for rank 2.
    result = expected_reciprocal_rank_at_k(("a", "b"), {"a": 3, "b": 3}, 2)
    assert result == pytest.approx(7 / 8 + (1 / 8) * (7 / 8) / 2)


def test_expected_reciprocal_rank_accumulates_continuation_over_three_hits() -> None:
    # R = 1/2 at every rank: 1/2 + (1/2)(1/2)/2 + (1/2)(1/2)(1/2)/3.
    result = expected_reciprocal_rank_at_k(("a", "b", "c"), {"a": 1, "b": 1, "c": 1}, 3)
    assert result == pytest.approx(1 / 2 + 1 / 8 + 1 / 24)


def test_expected_reciprocal_rank_preserves_tiny_positive_grades() -> None:
    result = expected_reciprocal_rank_at_k(("a",), {"a": 1e-16, "b": 1}, 1)
    assert result == pytest.approx(3.4657359027997265e-17, abs=0.0)
    assert result > 0.0


def test_expected_reciprocal_rank_stays_monotonic_for_large_grades() -> None:
    # expm1/pow rounding makes R(54) evaluate to 1.000000000000001
    # unclamped; the clamped probability keeps ERR non-decreasing.
    grades = {"a": 54, "b": 54}
    at_2 = expected_reciprocal_rank_at_k(("x", "a"), grades, 2)
    at_3 = expected_reciprocal_rank_at_k(("x", "a", "b"), grades, 3)
    assert at_2 == pytest.approx(0.5)
    assert at_3 == pytest.approx(0.5)
    assert at_3 >= at_2


def test_expected_reciprocal_rank_is_zero_without_a_graded_hit() -> None:
    assert expected_reciprocal_rank_at_k(("x", "y"), {"a": 1}, 2) == 0.0
    assert expected_reciprocal_rank_at_k((), {"a": 1}, 2) == 0.0


def test_expected_reciprocal_rank_counts_missing_positions_as_grade_zero() -> None:
    # k may exceed the ranking length; missing positions contribute nothing.
    assert expected_reciprocal_rank_at_k(("a",), {"a": 1}, 5) == pytest.approx(0.5)
    assert expected_reciprocal_rank_at_k(("a",), {"a": 1}, 1) == pytest.approx(0.5)


def test_expected_reciprocal_rank_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        expected_reciprocal_rank_at_k(("a",), {}, 1)
    with pytest.raises(ValueError, match="positive value"):
        expected_reciprocal_rank_at_k(("a",), {"a": 0}, 1)
    with pytest.raises(ValueError, match="must be unique"):
        expected_reciprocal_rank_at_k(("a", "a"), {"a": 1}, 1)
    with pytest.raises(ValueError, match="positive integer"):
        expected_reciprocal_rank_at_k(("a",), {"a": 1}, 0)
    with pytest.raises(ValueError, match="too large"):
        expected_reciprocal_rank_at_k(("a",), {"a": 1024.0}, 1)


def test_discounted_cumulative_gain_matches_hand_calculated_example() -> None:
    # Gains are 2**3 - 1 = 7 for a and 2**1 - 1 = 1 for b, discounted by
    # log2(rank + 1): [x, a, b] gives 0 + 7 / log2(3) + 1 / log2(4).
    result = discounted_cumulative_gain_at_k(("x", "a", "b"), {"a": 3, "b": 1}, 3)
    assert result == pytest.approx(7 / math.log2(3) + 0.5)
    assert discounted_cumulative_gain_at_k(("a",), {"a": 3, "b": 1}, 1) == (
        pytest.approx(7.0)
    )


def test_discounted_cumulative_gain_is_not_bounded_by_one() -> None:
    # A single grade-3 hit at rank 1 already scores 7.0; DCG shares the
    # nDCG numerator, so its scale depends on the grades and cutoff.
    assert discounted_cumulative_gain_at_k(("a", "b"), {"a": 3, "b": 3}, 2) == (
        pytest.approx(7.0 + 7.0 / math.log2(3))
    )


def test_discounted_cumulative_gain_matches_ndcg_times_ideal_dcg() -> None:
    grades = {"a": 3, "b": 1, "c": 2}
    retrieved = ("x", "a", "b")
    ideal_dcg = 7.0 + 3.0 / math.log2(3) + 1.0 / math.log2(4)
    assert discounted_cumulative_gain_at_k(retrieved, grades, 3) == pytest.approx(
        ndcg_at_k(retrieved, grades, 3) * ideal_dcg
    )


def test_discounted_cumulative_gain_is_zero_without_a_graded_hit() -> None:
    assert discounted_cumulative_gain_at_k(("x", "y"), {"a": 1}, 2) == 0.0
    assert discounted_cumulative_gain_at_k((), {"a": 1}, 2) == 0.0


def test_discounted_cumulative_gain_counts_missing_positions_as_grade_zero() -> None:
    # k may exceed the ranking length; missing positions contribute nothing.
    assert discounted_cumulative_gain_at_k(("a",), {"a": 1}, 5) == pytest.approx(1.0)
    assert discounted_cumulative_gain_at_k(("a",), {"a": 1}, 1) == pytest.approx(1.0)


def test_discounted_cumulative_gain_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        discounted_cumulative_gain_at_k(("a",), {}, 1)
    with pytest.raises(ValueError, match="positive value"):
        discounted_cumulative_gain_at_k(("a",), {"a": 0}, 1)
    with pytest.raises(ValueError, match="must be unique"):
        discounted_cumulative_gain_at_k(("a", "a"), {"a": 1}, 1)
    with pytest.raises(ValueError, match="positive integer"):
        discounted_cumulative_gain_at_k(("a",), {"a": 1}, 0)
    with pytest.raises(ValueError, match="too large"):
        discounted_cumulative_gain_at_k(("a",), {"a": 1024.0}, 1)


def test_rank_biased_precision_counts_missing_positions_as_non_relevant() -> None:
    assert rank_biased_precision(("a",), {"a"}, 3, p=0.5) == pytest.approx(0.5)
    assert rank_biased_precision((), {"a"}, 3, p=0.5) == 0.0


def test_rank_biased_precision_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        rank_biased_precision(("a",), set(), 1)
    with pytest.raises(ValueError, match="must be unique"):
        rank_biased_precision(("a", "a"), {"a"}, 1)
    with pytest.raises(ValueError, match="positive integer"):
        rank_biased_precision(("a",), {"a"}, 0)
    for invalid_p in (0.0, 1.0, -0.5, 1.5, True, 10**400, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="greater than 0 and less than 1"):
            rank_biased_precision(("a",), {"a"}, 1, p=invalid_p)


def test_precision_counts_missing_positions_as_non_relevant() -> None:
    assert precision_at_k(("d1",), frozenset({"d1"}), 3) == pytest.approx(1 / 3)


def test_average_precision_uses_minimum_of_relevant_count_and_k() -> None:
    retrieved = ("d1", "d2", "x")
    relevant = frozenset({"d1", "d2", "d3", "d4"})
    assert average_precision_at_k(retrieved, relevant, 2) == 1.0


def test_ndcg_matches_hand_calculated_graded_example() -> None:
    relevance = {"d1": 3, "d2": 1}
    observed_dcg = 7 / math.log2(3) + 1 / math.log2(4)
    ideal_dcg = 7 / math.log2(2) + 1 / math.log2(3)
    assert ndcg_at_k(RETRIEVED, relevance, 3) == pytest.approx(observed_dcg / ideal_dcg)


def test_ndcg_is_one_for_ideal_ranking_and_zero_for_no_hits() -> None:
    relevance = {"high": 3, "low": 1}
    assert ndcg_at_k(("high", "low"), relevance, 2) == 1.0
    assert ndcg_at_k(("x", "y"), relevance, 2) == 0.0


@pytest.mark.parametrize(
    ("retrieved", "relevance", "k"),
    [
        ((), {"a": 1}, 1),
        (("a",), {"a": 1}, 5),
        (("x", "low", "high"), {"high": 3, "low": 1}, 3),
        (("medium", "x", "high"), {"high": 3, "medium": 2}, 2),
    ],
)
def test_ndcg_remains_between_zero_and_one_for_multiple_rankings(
    retrieved: tuple[str, ...], relevance: dict[str, int], k: int
) -> None:
    assert 0.0 <= ndcg_at_k(retrieved, relevance, k) <= 1.0


@pytest.mark.parametrize(
    "retrieved,relevant",
    [
        ((), frozenset({"a"})),
        (("x",), frozenset({"a"})),
        (("a",), frozenset({"a"})),
        (("x", "a", "b"), frozenset({"a", "b"})),
    ],
)
def test_normalized_binary_metrics_remain_between_zero_and_one(
    retrieved: tuple[str, ...], relevant: frozenset[str]
) -> None:
    values = (
        hit_rate_at_k(retrieved, relevant, 3),
        recall_at_k(retrieved, relevant, 3),
        precision_at_k(retrieved, relevant, 3),
        reciprocal_rank(retrieved, relevant, 3),
        average_precision_at_k(retrieved, relevant, 3),
    )
    assert all(0.0 <= value <= 1.0 for value in values)


def test_recall_is_monotonic_as_cutoff_increases() -> None:
    retrieved = ("x", "a", "y", "b")
    relevant = frozenset({"a", "b"})
    recalls = [recall_at_k(retrieved, relevant, k) for k in range(1, 5)]
    hit_rates = [hit_rate_at_k(retrieved, relevant, k) for k in range(1, 5)]
    assert recalls == sorted(recalls)
    assert hit_rates == sorted(hit_rates)


def test_metrics_reject_a_single_string_instead_of_an_identifier_sequence() -> None:
    with pytest.raises(ValueError, match="sequence, not a string"):
        recall_at_k("abc", {"abc"}, 1)
    with pytest.raises(ValueError, match="collection, not a string"):
        recall_at_k(("abc",), "abc", 1)


@pytest.mark.parametrize("identifier", ["", 1])
def test_metrics_reject_invalid_retrieved_identifiers(identifier: object) -> None:
    with pytest.raises(ValueError, match="non-empty strings"):
        recall_at_k((identifier,), {"a"}, 1)  # type: ignore[arg-type]


def test_metrics_reject_duplicate_or_invalid_relevant_identifiers() -> None:
    with pytest.raises(ValueError, match="must be unique"):
        recall_at_k(("a",), ["a", "a"], 1)
    with pytest.raises(ValueError, match="non-empty strings"):
        recall_at_k(("a",), {""}, 1)
    with pytest.raises(ValueError, match="non-empty strings"):
        recall_at_k(("a",), [["a"]], 1)  # type: ignore[list-item]


def test_metrics_materialize_a_one_shot_relevant_iterable() -> None:
    assert recall_at_k(("a",), iter(["a", "b"]), 1) == 0.5
    with pytest.raises(ValueError, match="must be unique"):
        recall_at_k(("a",), iter(["a", "a"]), 1)


@pytest.mark.parametrize("relevant", [["", ""], [1, 1]])
def test_metrics_report_invalid_before_duplicate_relevant_identifiers(
    relevant: list[object],
) -> None:
    with pytest.raises(ValueError, match="non-empty strings"):
        recall_at_k(("a",), relevant, 1)  # type: ignore[arg-type]


class _UnhashableString(str):
    __hash__ = None  # type: ignore[assignment]


def test_metrics_reject_unhashable_string_identifiers() -> None:
    with pytest.raises(ValueError, match="non-empty strings"):
        recall_at_k((_UnhashableString("a"),), {"a"}, 1)
    with pytest.raises(ValueError, match="non-empty strings"):
        recall_at_k(("a",), [_UnhashableString("a")], 1)


@pytest.mark.parametrize(
    "metric", [hit_rate_at_k, recall_at_k, precision_at_k, f1_at_k]
)
@pytest.mark.parametrize("k", [0, -1, True, 1.5])
def test_binary_metric_rejects_invalid_cutoff(metric: object, k: object) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        metric(("a",), {"a"}, k)  # type: ignore[operator]


@pytest.mark.parametrize(
    "metric",
    [
        hit_rate_at_k,
        recall_at_k,
        precision_at_k,
        f1_at_k,
        reciprocal_rank,
        average_precision_at_k,
    ],
)
def test_binary_metric_rejects_empty_relevance(metric: object) -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        metric(("a",), set(), 1)  # type: ignore[operator]


@pytest.mark.parametrize(
    "metric",
    [
        hit_rate_at_k,
        recall_at_k,
        precision_at_k,
        f1_at_k,
        reciprocal_rank,
        average_precision_at_k,
    ],
)
def test_binary_metric_rejects_duplicate_retrieved_identifiers(metric: object) -> None:
    with pytest.raises(ValueError, match="must be unique"):
        metric(("a", "a"), {"a"}, 2)  # type: ignore[operator]


def test_reciprocal_rank_rejects_invalid_optional_cutoff() -> None:
    with pytest.raises(ValueError, match="positive integer"):
        reciprocal_rank(("a",), {"a"}, 0)


@pytest.mark.parametrize(
    "relevance",
    [
        {},
        {"a": 0},
        {"a": -1},
        {"a": math.nan},
        {"a": math.inf},
        {"a": True},
        {"a": 10**10_000},
    ],
)
def test_ndcg_rejects_invalid_relevance(relevance: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        ndcg_at_k(("a",), relevance, 1)  # type: ignore[arg-type]


def test_ndcg_rejects_invalid_identifier_cutoff_and_excessive_gain() -> None:
    with pytest.raises(ValueError, match="non-empty strings"):
        ndcg_at_k(("a",), {"": 1}, 1)
    with pytest.raises(ValueError, match="positive integer"):
        ndcg_at_k(("a",), {"a": 1}, 0)
    with pytest.raises(ValueError, match="too large"):
        ndcg_at_k(("a",), {"a": 1024}, 1)


def _generated_cases() -> list[
    tuple[tuple[str, ...], frozenset[str], dict[str, int], int]
]:
    rng = random.Random(20261120)
    cases = []
    for _ in range(200):
        pool = [f"d{index}" for index in range(rng.randint(2, 10))]
        retrieved = tuple(rng.sample(pool, k=rng.randint(0, len(pool))))
        relevant = frozenset(rng.sample(pool, k=rng.randint(1, len(pool))))
        grades = {identifier: rng.randint(0, 3) for identifier in pool}
        if not any(grades.values()):
            grades[pool[0]] = 1
        cases.append((retrieved, relevant, grades, rng.randint(1, 12)))
    return cases


def test_generated_metrics_stay_within_unit_interval() -> None:
    for retrieved, relevant, grades, k in _generated_cases():
        values = (
            hit_rate_at_k(retrieved, relevant, k),
            recall_at_k(retrieved, relevant, k),
            precision_at_k(retrieved, relevant, k),
            reciprocal_rank(retrieved, relevant, k),
            average_precision_at_k(retrieved, relevant, k),
            f1_at_k(retrieved, relevant, k),
            r_precision(retrieved, relevant),
            rank_biased_precision(retrieved, relevant, k),
            ndcg_at_k(retrieved, grades, k),
            expected_reciprocal_rank_at_k(retrieved, grades, k),
        )
        assert all(0.0 <= value <= 1.0 for value in values)


def test_binary_metrics_are_invariant_to_permutation_within_cutoff() -> None:
    rng = random.Random(20261120)
    for retrieved, relevant, _, k in _generated_cases():
        head = list(retrieved[:k])
        rng.shuffle(head)
        permuted = tuple(head) + retrieved[k:]
        assert hit_rate_at_k(permuted, relevant, k) == hit_rate_at_k(
            retrieved, relevant, k
        )
        assert recall_at_k(permuted, relevant, k) == recall_at_k(retrieved, relevant, k)
        assert precision_at_k(permuted, relevant, k) == precision_at_k(
            retrieved, relevant, k
        )


def test_hit_rate_agrees_with_recall_and_reciprocal_rank() -> None:
    for retrieved, relevant, _, k in _generated_cases():
        hit = hit_rate_at_k(retrieved, relevant, k) == 1.0
        assert hit == (recall_at_k(retrieved, relevant, k) > 0.0)
        assert hit == (reciprocal_rank(retrieved, relevant, k) > 0.0)


def test_prepending_a_relevant_identifier_never_decreases_recall() -> None:
    for retrieved, relevant, _, k in _generated_cases():
        missing = [identifier for identifier in relevant if identifier not in retrieved]
        if not missing:
            continue
        prepended = (missing[0], *retrieved)
        assert recall_at_k(prepended, relevant, k) >= recall_at_k(
            retrieved, relevant, k
        )


def test_prepending_a_top_graded_identifier_never_decreases_ndcg() -> None:
    for retrieved, _, grades, k in _generated_cases():
        top_grade = max(grades.values())
        candidates = [
            identifier
            for identifier, grade in grades.items()
            if grade == top_grade and identifier not in retrieved
        ]
        if not candidates:
            continue
        prepended = (candidates[0], *retrieved)
        assert (
            ndcg_at_k(prepended, grades, k) >= ndcg_at_k(retrieved, grades, k) - 1e-12
        )


def test_moving_a_relevant_identifier_earlier_never_decreases_average_precision() -> (
    None
):
    for retrieved, relevant, _, k in _generated_cases():
        for index in range(min(k, len(retrieved)) - 1):
            if retrieved[index] in relevant or retrieved[index + 1] not in relevant:
                continue
            swapped = list(retrieved)
            swapped[index], swapped[index + 1] = swapped[index + 1], swapped[index]
            assert average_precision_at_k(
                tuple(swapped), relevant, k
            ) >= average_precision_at_k(retrieved, relevant, k)
