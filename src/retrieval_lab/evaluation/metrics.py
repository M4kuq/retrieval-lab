"""Pure information-retrieval metric functions."""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence


def _validate_k(k: int) -> None:
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive integer")


def _validated_retrieved_ids(retrieved_ids: Sequence[str]) -> tuple[str, ...]:
    if isinstance(retrieved_ids, str):
        raise ValueError("retrieved identifiers must be a sequence, not a string")
    normalized = tuple(retrieved_ids)
    if any(
        not isinstance(identifier, str) or not identifier for identifier in normalized
    ):
        raise ValueError("retrieved identifiers must be non-empty strings")
    try:
        unique_count = len(set(normalized))
    except TypeError as error:
        raise ValueError("retrieved identifiers must be non-empty strings") from error
    if unique_count != len(normalized):
        raise ValueError("retrieved identifiers must be unique")
    return normalized


def _validated_relevant_ids(relevant_ids: Collection[str]) -> frozenset[str]:
    if isinstance(relevant_ids, str):
        raise ValueError("relevant identifiers must be a collection, not a string")
    items = tuple(relevant_ids)
    if not items:
        raise ValueError("relevant identifiers must not be empty")
    if any(not isinstance(identifier, str) or not identifier for identifier in items):
        raise ValueError("relevant identifiers must be non-empty strings")
    try:
        normalized = frozenset(items)
    except TypeError as error:
        raise ValueError("relevant identifiers must be non-empty strings") from error
    if len(normalized) != len(items):
        raise ValueError("relevant identifiers must be unique")
    return normalized


def _binary_inputs(
    retrieved_ids: Sequence[str], relevant_ids: Collection[str], k: int
) -> tuple[tuple[str, ...], frozenset[str]]:
    _validate_k(k)
    return (
        _validated_retrieved_ids(retrieved_ids),
        _validated_relevant_ids(relevant_ids),
    )


def hit_rate_at_k(
    retrieved_ids: Sequence[str], relevant_ids: Collection[str], k: int
) -> float:
    """Return 1.0 when a relevant identifier occurs in the first ``k`` results."""

    retrieved, relevant = _binary_inputs(retrieved_ids, relevant_ids, k)
    return float(any(identifier in relevant for identifier in retrieved[:k]))


def recall_at_k(
    retrieved_ids: Sequence[str], relevant_ids: Collection[str], k: int
) -> float:
    """Return the fraction of relevant identifiers retrieved in the first ``k``."""

    retrieved, relevant = _binary_inputs(retrieved_ids, relevant_ids, k)
    hits = sum(identifier in relevant for identifier in retrieved[:k])
    return hits / len(relevant)


def precision_at_k(
    retrieved_ids: Sequence[str], relevant_ids: Collection[str], k: int
) -> float:
    """Return relevant results divided by ``k``; missing positions are misses."""

    retrieved, relevant = _binary_inputs(retrieved_ids, relevant_ids, k)
    hits = sum(identifier in relevant for identifier in retrieved[:k])
    return hits / k


def f1_at_k(
    retrieved_ids: Sequence[str], relevant_ids: Collection[str], k: int
) -> float:
    """Return the harmonic mean of precision@k and recall@k; 0.0 when both are 0."""

    retrieved, relevant = _binary_inputs(retrieved_ids, relevant_ids, k)
    hits = sum(identifier in relevant for identifier in retrieved[:k])
    if hits == 0:
        return 0.0
    precision = hits / k
    recall = hits / len(relevant)
    return 2.0 * precision * recall / (precision + recall)


def r_precision(retrieved_ids: Sequence[str], relevant_ids: Collection[str]) -> float:
    """Return precision at ``R``, where ``R`` is the number of relevant items.

    R-precision counts relevant items among the first ``R`` results and
    divides by ``R``; missing positions count as non-relevant. It equals
    both precision@R and recall@R and does not depend on any cutoff.
    """

    retrieved = _validated_retrieved_ids(retrieved_ids)
    relevant = _validated_relevant_ids(relevant_ids)
    hits = sum(identifier in relevant for identifier in retrieved[: len(relevant)])
    return hits / len(relevant)


def _validated_persistence(p: float) -> float:
    if isinstance(p, bool) or not isinstance(p, int | float):
        raise ValueError("p must be greater than 0 and less than 1")
    try:
        persistence = float(p)
    except OverflowError as error:
        raise ValueError("p must be greater than 0 and less than 1") from error
    if not math.isfinite(persistence) or not 0.0 < persistence < 1.0:
        raise ValueError("p must be greater than 0 and less than 1")
    return persistence


def rank_biased_precision(
    retrieved_ids: Sequence[str],
    relevant_ids: Collection[str],
    k: int,
    p: float = 0.95,
) -> float:
    """Return truncated rank-biased precision at ``k`` with persistence ``p``.

    RBP@k is ``(1 - p) * sum(rel_i * p**(i - 1))`` over the first ``k``
    results with binary relevance; positions past the end of the ranking
    count as non-relevant and no residual term is added for the unseen
    tail.
    """

    retrieved, relevant = _binary_inputs(retrieved_ids, relevant_ids, k)
    persistence = _validated_persistence(p)
    weighted = sum(
        persistence ** (rank - 1)
        for rank, identifier in enumerate(retrieved[:k], start=1)
        if identifier in relevant
    )
    return min(1.0, (1.0 - persistence) * weighted)


def reciprocal_rank(
    retrieved_ids: Sequence[str],
    relevant_ids: Collection[str],
    k: int | None = None,
) -> float:
    """Return the reciprocal rank of the first relevant result, optionally at ``k``."""

    if k is not None:
        _validate_k(k)
    retrieved = _validated_retrieved_ids(retrieved_ids)
    relevant = _validated_relevant_ids(relevant_ids)
    ranked = retrieved if k is None else retrieved[:k]
    for rank, identifier in enumerate(ranked, start=1):
        if identifier in relevant:
            return 1.0 / rank
    return 0.0


def _validated_relevance(
    relevance_by_id: Mapping[str, int | float],
) -> dict[str, float]:
    if not relevance_by_id:
        raise ValueError("relevance mapping must not be empty")

    normalized: dict[str, float] = {}
    for identifier, relevance in relevance_by_id.items():
        if not isinstance(identifier, str) or not identifier:
            raise ValueError("relevance identifiers must be non-empty strings")
        if isinstance(relevance, bool) or not isinstance(relevance, int | float):
            raise ValueError("relevance values must be finite non-negative numbers")
        try:
            numeric_relevance = float(relevance)
        except OverflowError as error:
            raise ValueError(
                "relevance values must be finite non-negative numbers"
            ) from error
        if not math.isfinite(numeric_relevance) or numeric_relevance < 0:
            raise ValueError("relevance values must be finite non-negative numbers")
        normalized[identifier] = numeric_relevance

    if not any(relevance > 0 for relevance in normalized.values()):
        raise ValueError("relevance mapping must contain a positive value")
    return normalized


def _gain(relevance: float) -> float:
    try:
        gain = math.pow(2.0, relevance) - 1.0
    except OverflowError as error:
        raise ValueError("relevance values are too large to calculate nDCG") from error
    return gain


def _discounted_cumulative_gain(relevances: Sequence[float]) -> float:
    return sum(
        _gain(relevance) / math.log2(rank + 1)
        for rank, relevance in enumerate(relevances, start=1)
    )


def ndcg_at_k(
    retrieved_ids: Sequence[str],
    relevance_by_id: Mapping[str, int | float],
    k: int,
) -> float:
    """Return graded nDCG@k using gain ``2**relevance - 1``."""

    _validate_k(k)
    retrieved = _validated_retrieved_ids(retrieved_ids)
    relevance = _validated_relevance(relevance_by_id)
    observed = [relevance.get(identifier, 0.0) for identifier in retrieved[:k]]
    ideal = sorted(relevance.values(), reverse=True)[:k]
    ideal_dcg = _discounted_cumulative_gain(ideal)
    return _discounted_cumulative_gain(observed) / ideal_dcg


def discounted_cumulative_gain_at_k(
    retrieved_ids: Sequence[str],
    relevance_by_id: Mapping[str, int | float],
    k: int,
) -> float:
    """Return graded DCG@k using gain ``2**relevance - 1``.

    DCG@k sums ``(2**grade - 1) / log2(rank + 1)`` over the first
    ``k`` results: the numerator of nDCG@k, without normalization by
    the ideal DCG. Unlike the other metrics its values are not
    bounded by 1; the scale depends on the grades and the cutoff.
    Positions past the end of the ranking have grade 0 and contribute
    nothing.
    """

    _validate_k(k)
    retrieved = _validated_retrieved_ids(retrieved_ids)
    relevance = _validated_relevance(relevance_by_id)
    observed = [relevance.get(identifier, 0.0) for identifier in retrieved[:k]]
    return _discounted_cumulative_gain(observed)


def expected_reciprocal_rank_at_k(
    retrieved_ids: Sequence[str],
    relevance_by_id: Mapping[str, int | float],
    k: int,
) -> float:
    """Return graded ERR@k under the cascade model (Chapelle et al.).

    The satisfaction probability of a result with grade ``g`` is
    ``(2**g - 1) / 2**g_max``, where ``g_max`` is the largest grade in
    ``relevance_by_id`` for this query; ERR@k sums ``R_i / i`` over the
    first ``k`` results, discounting each rank by the probability that
    no earlier result satisfied the user. Positions past the end of
    the ranking have grade 0 and contribute nothing. Normalizing by
    the query's own largest grade differs from gdeval, which
    normalizes by a fixed judgment-scale maximum.
    """

    _validate_k(k)
    retrieved = _validated_retrieved_ids(retrieved_ids)
    relevance = _validated_relevance(relevance_by_id)
    try:
        denominator = math.pow(2.0, max(relevance.values()))
    except OverflowError as error:
        raise ValueError("relevance values are too large to calculate ERR") from error
    total = 0.0
    continuation = 1.0
    for rank, identifier in enumerate(retrieved[:k], start=1):
        grade = relevance.get(identifier, 0.0)
        if grade > 0.0:
            probability = min(1.0, math.expm1(grade * math.log(2.0)) / denominator)
            total += continuation * probability / rank
            continuation *= 1.0 - probability
    return min(1.0, total)


def average_precision_at_k(
    retrieved_ids: Sequence[str], relevant_ids: Collection[str], k: int
) -> float:
    """Return AP@k with denominator ``min(number of relevant items, k)``."""

    retrieved, relevant = _binary_inputs(retrieved_ids, relevant_ids, k)
    hits = 0
    precision_sum = 0.0
    for rank, identifier in enumerate(retrieved[:k], start=1):
        if identifier in relevant:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / min(len(relevant), k)
