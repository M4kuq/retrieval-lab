"""Deterministic comparison of two saved evaluation results."""

from __future__ import annotations

import json
import math
import os
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, cast

from retrieval_lab.domain import EvaluationResult, JSONValue, QueryEvaluation
from retrieval_lab.domain._validation import finite_float as _finite
from retrieval_lab.domain._validation import (
    require_non_empty_string,
    require_ranged_float,
)
from retrieval_lab.exceptions import EvaluationError, IncomparableRunError

MetricDirection = Literal["higher_is_better", "lower_is_better"]
RelativeStatus = Literal["defined", "baseline_zero_both_zero", "baseline_zero"]
DeltaClassification = Literal["improved", "regressed", "unchanged"]

_STRICT_FIELDS = (
    "dataset_hash",
    "relevance_level",
    "metric_version",
    "top_k",
)
_LATENCY_METRICS = (
    "latency_mean_ms",
    "latency_p50_ms",
    "latency_p95_ms",
    "latency_max_ms",
)


def _finite_non_negative(value: object, field_name: str) -> float:
    return require_ranged_float(
        value,
        error_type=EvaluationError,
        message=f"{field_name} must be a finite non-negative number",
        minimum=0.0,
    )


def _require_tolerance(value: object) -> ComparisonTolerance:
    if not isinstance(value, ComparisonTolerance):
        raise EvaluationError("tolerance must be a ComparisonTolerance")
    return value


@dataclass(frozen=True)
class ComparisonTolerance:
    """Absolute and relative tolerances used for equality and classifications."""

    absolute: float = 1e-12
    relative: float = 1e-9

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "absolute",
            _finite_non_negative(self.absolute, "tolerance.absolute"),
        )
        object.__setattr__(
            self,
            "relative",
            _finite_non_negative(self.relative, "tolerance.relative"),
        )

    def close(self, left: float, right: float) -> bool:
        """Return whether two finite values are equal within this tolerance."""
        return math.isclose(
            left,
            right,
            rel_tol=self.relative,
            abs_tol=self.absolute,
        )


_DEFAULT_TOLERANCE = ComparisonTolerance()


@dataclass(frozen=True)
class ComparabilityIssue:
    """One blocking or diagnostic difference between two result manifests."""

    field: str
    reason: str
    baseline_value: JSONValue | None = None
    candidate_value: JSONValue | None = None
    blocking: bool = True

    def __post_init__(self) -> None:
        for field_name in ("field", "reason"):
            require_non_empty_string(
                getattr(self, field_name),
                field_name=f"ComparabilityIssue.{field_name}",
                error_type=EvaluationError,
                message=f"ComparabilityIssue.{field_name} must be non-empty",
            )
        if not isinstance(self.blocking, bool):
            raise EvaluationError("ComparabilityIssue.blocking must be boolean")

    def to_dict(self) -> dict[str, JSONValue]:
        """Return the machine-readable issue representation."""

        return {
            "baseline_value": _copy_json_value(self.baseline_value),
            "blocking": self.blocking,
            "candidate_value": _copy_json_value(self.candidate_value),
            "field": self.field,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ComparabilityReport:
    """Complete comparability diagnostics, including non-blocking run changes."""

    issues: tuple[ComparabilityIssue, ...] = ()
    diagnostics: tuple[ComparabilityIssue, ...] = ()
    variable_differences: tuple[ComparabilityIssue, ...] = ()
    common_retrievers: tuple[str, ...] = ()
    added_retrievers: tuple[str, ...] = ()
    removed_retrievers: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for field_name in (
            "issues",
            "diagnostics",
            "variable_differences",
        ):
            values = tuple(getattr(self, field_name))
            if not all(isinstance(value, ComparabilityIssue) for value in values):
                raise EvaluationError(
                    f"ComparabilityReport.{field_name} must contain issues"
                )
            if field_name == "issues" and any(not value.blocking for value in values):
                raise EvaluationError(
                    "ComparabilityReport.issues must contain only blocking issues"
                )
            if field_name != "issues" and any(value.blocking for value in values):
                raise EvaluationError(
                    f"ComparabilityReport.{field_name} must be non-blocking"
                )
            object.__setattr__(self, field_name, values)
        for field_name in (
            "common_retrievers",
            "added_retrievers",
            "removed_retrievers",
        ):
            values = tuple(getattr(self, field_name))
            for value in values:
                require_non_empty_string(
                    value,
                    field_name=f"ComparabilityReport.{field_name}",
                    error_type=EvaluationError,
                    message=f"ComparabilityReport.{field_name} must contain names",
                )
            object.__setattr__(self, field_name, tuple(sorted(set(values))))

    @property
    def blocking_issues(self) -> tuple[ComparabilityIssue, ...]:
        """Return issues that prevent numeric comparison."""
        return self.issues

    @property
    def comparable(self) -> bool:
        """Return whether all required comparison preconditions hold."""
        return not self.issues

    @property
    def is_comparable(self) -> bool:
        """Alias for :attr:`comparable` used by report consumers."""
        return self.comparable

    @property
    def reasons(self) -> tuple[ComparabilityIssue, ...]:
        """Alias for the complete blocking issue tuple."""
        return self.issues

    def to_dict(self) -> dict[str, JSONValue]:
        """Return the machine-readable comparability representation."""

        return {
            "added_retrievers": list(self.added_retrievers),
            "common_retrievers": list(self.common_retrievers),
            "comparable": self.comparable,
            "diagnostics": cast(
                JSONValue, [issue.to_dict() for issue in self.diagnostics]
            ),
            "issues": cast(JSONValue, [issue.to_dict() for issue in self.issues]),
            "removed_retrievers": list(self.removed_retrievers),
            "variable_differences": cast(
                JSONValue, [issue.to_dict() for issue in self.variable_differences]
            ),
        }


@dataclass(frozen=True)
class QueryDeltaExtreme:
    """Best or worst query-level change for one metric."""

    query_id: str
    delta: float
    directional_delta: float

    def __post_init__(self) -> None:
        require_non_empty_string(
            self.query_id,
            field_name="QueryDeltaExtreme.query_id",
            error_type=EvaluationError,
            message="QueryDeltaExtreme.query_id must be non-empty",
        )
        object.__setattr__(self, "delta", _finite(self.delta, "query delta"))
        object.__setattr__(
            self,
            "directional_delta",
            _finite(self.directional_delta, "query directional delta"),
        )

    def to_dict(self) -> dict[str, JSONValue]:
        """Return the machine-readable query extreme representation."""

        return {
            "delta": self.delta,
            "directional_delta": self.directional_delta,
            "query_id": self.query_id,
        }


@dataclass(frozen=True)
class MetricDelta:
    """Aggregate or query-level metric change from baseline to candidate."""

    retriever: str
    metric: str
    cutoff: int | None
    baseline: float
    candidate: float
    absolute_delta: float
    relative_delta: float | None
    relative_status: RelativeStatus
    classification: DeltaClassification
    direction: MetricDirection
    query_id: str | None = None

    def __post_init__(self) -> None:
        for field_name in ("retriever", "metric"):
            require_non_empty_string(
                getattr(self, field_name),
                field_name=f"MetricDelta.{field_name}",
                error_type=EvaluationError,
                message=f"MetricDelta.{field_name} must be non-empty",
            )
        if self.cutoff is not None and (
            isinstance(self.cutoff, bool)
            or not isinstance(self.cutoff, int)
            or self.cutoff <= 0
        ):
            raise EvaluationError("MetricDelta.cutoff must be positive or None")
        for field_name in ("baseline", "candidate", "absolute_delta"):
            object.__setattr__(
                self,
                field_name,
                _finite(getattr(self, field_name), f"MetricDelta.{field_name}"),
            )
        if self.relative_delta is not None:
            object.__setattr__(
                self,
                "relative_delta",
                _finite(self.relative_delta, "MetricDelta.relative_delta"),
            )
        if self.relative_status not in (
            "defined",
            "baseline_zero_both_zero",
            "baseline_zero",
        ):
            raise EvaluationError("MetricDelta.relative_status is invalid")
        if self.classification not in ("improved", "regressed", "unchanged"):
            raise EvaluationError("MetricDelta.classification is invalid")
        if self.direction not in ("higher_is_better", "lower_is_better"):
            raise EvaluationError("MetricDelta.direction is invalid")
        if self.query_id is not None:
            require_non_empty_string(
                self.query_id,
                field_name="MetricDelta.query_id",
                error_type=EvaluationError,
                message="MetricDelta.query_id must be non-empty or None",
            )

    def to_dict(self) -> dict[str, JSONValue]:
        """Return the machine-readable metric delta representation."""

        return {
            "absolute_delta": self.absolute_delta,
            "baseline": self.baseline,
            "candidate": self.candidate,
            "classification": self.classification,
            "cutoff": self.cutoff,
            "direction": self.direction,
            "metric": self.metric,
            "query_id": self.query_id,
            "relative_delta": self.relative_delta,
            "relative_status": self.relative_status,
            "retriever": self.retriever,
        }


@dataclass(frozen=True)
class MetricComparison:
    """Aggregate metric delta and deterministic per-query evidence."""

    retriever: str
    metric: str
    cutoff: int | None
    aggregate: MetricDelta
    query_deltas: tuple[MetricDelta, ...] = ()
    best: QueryDeltaExtreme | None = None
    worst: QueryDeltaExtreme | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.aggregate, MetricDelta):
            raise EvaluationError("MetricComparison.aggregate must be MetricDelta")
        if (
            self.retriever != self.aggregate.retriever
            or self.metric != self.aggregate.metric
            or self.cutoff != self.aggregate.cutoff
        ):
            raise EvaluationError(
                "MetricComparison identity must match its aggregate delta"
            )
        values = tuple(self.query_deltas)
        if not all(isinstance(value, MetricDelta) for value in values):
            raise EvaluationError("MetricComparison.query_deltas must contain deltas")
        if any(value.query_id is None for value in values):
            raise EvaluationError("MetricComparison.query_deltas require query IDs")
        if any(
            value.retriever != self.retriever
            or value.metric != self.metric
            or value.cutoff != self.cutoff
            for value in values
        ):
            raise EvaluationError(
                "MetricComparison.query_deltas must match the comparison identity"
            )
        if self.best is not None and not isinstance(self.best, QueryDeltaExtreme):
            raise EvaluationError("MetricComparison.best must be a query extreme")
        if self.worst is not None and not isinstance(self.worst, QueryDeltaExtreme):
            raise EvaluationError("MetricComparison.worst must be a query extreme")
        object.__setattr__(self, "query_deltas", values)

    @property
    def delta(self) -> MetricDelta:
        """Return the aggregate delta."""
        return self.aggregate

    def to_dict(self) -> dict[str, JSONValue]:
        """Return the machine-readable metric comparison representation."""

        return {
            "aggregate": self.aggregate.to_dict(),
            "best": self.best.to_dict() if self.best is not None else None,
            "cutoff": self.cutoff,
            "metric": self.metric,
            "query_deltas": cast(
                JSONValue, [delta.to_dict() for delta in self.query_deltas]
            ),
            "retriever": self.retriever,
            "worst": self.worst.to_dict() if self.worst is not None else None,
        }


@dataclass(frozen=True)
class RunComparison:
    """Deterministic comparison for the common retrievers in two runs."""

    baseline_run_id: str
    candidate_run_id: str
    comparability: ComparabilityReport
    metrics: Mapping[str, tuple[MetricComparison, ...]]

    def __post_init__(self) -> None:
        for field_name in ("baseline_run_id", "candidate_run_id"):
            require_non_empty_string(
                getattr(self, field_name),
                field_name=f"RunComparison.{field_name}",
                error_type=EvaluationError,
                message=f"RunComparison.{field_name} must be non-empty",
            )
        if not isinstance(self.comparability, ComparabilityReport):
            raise EvaluationError("RunComparison.comparability must be a report")
        if not isinstance(self.metrics, Mapping):
            raise EvaluationError("RunComparison.metrics must be a mapping")
        normalized: dict[str, tuple[MetricComparison, ...]] = {}
        for name, values in self.metrics.items():
            require_non_empty_string(
                name,
                field_name="RunComparison.metrics",
                error_type=EvaluationError,
                message="RunComparison.metrics names must be non-empty",
            )
            normalized[name] = tuple(values)
            if not all(isinstance(value, MetricComparison) for value in values):
                raise EvaluationError(
                    f"RunComparison.metrics[{name!r}] contains an invalid comparison"
                )
        object.__setattr__(
            self, "metrics", MappingProxyType(dict(sorted(normalized.items())))
        )

    @property
    def retrievers(self) -> Mapping[str, tuple[MetricComparison, ...]]:
        """Compatibility-friendly alias for the per-retriever comparisons."""
        return self.metrics

    @property
    def comparisons(self) -> Mapping[str, tuple[MetricComparison, ...]]:
        """Return per-retriever metric comparisons."""
        return self.metrics

    def to_dict(self) -> dict[str, JSONValue]:
        """Return a fresh dictionary with the complete comparison data."""

        return {
            "baseline_run_id": self.baseline_run_id,
            "candidate_run_id": self.candidate_run_id,
            "comparability": self.comparability.to_dict(),
            "metrics": {
                name: cast(JSONValue, [item.to_dict() for item in self.metrics[name]])
                for name in sorted(self.metrics)
            },
        }

    def to_json(self) -> str:
        """Serialize this comparison as deterministic, UTF-8-friendly JSON."""

        try:
            payload = json.dumps(
                self.to_dict(),
                allow_nan=False,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
        except (TypeError, ValueError, RecursionError) as exc:
            raise EvaluationError("Run comparison could not be serialized") from exc
        return f"{payload}\n"

    def save_json(self, path: str | os.PathLike[str]) -> None:
        """Save canonical JSON as UTF-8, creating parent directories."""

        from retrieval_lab.artifacts.results import _atomic_write_text

        try:
            _atomic_write_text(path, self.to_json())
        except EvaluationError as exc:
            raise EvaluationError(
                f"Run comparison could not be saved to {path!s}"
            ) from exc

    def to_html(self) -> str:
        """Return a standalone escaped HTML diff report with no external resources."""

        from retrieval_lab.reporting.html import comparison_html

        return comparison_html(self)

    def save_html(self, path: str | os.PathLike[str]) -> None:
        """Atomically save a standalone UTF-8 HTML diff report."""

        from retrieval_lab.artifacts.results import _atomic_write_text

        _atomic_write_text(path, self.to_html())


def _manifest_value(result: EvaluationResult, field: str) -> object:
    return result.manifest.get(field)


def _copy_json_value(value: JSONValue | None) -> JSONValue | None:
    if isinstance(value, list):
        return [_copy_json_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _copy_json_value(item) for key, item in value.items()}
    return value


def _json_value(value: object) -> JSONValue | None:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, list):
        return [_json_value(item) for item in value]
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    return None


def _strict_issue(
    field: str,
    reason: str,
    baseline: object = None,
    candidate: object = None,
    *,
    blocking: bool = True,
) -> ComparabilityIssue:
    return ComparabilityIssue(
        field=field,
        reason=reason,
        baseline_value=_json_value(baseline),
        candidate_value=_json_value(candidate),
        blocking=blocking,
    )


def _query_ids(result: EvaluationResult) -> tuple[str, ...] | None:
    raw = _manifest_value(result, "query_ids")
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        return None
    values = tuple(raw)
    if not values:
        return None
    if any(not isinstance(value, str) or not value.strip() for value in values):
        return None
    if len(set(values)) != len(values):
        return None
    return tuple(sorted(values))


def _top_k(result: EvaluationResult) -> tuple[int, ...] | None:
    raw = _manifest_value(result, "top_k")
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        return None
    values = tuple(raw)
    if not values:
        return None
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value <= 0
        for value in values
    ):
        return None
    if len(set(values)) != len(values):
        return None
    return tuple(sorted(values))


def _cutoff_mismatches(
    result: EvaluationResult,
    retrievers: Sequence[str],
    expected: Sequence[int],
) -> tuple[str, ...]:
    expected_cutoffs = tuple(expected)
    return tuple(
        name
        for name in retrievers
        if tuple(sorted(result.metrics[name].metrics_by_cutoff)) != expected_cutoffs
    )


def _metric_shapes(
    result: EvaluationResult,
    retrievers: Sequence[str] | None = None,
) -> dict[str, dict[str, frozenset[tuple[str, int]]]]:
    shapes: dict[str, dict[str, set[tuple[str, int]]]] = {}
    names = (
        result.query_results
        if retrievers is None
        else {name: result.query_results[name] for name in retrievers}
    )
    for retriever, query_results in names.items():
        for query in query_results:
            shape = shapes.setdefault(retriever, {}).setdefault(query.query_id, set())
            shape.update(
                (name, cutoff)
                for cutoff, values in query.metrics_by_cutoff.items()
                for name in values
            )
    return {
        retriever: {
            query_id: frozenset(values) for query_id, values in query_shapes.items()
        }
        for retriever, query_shapes in shapes.items()
    }


def _shape_labels(
    shape: Sequence[tuple[str, int]] | frozenset[tuple[str, int]],
) -> list[str]:
    return [f"{name}@{cutoff}" for name, cutoff in sorted(shape)]


def _result_query_map(
    result: EvaluationResult,
    retriever: str,
) -> dict[str, QueryEvaluation]:
    return {query.query_id: query for query in result.query_results[retriever]}


def _variable_issues(
    baseline: EvaluationResult,
    candidate: EvaluationResult,
) -> tuple[ComparabilityIssue, ...]:
    fields = [
        "corpus_hash",
        "chunking",
        "retriever_settings",
        "config",
        "seed",
        "runtime",
        "run_id",
        "excluded_query_ids",
    ]
    if (
        _manifest_value(baseline, "relevance_level") != "chunk"
        and _manifest_value(candidate, "relevance_level") != "chunk"
    ):
        fields.insert(1, "chunk_hash")
    differences: list[ComparabilityIssue] = []
    for field in fields:
        baseline_value: object = (
            baseline.run_id if field == "run_id" else _manifest_value(baseline, field)
        )
        candidate_value: object = (
            candidate.run_id if field == "run_id" else _manifest_value(candidate, field)
        )
        if (
            field == "excluded_query_ids"
            and isinstance(baseline_value, list)
            and isinstance(candidate_value, list)
            and all(isinstance(item, str) for item in baseline_value)
            and all(isinstance(item, str) for item in candidate_value)
        ):
            baseline_value = sorted(baseline_value)
            candidate_value = sorted(candidate_value)
        if baseline_value != candidate_value:
            differences.append(
                ComparabilityIssue(
                    field=field,
                    reason="experimental variable differs",
                    baseline_value=_json_value(baseline_value),
                    candidate_value=_json_value(candidate_value),
                    blocking=False,
                )
            )
    return tuple(differences)


def check_comparability(
    baseline: EvaluationResult,
    candidate: EvaluationResult,
) -> ComparabilityReport:
    """Diagnose whether two results satisfy all strict comparison contracts."""
    if not isinstance(baseline, EvaluationResult):
        raise EvaluationError("baseline must be an EvaluationResult")
    if not isinstance(candidate, EvaluationResult):
        raise EvaluationError("candidate must be an EvaluationResult")

    issues: list[ComparabilityIssue] = []
    baseline_names = set(baseline.metrics)
    candidate_names = set(candidate.metrics)
    common = tuple(sorted(baseline_names & candidate_names))
    for field in _STRICT_FIELDS:
        left = _manifest_value(baseline, field)
        right = _manifest_value(candidate, field)
        if left is None:
            issues.append(_strict_issue(f"manifest.{field}", "missing from baseline"))
        if right is None:
            issues.append(_strict_issue(f"manifest.{field}", "missing from candidate"))
        if left is not None and right is not None:
            if field == "top_k":
                left_normalized = _top_k(baseline)
                right_normalized = _top_k(candidate)
                if left_normalized is None:
                    issues.append(
                        _strict_issue(
                            "manifest.top_k", "invalid in baseline", left, right
                        )
                    )
                elif right_normalized is None:
                    issues.append(
                        _strict_issue(
                            "manifest.top_k", "invalid in candidate", left, right
                        )
                    )
                elif _cutoff_mismatches(baseline, common, left_normalized):
                    issues.append(
                        _strict_issue(
                            "manifest.top_k",
                            "does not match every baseline common retriever cutoff set",
                            left_normalized,
                            list(_cutoff_mismatches(baseline, common, left_normalized)),
                        )
                    )
                elif _cutoff_mismatches(candidate, common, right_normalized):
                    issues.append(
                        _strict_issue(
                            "manifest.top_k",
                            "does not match candidate common retriever cutoffs",
                            right_normalized,
                            list(
                                _cutoff_mismatches(candidate, common, right_normalized)
                            ),
                        )
                    )
                elif left_normalized != right_normalized:
                    issues.append(
                        _strict_issue(
                            "manifest.top_k",
                            "values differ",
                            left_normalized,
                            right_normalized,
                        )
                    )
            elif field == "dataset_hash":
                valid_left = isinstance(left, str) and bool(left.strip())
                valid_right = isinstance(right, str) and bool(right.strip())
                if not valid_left or not valid_right:
                    issues.append(
                        _strict_issue(
                            "manifest.dataset_hash",
                            "must be a non-empty string",
                            left,
                            right,
                        )
                    )
                elif left != right:
                    issues.append(
                        _strict_issue(
                            "manifest.dataset_hash", "values differ", left, right
                        )
                    )
            elif field == "relevance_level":
                valid_left = left in ("document", "chunk")
                valid_right = right in ("document", "chunk")
                if not valid_left or not valid_right:
                    issues.append(
                        _strict_issue(
                            "manifest.relevance_level",
                            "must be 'document' or 'chunk'",
                            left,
                            right,
                        )
                    )
                elif left != right:
                    issues.append(
                        _strict_issue(
                            "manifest.relevance_level", "values differ", left, right
                        )
                    )
            else:
                valid_left = (
                    isinstance(left, int) and not isinstance(left, bool) and left > 0
                )
                valid_right = (
                    isinstance(right, int) and not isinstance(right, bool) and right > 0
                )
                if not valid_left or not valid_right:
                    issues.append(
                        _strict_issue(
                            "manifest.metric_version",
                            "must be a positive integer",
                            left,
                            right,
                        )
                    )
                elif left != right:
                    issues.append(
                        _strict_issue(
                            "manifest.metric_version", "values differ", left, right
                        )
                    )

    left_relevance = _manifest_value(baseline, "relevance_level")
    right_relevance = _manifest_value(candidate, "relevance_level")
    if left_relevance == "chunk" or right_relevance == "chunk":
        left_chunk_hash = _manifest_value(baseline, "chunk_hash")
        right_chunk_hash = _manifest_value(candidate, "chunk_hash")
        valid_left_hash = isinstance(left_chunk_hash, str) and bool(
            left_chunk_hash.strip()
        )
        valid_right_hash = isinstance(right_chunk_hash, str) and bool(
            right_chunk_hash.strip()
        )
        if not valid_left_hash or not valid_right_hash:
            issues.append(
                _strict_issue(
                    "manifest.chunk_hash",
                    "chunk relevance requires a non-empty chunk hash",
                    left_chunk_hash,
                    right_chunk_hash,
                )
            )
        elif left_chunk_hash != right_chunk_hash:
            issues.append(
                _strict_issue(
                    "manifest.chunk_hash",
                    "values differ for chunk relevance",
                    left_chunk_hash,
                    right_chunk_hash,
                )
            )

    baseline_query_ids = _query_ids(baseline)
    candidate_query_ids = _query_ids(candidate)
    if baseline_query_ids is None:
        issues.append(
            _strict_issue("manifest.query_ids", "missing or invalid in baseline")
        )
    if candidate_query_ids is None:
        issues.append(
            _strict_issue("manifest.query_ids", "missing or invalid in candidate")
        )
    if (
        baseline_query_ids is not None
        and candidate_query_ids is not None
        and baseline_query_ids != candidate_query_ids
    ):
        issues.append(
            _strict_issue(
                "manifest.query_ids",
                "query ID sets differ",
                list(baseline_query_ids),
                list(candidate_query_ids),
            )
        )

    added = tuple(sorted(candidate_names - baseline_names))
    removed = tuple(sorted(baseline_names - candidate_names))
    if not common:
        issues.append(
            _strict_issue(
                "retrievers",
                "baseline and candidate have no common retriever",
                sorted(baseline_names),
                sorted(candidate_names),
            )
        )

    baseline_shapes = _metric_shapes(baseline, common)
    candidate_shapes = _metric_shapes(candidate, common)
    for retriever in common:
        baseline_query_shapes = baseline_shapes.get(retriever, {})
        candidate_query_shapes = candidate_shapes.get(retriever, {})
        baseline_aggregate_shape = frozenset(
            _aggregate_metric_shape(baseline, retriever)
        )
        candidate_aggregate_shape = frozenset(
            _aggregate_metric_shape(candidate, retriever)
        )
        if baseline_query_ids is not None:
            baseline_result_ids = tuple(sorted(baseline_query_shapes))
            if baseline_result_ids != baseline_query_ids:
                issues.append(
                    _strict_issue(
                        f"query_results[{retriever}].query_ids",
                        "query ID set does not match baseline manifest",
                        list(baseline_result_ids),
                        list(baseline_query_ids),
                    )
                )
        if candidate_query_ids is not None:
            candidate_result_ids = tuple(sorted(candidate_query_shapes))
            if candidate_result_ids != candidate_query_ids:
                issues.append(
                    _strict_issue(
                        f"query_results[{retriever}].query_ids",
                        "query ID set does not match candidate manifest",
                        list(candidate_result_ids),
                        list(candidate_query_ids),
                    )
                )
        for query_id in sorted(
            set(baseline_query_shapes) | set(candidate_query_shapes)
        ):
            left = baseline_query_shapes.get(query_id)
            right = candidate_query_shapes.get(query_id)
            if left is not None and left != baseline_aggregate_shape:
                issues.append(
                    _strict_issue(
                        f"query_results[{retriever}].metric_shape",
                        "query shape does not match baseline aggregate",
                        {query_id: _shape_labels(left)},
                        _shape_labels(baseline_aggregate_shape),
                    )
                )
            if right is not None and right != candidate_aggregate_shape:
                issues.append(
                    _strict_issue(
                        f"query_results[{retriever}].metric_shape",
                        "query shape does not match candidate aggregate",
                        _shape_labels(candidate_aggregate_shape),
                        {query_id: _shape_labels(right)},
                    )
                )
            if left != right:
                issues.append(
                    _strict_issue(
                        f"query_results[{retriever}].metric_shape",
                        "metric names/cutoffs differ for a query",
                        {query_id: _shape_labels(left or ())},
                        {query_id: _shape_labels(right or ())},
                    )
                )

    for retriever in common:
        baseline_shape = _aggregate_metric_shape(baseline, retriever)
        candidate_shape = _aggregate_metric_shape(candidate, retriever)
        if baseline_shape != candidate_shape:
            issues.append(
                _strict_issue(
                    f"retrievers[{retriever!r}].metric_shape",
                    "aggregate metric names/cutoffs differ",
                    [f"{name}@{cutoff}" for name, cutoff in baseline_shape],
                    [f"{name}@{cutoff}" for name, cutoff in candidate_shape],
                )
            )

    diagnostics: list[ComparabilityIssue] = []
    if baseline.latency and not candidate.latency:
        diagnostics.append(
            _strict_issue(
                "latency",
                "latency is missing from candidate",
                True,
                False,
                blocking=False,
            )
        )
    elif candidate.latency and not baseline.latency:
        diagnostics.append(
            _strict_issue(
                "latency",
                "latency is missing from baseline",
                False,
                True,
                blocking=False,
            )
        )
    elif baseline.latency and candidate.latency:
        for retriever in common:
            baseline_missing = sum(
                query.search_latency_ms is None
                for query in baseline.query_results[retriever]
            )
            candidate_missing = sum(
                query.search_latency_ms is None
                for query in candidate.query_results[retriever]
            )
            if baseline_missing or candidate_missing:
                diagnostics.append(
                    _strict_issue(
                        f"latency[{retriever}].per_query",
                        "per-query latency is incomplete; aggregate comparison "
                        "remains available",
                        baseline_missing,
                        candidate_missing,
                        blocking=False,
                    )
                )

    return ComparabilityReport(
        issues=tuple(issues),
        diagnostics=tuple(diagnostics),
        variable_differences=_variable_issues(baseline, candidate),
        common_retrievers=common,
        added_retrievers=added,
        removed_retrievers=removed,
    )


def _direction(metric: str) -> MetricDirection:
    return "lower_is_better" if metric.startswith("latency_") else "higher_is_better"


def _relative(
    baseline: float,
    candidate: float,
    tolerance: ComparisonTolerance,
) -> tuple[float | None, RelativeStatus]:
    if baseline == 0.0:
        if candidate == 0.0:
            return 0.0, "baseline_zero_both_zero"
        return None, "baseline_zero"
    return (candidate - baseline) / abs(baseline), "defined"


def _classification(
    baseline: float,
    candidate: float,
    direction: MetricDirection,
    tolerance: ComparisonTolerance,
) -> DeltaClassification:
    directional = candidate - baseline
    if direction == "lower_is_better":
        directional = -directional
    if tolerance.close(baseline, candidate):
        return "unchanged"
    return "improved" if directional > 0.0 else "regressed"


def _metric_delta(
    *,
    retriever: str,
    metric: str,
    cutoff: int | None,
    baseline: float,
    candidate: float,
    tolerance: ComparisonTolerance,
    query_id: str | None = None,
) -> MetricDelta:
    left = _finite(baseline, f"baseline {metric}")
    right = _finite(candidate, f"candidate {metric}")
    relative_delta, relative_status = _relative(left, right, tolerance)
    return MetricDelta(
        retriever=retriever,
        metric=metric,
        cutoff=cutoff,
        baseline=left,
        candidate=right,
        absolute_delta=right - left,
        relative_delta=relative_delta,
        relative_status=relative_status,
        classification=_classification(left, right, _direction(metric), tolerance),
        direction=_direction(metric),
        query_id=query_id,
    )


def _query_extremes(
    query_deltas: Sequence[MetricDelta],
) -> tuple[QueryDeltaExtreme | None, QueryDeltaExtreme | None, tuple[MetricDelta, ...]]:
    ordered = tuple(
        sorted(
            query_deltas,
            key=lambda value: (
                -(
                    value.absolute_delta
                    if value.direction == "higher_is_better"
                    else -value.absolute_delta
                ),
                cast(str, value.query_id),
            ),
        )
    )
    if not ordered:
        return None, None, ordered
    best_delta = ordered[0]
    worst_delta = min(
        ordered,
        key=lambda value: (
            value.absolute_delta
            if value.direction == "higher_is_better"
            else -value.absolute_delta,
            cast(str, value.query_id),
        ),
    )
    best = QueryDeltaExtreme(
        query_id=cast(str, best_delta.query_id),
        delta=best_delta.absolute_delta,
        directional_delta=(
            best_delta.absolute_delta
            if best_delta.direction == "higher_is_better"
            else -best_delta.absolute_delta
        ),
    )
    worst = QueryDeltaExtreme(
        query_id=cast(str, worst_delta.query_id),
        delta=worst_delta.absolute_delta,
        directional_delta=(
            worst_delta.absolute_delta
            if worst_delta.direction == "higher_is_better"
            else -worst_delta.absolute_delta
        ),
    )
    return best, worst, ordered


def _metric_comparison(
    *,
    retriever: str,
    metric: str,
    cutoff: int | None,
    baseline_value: float,
    candidate_value: float,
    baseline_queries: Mapping[str, QueryEvaluation] | None,
    candidate_queries: Mapping[str, QueryEvaluation] | None,
    tolerance: ComparisonTolerance,
) -> MetricComparison:
    aggregate = _metric_delta(
        retriever=retriever,
        metric=metric,
        cutoff=cutoff,
        baseline=baseline_value,
        candidate=candidate_value,
        tolerance=tolerance,
    )
    query_deltas: list[MetricDelta] = []
    if baseline_queries is not None and candidate_queries is not None:
        common_queries = sorted(set(baseline_queries) & set(candidate_queries))
        for query_id in common_queries:
            left_query = baseline_queries[query_id]
            right_query = candidate_queries[query_id]
            if cutoff is None:
                left_value = left_query.search_latency_ms
                right_value = right_query.search_latency_ms
                if left_value is None or right_value is None:
                    continue
            else:
                assert (
                    cutoff in left_query.metrics_by_cutoff
                    and cutoff in right_query.metrics_by_cutoff
                    and metric in left_query.metrics_by_cutoff[cutoff]
                    and metric in right_query.metrics_by_cutoff[cutoff]
                )
                left_value = left_query.metrics_by_cutoff[cutoff][metric]
                right_value = right_query.metrics_by_cutoff[cutoff][metric]
            query_deltas.append(
                _metric_delta(
                    retriever=retriever,
                    metric=metric,
                    cutoff=cutoff,
                    baseline=left_value,
                    candidate=right_value,
                    tolerance=tolerance,
                    query_id=query_id,
                )
            )
    best, worst, ordered = _query_extremes(query_deltas)
    return MetricComparison(
        retriever=retriever,
        metric=metric,
        cutoff=cutoff,
        aggregate=aggregate,
        query_deltas=ordered,
        best=best,
        worst=worst,
    )


def _aggregate_metric_shape(
    result: EvaluationResult,
    retriever: str,
) -> tuple[tuple[str, int], ...]:
    return tuple(
        sorted(
            (name, cutoff)
            for cutoff, values in result.metrics[retriever].metrics_by_cutoff.items()
            for name in values
        )
    )


def _latency_value(result: EvaluationResult, retriever: str, metric: str) -> float:
    stats = result.latency[retriever]
    field = metric.removeprefix("latency_")
    return _finite(getattr(stats, field), f"{retriever}.{metric}")


def compare_runs(
    baseline: EvaluationResult,
    candidate: EvaluationResult,
    *,
    tolerance: ComparisonTolerance = _DEFAULT_TOLERANCE,
) -> RunComparison:
    """Compare two compatible results and return deterministic metric deltas."""
    checked_tolerance = _require_tolerance(tolerance)
    report = check_comparability(baseline, candidate)
    if not report.comparable:
        raise IncomparableRunError(
            f"evaluation runs are not comparable "
            f"({len(report.issues)} blocking issue(s)); "
            "inspect .issues",
            issues=report.issues,
        )

    comparisons: dict[str, list[MetricComparison]] = {}
    for retriever in report.common_retrievers:
        baseline_queries = _result_query_map(baseline, retriever)
        candidate_queries = _result_query_map(candidate, retriever)
        values: list[MetricComparison] = []
        candidate_shape = _aggregate_metric_shape(candidate, retriever)
        for metric, cutoff in _aggregate_metric_shape(baseline, retriever):
            assert (metric, cutoff) in candidate_shape
            values.append(
                _metric_comparison(
                    retriever=retriever,
                    metric=metric,
                    cutoff=cutoff,
                    baseline_value=baseline.metrics[retriever].metrics_by_cutoff[
                        cutoff
                    ][metric],
                    candidate_value=candidate.metrics[retriever].metrics_by_cutoff[
                        cutoff
                    ][metric],
                    baseline_queries=baseline_queries,
                    candidate_queries=candidate_queries,
                    tolerance=checked_tolerance,
                )
            )
        if baseline.latency and candidate.latency:
            for metric in _LATENCY_METRICS:
                values.append(
                    _metric_comparison(
                        retriever=retriever,
                        metric=metric,
                        cutoff=None,
                        baseline_value=_latency_value(baseline, retriever, metric),
                        candidate_value=_latency_value(candidate, retriever, metric),
                        baseline_queries=(
                            baseline_queries if metric == "latency_mean_ms" else None
                        ),
                        candidate_queries=(
                            candidate_queries if metric == "latency_mean_ms" else None
                        ),
                        tolerance=checked_tolerance,
                    )
                )
        comparisons[retriever] = values

    return RunComparison(
        baseline_run_id=baseline.run_id,
        candidate_run_id=candidate.run_id,
        comparability=report,
        metrics={name: tuple(values) for name, values in comparisons.items()},
    )


@dataclass(frozen=True)
class BootstrapDelta:
    """Bootstrap confidence interval and significance for one metric delta."""

    retriever: str
    metric: str
    cutoff: int | None
    direction: MetricDirection
    query_count: int
    observed_delta: float
    ci_lower: float
    ci_upper: float
    confidence_level: float
    resamples: int
    seed: int
    p_value: float
    significant: bool

    def __post_init__(self) -> None:
        for field_name in ("retriever", "metric"):
            require_non_empty_string(
                getattr(self, field_name),
                field_name=f"BootstrapDelta.{field_name}",
                error_type=EvaluationError,
                message=f"BootstrapDelta.{field_name} must be non-empty",
            )
        if self.cutoff is not None and (
            isinstance(self.cutoff, bool)
            or not isinstance(self.cutoff, int)
            or self.cutoff <= 0
        ):
            raise EvaluationError("BootstrapDelta.cutoff must be positive or None")
        if self.direction not in ("higher_is_better", "lower_is_better"):
            raise EvaluationError("BootstrapDelta.direction is invalid")
        if (
            isinstance(self.query_count, bool)
            or not isinstance(self.query_count, int)
            or self.query_count <= 0
        ):
            raise EvaluationError("BootstrapDelta.query_count must be positive")
        if (
            isinstance(self.resamples, bool)
            or not isinstance(self.resamples, int)
            or self.resamples <= 0
        ):
            raise EvaluationError("BootstrapDelta.resamples must be positive")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise EvaluationError("BootstrapDelta.seed must be an integer")
        for field_name in (
            "observed_delta",
            "ci_lower",
            "ci_upper",
            "confidence_level",
            "p_value",
        ):
            object.__setattr__(
                self,
                field_name,
                _finite(getattr(self, field_name), f"BootstrapDelta.{field_name}"),
            )
        if not 0.0 < self.confidence_level < 1.0:
            raise EvaluationError(
                "BootstrapDelta.confidence_level must be between 0 and 1"
            )
        if self.ci_lower > self.ci_upper:
            raise EvaluationError("BootstrapDelta confidence interval is inverted")
        if not 0.0 <= self.p_value <= 1.0:
            raise EvaluationError("BootstrapDelta.p_value must be between 0 and 1")
        if not isinstance(self.significant, bool):
            raise EvaluationError("BootstrapDelta.significant must be boolean")
        if self.significant != (self.ci_lower > 0.0 or self.ci_upper < 0.0):
            raise EvaluationError("BootstrapDelta.significant is inconsistent")

    def to_dict(self) -> dict[str, JSONValue]:
        """Return the machine-readable bootstrap delta representation."""

        return {
            "ci_lower": self.ci_lower,
            "ci_upper": self.ci_upper,
            "confidence_level": self.confidence_level,
            "cutoff": self.cutoff,
            "direction": self.direction,
            "metric": self.metric,
            "observed_delta": self.observed_delta,
            "p_value": self.p_value,
            "query_count": self.query_count,
            "resamples": self.resamples,
            "retriever": self.retriever,
            "seed": self.seed,
            "significant": self.significant,
        }


def bootstrap_metric_delta(
    comparison: MetricComparison,
    *,
    resamples: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> BootstrapDelta:
    """Resample per-query deltas for a confidence interval and p-value.

    The paired per-query absolute deltas stored on ``comparison`` are
    resampled with replacement ``resamples`` times using a seeded
    generator, so repeated calls with the same arguments are
    deterministic. The interval is the percentile bootstrap interval at
    ``confidence_level`` (linear interpolation between resample means),
    and ``p_value`` is the two-sided bootstrap estimate: twice the
    smaller share of resample means on either side of zero, capped at
    one. ``significant`` is true exactly when the interval excludes
    zero; whether that is an improvement depends on the metric
    direction recorded on the result.
    """

    if not isinstance(comparison, MetricComparison):
        raise EvaluationError("comparison must be a MetricComparison")
    if isinstance(resamples, bool) or not isinstance(resamples, int) or resamples <= 0:
        raise EvaluationError("resamples must be a positive integer")
    if isinstance(confidence_level, bool) or not isinstance(
        confidence_level, (int, float)
    ):
        raise EvaluationError("confidence_level must be between 0 and 1")
    try:
        normalized_confidence = float(confidence_level)
    except OverflowError as exc:
        raise EvaluationError("confidence_level must be between 0 and 1") from exc
    if not 0.0 < normalized_confidence < 1.0:
        raise EvaluationError("confidence_level must be between 0 and 1")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise EvaluationError("seed must be an integer")
    deltas = tuple(delta.absolute_delta for delta in comparison.query_deltas)
    if not deltas:
        raise EvaluationError(
            "bootstrap requires per-query deltas on the metric comparison"
        )
    observed = math.fsum(deltas) / len(deltas)
    rng = random.Random(seed)
    means = sorted(
        math.fsum(rng.choices(deltas, k=len(deltas))) / len(deltas)
        for _ in range(resamples)
    )
    tail = (1.0 - normalized_confidence) / 2.0
    ci_lower = _percentile(means, tail)
    ci_upper = _percentile(means, 1.0 - tail)
    below = sum(1 for mean in means if mean <= 0.0) / resamples
    above = sum(1 for mean in means if mean >= 0.0) / resamples
    p_value = min(1.0, 2.0 * min(below, above))
    return BootstrapDelta(
        retriever=comparison.retriever,
        metric=comparison.metric,
        cutoff=comparison.cutoff,
        direction=comparison.aggregate.direction,
        query_count=len(deltas),
        observed_delta=observed,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        confidence_level=normalized_confidence,
        resamples=resamples,
        seed=seed,
        p_value=p_value,
        significant=ci_lower > 0.0 or ci_upper < 0.0,
    )


def _percentile(sorted_values: Sequence[float], quantile: float) -> float:
    position = quantile * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[int(position)]
    fraction = position - lower
    return sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction


__all__ = [
    "BootstrapDelta",
    "ComparabilityIssue",
    "ComparabilityReport",
    "ComparisonTolerance",
    "MetricComparison",
    "MetricDelta",
    "QueryDeltaExtreme",
    "RunComparison",
    "bootstrap_metric_delta",
    "check_comparability",
    "compare_runs",
]
