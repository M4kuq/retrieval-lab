from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

import pytest

from retrieval_lab import (
    BootstrapDelta,
    ComparabilityIssue,
    ComparabilityReport,
    ComparisonTolerance,
    EvaluationResult,
    IncomparableRunError,
    LatencyStats,
    MetricComparison,
    MetricDelta,
    QueryDeltaExtreme,
    QueryEvaluation,
    RetrieverMetrics,
    RunComparison,
    bootstrap_metric_delta,
    check_comparability,
    compare_runs,
)
from retrieval_lab.exceptions import EvaluationError


def _result(
    values: Mapping[str, Sequence[float]],
    *,
    retrievers: Sequence[str] = ("bm25",),
    manifest: Mapping[str, object] | None = None,
    latency: bool = False,
    query_order: Sequence[str] = ("q1", "q2", "q3"),
) -> EvaluationResult:
    base_manifest: dict[str, object] = {
        "dataset_hash": "dataset-hash",
        "query_ids": list(query_order),
        "relevance_level": "document",
        "metric_version": 1,
        "top_k": [1, 3],
    }
    if manifest is not None:
        base_manifest.update(manifest)

    metrics: dict[str, RetrieverMetrics] = {}
    query_results: dict[str, tuple[QueryEvaluation, ...]] = {}
    latency_values: dict[str, LatencyStats] = {}
    for index, name in enumerate(retrievers):
        query_values = values[name]
        queries = tuple(
            QueryEvaluation(
                query_id=query_id,
                retrieved_ids=(),
                metrics_by_cutoff={
                    1: {"recall": query_values[position]},
                    3: {"recall": query_values[position]},
                },
            )
            for position, query_id in enumerate(query_order)
        )
        query_results[name] = queries
        metrics[name] = RetrieverMetrics(
            metrics_by_cutoff={
                1: {"recall": sum(query_values) / len(query_values)},
                3: {"recall": sum(query_values) / len(query_values)},
            }
        )
        if latency:
            latency_values[name] = LatencyStats(
                mean_ms=10.0 + index,
                p50_ms=9.0 + index,
                p95_ms=20.0 + index,
                max_ms=30.0 + index,
                sample_count=3,
            )
    return EvaluationResult(
        run_id="run-id",
        metrics=metrics,
        query_results=query_results,
        manifest=cast(Mapping[str, object], base_manifest),
        latency=latency_values if latency else None,
    )


def test_complete_comparison_is_deterministic_and_reports_query_extremes() -> None:
    baseline = _result({"bm25": (0.2, 0.4, 0.6)})
    candidate = _result(
        {"bm25": (0.4, 0.4, 0.2)},
        query_order=("q3", "q2", "q1"),
    )

    report = check_comparability(baseline, candidate)
    comparison = compare_runs(baseline, candidate)

    assert report.comparable
    assert set(comparison.metrics) == {"bm25"}
    recall = comparison.metrics["bm25"][0]
    assert isinstance(recall, MetricComparison)
    assert recall.aggregate.absolute_delta == pytest.approx(-0.0666666666667)
    assert [delta.query_id for delta in recall.query_deltas] == ["q1", "q2", "q3"]
    assert recall.best is not None and recall.best.query_id == "q1"
    assert recall.worst is not None and recall.worst.query_id == "q3"


def test_query_extreme_ties_use_query_id_order() -> None:
    baseline = _result({"bm25": (0.2, 0.2, 0.2)})
    candidate = _result({"bm25": (0.3, 0.3, 0.3)})

    recall = compare_runs(baseline, candidate).metrics["bm25"][0]

    assert [delta.query_id for delta in recall.query_deltas] == ["q1", "q2", "q3"]
    assert recall.best is not None and recall.best.query_id == "q1"
    assert recall.worst is not None and recall.worst.query_id == "q1"


def test_added_and_removed_retrievers_are_non_blocking() -> None:
    baseline = _result({"bm25": (0.2, 0.4, 0.6)})
    candidate = _result(
        {"bm25": (0.2, 0.4, 0.6), "dense": (0.1, 0.2, 0.3)},
        retrievers=("bm25", "dense"),
    )

    report = check_comparability(baseline, candidate)
    assert report.comparable
    assert report.common_retrievers == ("bm25",)
    assert report.added_retrievers == ("dense",)
    assert set(compare_runs(baseline, candidate).comparisons) == {"bm25"}


def test_multiple_strict_issues_are_collected() -> None:
    baseline = _result({"bm25": (0.2, 0.4, 0.6)})
    candidate = _result(
        {"bm25": (0.2, 0.4, 0.6)},
        manifest={
            "dataset_hash": "other",
            "relevance_level": "chunk",
            "metric_version": 2,
            "top_k": [5],
            "query_ids": ["q1", "q2"],
        },
    )

    report = check_comparability(baseline, candidate)
    fields = {issue.field for issue in report.issues}
    assert {
        "manifest.dataset_hash",
        "manifest.relevance_level",
        "manifest.metric_version",
        "manifest.top_k",
        "manifest.query_ids",
    } <= fields
    with pytest.raises(IncomparableRunError) as captured:
        compare_runs(baseline, candidate)
    assert len(captured.value.issues) >= 5


def test_missing_strict_fields_are_all_blocking() -> None:
    baseline = _result({"bm25": (0.2, 0.4, 0.6)})
    candidate = _result({"bm25": (0.2, 0.4, 0.6)})
    candidate_manifest = dict(candidate.manifest)
    for field in (
        "dataset_hash",
        "relevance_level",
        "metric_version",
        "top_k",
        "query_ids",
    ):
        candidate_manifest.pop(field)
    candidate = EvaluationResult(
        run_id=candidate.run_id,
        metrics=candidate.metrics,
        query_results=candidate.query_results,
        manifest=candidate_manifest,
    )

    report = check_comparability(baseline, candidate)
    assert {issue.field for issue in report.issues} >= {
        "manifest.dataset_hash",
        "manifest.relevance_level",
        "manifest.metric_version",
        "manifest.top_k",
        "manifest.query_ids",
    }


@pytest.mark.parametrize(
    "manifest",
    [
        {"dataset_hash": 1},
        {"dataset_hash": ""},
        {"relevance_level": "bogus"},
        {"metric_version": True},
        {"top_k": []},
        {"top_k": [99]},
        {"query_ids": []},
    ],
)
def test_matching_malformed_strict_manifest_values_are_blocking(
    manifest: Mapping[str, object],
) -> None:
    baseline = _result({"bm25": (0.2, 0.4, 0.6)}, manifest=manifest)
    candidate = _result({"bm25": (0.2, 0.4, 0.6)}, manifest=manifest)

    report = check_comparability(baseline, candidate)

    assert not report.comparable
    with pytest.raises(IncomparableRunError):
        compare_runs(baseline, candidate)


def test_chunk_relevance_requires_matching_chunk_hashes() -> None:
    baseline = _result(
        {"bm25": (0.2, 0.4, 0.6)},
        manifest={"relevance_level": "chunk", "chunk_hash": "chunk-a"},
    )
    same = _result(
        {"bm25": (0.2, 0.4, 0.6)},
        manifest={"relevance_level": "chunk", "chunk_hash": "chunk-a"},
    )
    different = _result(
        {"bm25": (0.2, 0.4, 0.6)},
        manifest={"relevance_level": "chunk", "chunk_hash": "chunk-b"},
    )
    missing = _result(
        {"bm25": (0.2, 0.4, 0.6)},
        manifest={"relevance_level": "chunk"},
    )

    assert check_comparability(baseline, same).comparable
    for candidate in (different, missing):
        report = check_comparability(baseline, candidate)
        assert not report.comparable
        assert any(issue.field == "manifest.chunk_hash" for issue in report.issues)


def test_document_relevance_keeps_chunk_hash_as_experimental_variable() -> None:
    baseline = _result({"bm25": (0.2, 0.4, 0.6)}, manifest={"chunk_hash": "chunk-a"})
    candidate = _result({"bm25": (0.2, 0.4, 0.6)}, manifest={"chunk_hash": "chunk-b"})

    report = check_comparability(baseline, candidate)

    assert report.comparable
    assert any(item.field == "chunk_hash" for item in report.variable_differences)


def test_excluded_query_ids_are_an_experimental_variable() -> None:
    baseline = _result(
        {"bm25": (0.2, 0.4, 0.6)}, manifest={"excluded_query_ids": ["q9"]}
    )
    candidate = _result(
        {"bm25": (0.2, 0.4, 0.6)}, manifest={"excluded_query_ids": ["q8"]}
    )
    same = _result({"bm25": (0.2, 0.4, 0.6)}, manifest={"excluded_query_ids": ["q9"]})

    report = check_comparability(baseline, candidate)

    assert report.comparable
    assert any(
        item.field == "excluded_query_ids" for item in report.variable_differences
    )
    assert not check_comparability(baseline, same).variable_differences


def test_excluded_query_id_order_is_not_an_experimental_variable() -> None:
    baseline = _result(
        {"bm25": (0.2, 0.4, 0.6)}, manifest={"excluded_query_ids": ["q9", "q8"]}
    )
    candidate = _result(
        {"bm25": (0.2, 0.4, 0.6)}, manifest={"excluded_query_ids": ["q8", "q9"]}
    )

    report = check_comparability(baseline, candidate)

    assert not any(
        item.field == "excluded_query_ids" for item in report.variable_differences
    )


@pytest.mark.parametrize(
    "excluded",
    [["a", 1], ["b", None], [{"x": 1}, {"y": 2}]],
)
def test_unorderable_excluded_query_ids_compare_raw(
    excluded: list[object],
) -> None:
    baseline = _result(
        {"bm25": (0.2, 0.4, 0.6)}, manifest={"excluded_query_ids": excluded}
    )
    same = _result({"bm25": (0.2, 0.4, 0.6)}, manifest={"excluded_query_ids": excluded})
    different = _result(
        {"bm25": (0.2, 0.4, 0.6)}, manifest={"excluded_query_ids": ["a"]}
    )

    assert not check_comparability(baseline, same).variable_differences
    report = check_comparability(baseline, different)
    assert any(
        item.field == "excluded_query_ids" for item in report.variable_differences
    )


def test_missing_excluded_query_ids_differ_from_empty_list() -> None:
    baseline = _result({"bm25": (0.2, 0.4, 0.6)}, manifest={})
    candidate = _result({"bm25": (0.2, 0.4, 0.6)}, manifest={"excluded_query_ids": []})

    report = check_comparability(baseline, candidate)

    assert report.comparable
    assert any(
        item.field == "excluded_query_ids" for item in report.variable_differences
    )


def test_baseline_zero_relative_delta_is_explicit() -> None:
    baseline = _result({"bm25": (0.0, 0.0, 0.0)})
    candidate = _result({"bm25": (0.0, 0.2, 0.4)})
    comparison = compare_runs(baseline, candidate)

    aggregate = comparison.metrics["bm25"][0].aggregate
    assert aggregate.relative_delta is None
    assert aggregate.relative_status == "baseline_zero"
    assert aggregate.classification == "improved"

    equal = compare_runs(baseline, _result({"bm25": (0.0, 0.0, 0.0)}))
    assert equal.metrics["bm25"][0].aggregate.relative_delta == 0.0
    assert (
        equal.metrics["bm25"][0].aggregate.relative_status == "baseline_zero_both_zero"
    )


def test_tolerance_boundary_and_invalid_tolerance() -> None:
    baseline = _result({"bm25": (0.2, 0.2, 0.2)})
    candidate = _result({"bm25": (0.2 + 1e-12, 0.2, 0.2)})
    tolerance = ComparisonTolerance(absolute=1e-9, relative=0.0)
    delta = compare_runs(baseline, candidate, tolerance=tolerance).metrics["bm25"][0]
    assert delta.aggregate.classification == "unchanged"
    with pytest.raises(EvaluationError):
        ComparisonTolerance(absolute=float("inf"))
    with pytest.raises(EvaluationError):
        ComparisonTolerance(relative=True)  # type: ignore[arg-type]


def test_latency_is_lower_is_better_and_missing_latency_is_diagnostic() -> None:
    baseline = _result({"bm25": (0.2, 0.4, 0.6)}, latency=True)
    candidate_base = _result({"bm25": (0.2, 0.4, 0.6)}, latency=True)
    candidate = EvaluationResult(
        run_id=candidate_base.run_id,
        metrics=candidate_base.metrics,
        query_results=candidate_base.query_results,
        manifest=candidate_base.manifest,
        latency={
            "bm25": LatencyStats(
                mean_ms=8.0,
                p50_ms=7.0,
                p95_ms=18.0,
                max_ms=28.0,
                sample_count=3,
            )
        },
    )
    comparison = compare_runs(baseline, candidate)
    assert {
        item.metric
        for item in comparison.metrics["bm25"]
        if item.metric.startswith("latency_")
    } == {
        "latency_mean_ms",
        "latency_p50_ms",
        "latency_p95_ms",
        "latency_max_ms",
    }
    latency = next(
        item for item in comparison.metrics["bm25"] if item.metric == "latency_p95_ms"
    )
    assert latency.aggregate.absolute_delta == -2.0
    assert latency.aggregate.direction == "lower_is_better"
    assert latency.aggregate.classification == "improved"
    assert latency.query_deltas == ()
    assert latency.best is None
    assert latency.worst is None

    missing = _result({"bm25": (0.2, 0.4, 0.6)})
    report = check_comparability(baseline, missing)
    assert report.comparable
    assert report.diagnostics[0].field == "latency"
    assert not report.diagnostics[0].blocking
    assert all(
        item.metric == "recall"
        for item in compare_runs(baseline, missing).metrics["bm25"]
    )


def test_latency_percentiles_do_not_reuse_per_query_mean_deltas() -> None:
    def with_query_latency(
        result: EvaluationResult, values: Sequence[float]
    ) -> EvaluationResult:
        queries = tuple(
            QueryEvaluation(
                query_id=query.query_id,
                retrieved_ids=query.retrieved_ids,
                metrics_by_cutoff=query.metrics_by_cutoff,
                search_latency_ms=value,
                warnings=query.warnings,
            )
            for query, value in zip(result.query_results["bm25"], values, strict=True)
        )
        return EvaluationResult(
            run_id=result.run_id,
            metrics=result.metrics,
            query_results={"bm25": queries},
            manifest=result.manifest,
            latency=result.latency,
        )

    baseline = with_query_latency(
        _result({"bm25": (0.2, 0.4, 0.6)}, latency=True),
        (1.0, 2.0, 3.0),
    )
    candidate = with_query_latency(
        _result({"bm25": (0.2, 0.4, 0.6)}, latency=True),
        (3.0, 2.0, 1.0),
    )

    latency_rows = [
        item
        for item in compare_runs(baseline, candidate).metrics["bm25"]
        if item.metric.startswith("latency_")
    ]

    assert latency_rows
    mean = next(item for item in latency_rows if item.metric == "latency_mean_ms")
    percentiles = [item for item in latency_rows if item.metric != "latency_mean_ms"]
    assert len(mean.query_deltas) == 3
    assert mean.best is not None and mean.worst is not None
    assert all(item.query_deltas == () for item in percentiles)
    assert all(item.best is None and item.worst is None for item in percentiles)


def test_metric_shape_mismatch_is_blocking() -> None:
    baseline = _result({"bm25": (0.2, 0.4, 0.6)})
    altered_query = QueryEvaluation(
        query_id="q1",
        retrieved_ids=(),
        metrics_by_cutoff={1: {"recall": 0.2}},
    )
    candidate = _result({"bm25": (0.2, 0.4, 0.6)})
    candidate = EvaluationResult(
        run_id=candidate.run_id,
        metrics=candidate.metrics,
        query_results={"bm25": (altered_query, *candidate.query_results["bm25"][1:])},
        manifest=candidate.manifest,
    )
    report = check_comparability(baseline, candidate)
    assert any("metric_shape" in issue.field for issue in report.issues)


def test_compare_runs_rejects_per_query_shape_mismatch() -> None:
    baseline = _result({"bm25": (0.2, 0.4, 0.6)})
    altered_query = QueryEvaluation(
        query_id="q1",
        retrieved_ids=(),
        metrics_by_cutoff={1: {"recall": 0.2}},
    )
    candidate = _result({"bm25": (0.2, 0.4, 0.6)})
    candidate = EvaluationResult(
        run_id=candidate.run_id,
        metrics=candidate.metrics,
        query_results={"bm25": (altered_query, *candidate.query_results["bm25"][1:])},
        manifest=candidate.manifest,
    )

    with pytest.raises(IncomparableRunError):
        compare_runs(baseline, candidate)


def test_compare_runs_rejects_aggregate_shape_mismatch() -> None:
    baseline = _result({"bm25": (0.2, 0.4, 0.6)})
    candidate_base = _result({"bm25": (0.2, 0.4, 0.6)})
    queries = tuple(
        QueryEvaluation(
            query_id=query.query_id,
            retrieved_ids=(),
            metrics_by_cutoff={1: {"mrr": 0.5}, 3: {"mrr": 0.5}},
        )
        for query in candidate_base.query_results["bm25"]
    )
    candidate = EvaluationResult(
        run_id=candidate_base.run_id,
        metrics={"bm25": RetrieverMetrics({1: {"mrr": 0.5}, 3: {"mrr": 0.5}})},
        query_results={"bm25": queries},
        manifest=candidate_base.manifest,
    )

    with pytest.raises(IncomparableRunError):
        compare_runs(baseline, candidate)


def test_matching_runs_with_internal_aggregate_shape_mismatch_are_blocked() -> None:
    source = _result({"bm25": (0.2, 0.4, 0.6)})
    metrics = {"bm25": RetrieverMetrics({1: {"recall": 0.4}})}
    baseline = EvaluationResult(
        run_id=source.run_id,
        metrics=metrics,
        query_results=source.query_results,
        manifest=source.manifest,
    )
    candidate = EvaluationResult(
        run_id=source.run_id,
        metrics=metrics,
        query_results=source.query_results,
        manifest=source.manifest,
    )

    report = check_comparability(baseline, candidate)

    assert not report.comparable
    assert any(
        "does not match baseline aggregate" in issue.reason for issue in report.issues
    )


def test_added_retriever_shape_is_not_a_comparability_blocker() -> None:
    baseline = _result({"bm25": (0.2, 0.4, 0.6)})
    candidate_base = _result(
        {"bm25": (0.2, 0.4, 0.6), "dense": (0.1, 0.2, 0.3)},
        retrievers=("bm25", "dense"),
    )
    dense_queries = tuple(
        QueryEvaluation(
            query_id=query_id,
            retrieved_ids=(),
            metrics_by_cutoff={2: {"mrr": 0.1 + index / 10}},
        )
        for index, query_id in enumerate(("q1", "q2", "q3"))
    )
    candidate = EvaluationResult(
        run_id=candidate_base.run_id,
        metrics={
            **candidate_base.metrics,
            "dense": RetrieverMetrics({2: {"mrr": 0.2}}),
        },
        query_results={
            **candidate_base.query_results,
            "dense": dense_queries,
        },
        manifest=candidate_base.manifest,
    )

    report = check_comparability(baseline, candidate)
    assert report.comparable
    assert report.added_retrievers == ("dense",)


def test_metric_shapes_are_checked_per_common_retriever() -> None:
    baseline_base = _result(
        {"bm25": (0.2, 0.4, 0.6), "keyword": (0.2, 0.4, 0.6)},
        retrievers=("bm25", "keyword"),
    )
    candidate_base = _result(
        {"bm25": (0.2, 0.4, 0.6), "keyword": (0.2, 0.4, 0.6)},
        retrievers=("bm25", "keyword"),
    )

    def reshaped(
        source: EvaluationResult,
        name: str,
        cutoff: int,
        metric: str,
    ) -> EvaluationResult:
        query_results = {
            retriever: tuple(values)
            for retriever, values in source.query_results.items()
        }
        values = tuple(
            QueryEvaluation(
                query_id=query.query_id,
                retrieved_ids=(),
                metrics_by_cutoff={cutoff: {metric: 0.5}},
            )
            for query in query_results[name]
        )
        query_results[name] = values
        metrics = dict(source.metrics)
        metrics[name] = RetrieverMetrics({cutoff: {metric: 0.5}})
        return EvaluationResult(
            run_id=source.run_id,
            metrics=metrics,
            query_results=query_results,
            manifest=source.manifest,
        )

    baseline = reshaped(baseline_base, "keyword", 2, "mrr")
    candidate = reshaped(candidate_base, "bm25", 2, "mrr")
    report = check_comparability(baseline, candidate)
    shape_fields = [
        issue.field for issue in report.issues if "metric_shape" in issue.field
    ]
    assert shape_fields.count("query_results[bm25].metric_shape") == 3
    assert shape_fields.count("query_results[keyword].metric_shape") == 3
    assert shape_fields.count("retrievers['bm25'].metric_shape") == 1
    assert shape_fields.count("retrievers['keyword'].metric_shape") == 1


def test_query_ids_are_not_interpolated_into_incomparable_error_message() -> None:
    baseline = _result(
        {"bm25": (0.2, 0.4, 0.6)},
        manifest={"query_ids": ["/secret/path"]},
    )
    candidate = _result(
        {"bm25": (0.2, 0.4, 0.6)},
        manifest={"query_ids": ["/other/path"]},
    )
    with pytest.raises(IncomparableRunError) as captured:
        compare_runs(baseline, candidate)
    message = str(captured.value)
    assert "/secret/path" not in message
    assert "/other/path" not in message
    manifest_issue = next(
        issue for issue in captured.value.issues if issue.field == "manifest.query_ids"
    )
    assert manifest_issue.baseline_value == ["/secret/path"]
    assert manifest_issue.candidate_value == ["/other/path"]


def test_retriever_names_are_not_interpolated_into_incomparable_error_message() -> None:
    baseline = _result(
        {"/secret/retriever": (0.2, 0.4, 0.6)},
        retrievers=("/secret/retriever",),
    )
    candidate = _result(
        {"/other/retriever": (0.2, 0.4, 0.6)},
        retrievers=("/other/retriever",),
    )
    with pytest.raises(IncomparableRunError) as captured:
        compare_runs(baseline, candidate)
    message = str(captured.value)
    assert "/secret/retriever" not in message
    assert "/other/retriever" not in message


def test_common_retriever_query_ids_must_match_manifest() -> None:
    baseline = _result({"bm25": (0.2, 0.4, 0.6)})
    candidate_base = _result({"bm25": (0.2, 0.4, 0.6)})
    candidate = EvaluationResult(
        run_id=candidate_base.run_id,
        metrics=candidate_base.metrics,
        query_results={"bm25": candidate_base.query_results["bm25"][:2]},
        manifest=candidate_base.manifest,
    )
    report = check_comparability(baseline, candidate)
    assert any(
        issue.field == "query_results[bm25].query_ids" for issue in report.issues
    )


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf")])
def test_nonfinite_metric_is_rejected_during_comparison(
    bad_value: float,
) -> None:
    baseline = _result({"bm25": (0.2, 0.4, 0.6)})
    metrics = baseline.metrics["bm25"]
    object.__setattr__(
        metrics,
        "metrics_by_cutoff",
        {1: {"recall": bad_value}, 3: {"recall": bad_value}},
    )
    candidate = _result({"bm25": (0.2, 0.4, 0.6)})
    with pytest.raises(EvaluationError):
        compare_runs(baseline, candidate)


def test_json_round_trip_result_can_be_compared() -> None:
    baseline = _result({"bm25": (0.2, 0.4, 0.6)}, latency=True)
    candidate = EvaluationResult.from_json(baseline.to_json())
    comparison = compare_runs(baseline, candidate)
    assert comparison.metrics["bm25"][0].aggregate.absolute_delta == 0.0


def test_tiny_nonzero_baseline_has_defined_relative_delta() -> None:
    baseline = _result({"bm25": (1e-13, 1e-13, 1e-13)})
    candidate = _result({"bm25": (2e-13, 2e-13, 2e-13)})
    delta = compare_runs(baseline, candidate).metrics["bm25"][0].aggregate
    assert delta.relative_status == "defined"
    assert delta.relative_delta == pytest.approx(1.0)


def test_runtime_changes_are_non_blocking_experimental_differences() -> None:
    baseline = _result(
        {"bm25": (0.2, 0.4, 0.6)},
        manifest={"runtime": {"started_at_utc": "first"}},
    )
    candidate = _result(
        {"bm25": (0.2, 0.4, 0.6)},
        manifest={"runtime": {"started_at_utc": "second"}},
    )

    report = check_comparability(baseline, candidate)

    assert report.comparable
    runtime = next(
        issue for issue in report.variable_differences if issue.field == "runtime"
    )
    assert not runtime.blocking


def test_comparison_models_reject_invalid_values() -> None:
    with pytest.raises(EvaluationError):
        ComparisonTolerance(absolute=-1.0)
    with pytest.raises(EvaluationError):
        ComparisonTolerance(relative="bad")  # type: ignore[arg-type]
    with pytest.raises(EvaluationError):
        ComparabilityIssue(field="", reason="bad")
    with pytest.raises(EvaluationError):
        ComparabilityIssue(field="x", reason="", blocking=1)  # type: ignore[arg-type]
    with pytest.raises(EvaluationError):
        ComparabilityReport(issues=(object(),))  # type: ignore[arg-type]
    with pytest.raises(EvaluationError):
        ComparabilityReport(
            issues=(ComparabilityIssue("x", "diagnostic", blocking=False),)
        )
    with pytest.raises(EvaluationError):
        ComparabilityReport(diagnostics=(ComparabilityIssue("x", "blocking"),))
    with pytest.raises(EvaluationError):
        ComparabilityReport(common_retrievers=("",))
    with pytest.raises(EvaluationError):
        QueryDeltaExtreme("", 0.0, 0.0)
    with pytest.raises(EvaluationError):
        QueryDeltaExtreme("q", float("inf"), 0.0)


_UNENCODABLE = "\ud800bad"


def test_comparability_issue_rejects_unencodable_text() -> None:
    for changes, field_name in (
        ({"field": _UNENCODABLE}, "ComparabilityIssue.field"),
        ({"reason": _UNENCODABLE}, "ComparabilityIssue.reason"),
    ):
        values: dict[str, object] = {"field": "x", "reason": "valid"}
        values.update(changes)
        message = f"{field_name} contains text that cannot be encoded as UTF-8"
        with pytest.raises(EvaluationError, match=rf"^{re.escape(message)}$"):
            ComparabilityIssue(**values)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "field_name", ["common_retrievers", "added_retrievers", "removed_retrievers"]
)
def test_comparability_report_rejects_unencodable_retriever_names(
    field_name: str,
) -> None:
    message = (
        f"ComparabilityReport.{field_name} "
        "contains text that cannot be encoded as UTF-8"
    )
    with pytest.raises(EvaluationError, match=rf"^{re.escape(message)}$"):
        ComparabilityReport(**{field_name: (_UNENCODABLE,)})  # type: ignore[arg-type]


def test_query_delta_extreme_rejects_unencodable_query_id() -> None:
    message = "QueryDeltaExtreme.query_id contains text that cannot be encoded as UTF-8"
    with pytest.raises(EvaluationError, match=rf"^{re.escape(message)}$"):
        QueryDeltaExtreme(_UNENCODABLE, 0.0, 0.0)


@pytest.mark.parametrize("field_name", ["retriever", "metric", "query_id"])
def test_metric_delta_rejects_unencodable_text(field_name: str) -> None:
    message = f"MetricDelta.{field_name} contains text that cannot be encoded as UTF-8"
    with pytest.raises(EvaluationError, match=rf"^{re.escape(message)}$"):
        _valid_delta(**{field_name: _UNENCODABLE})


@pytest.mark.parametrize("field_name", ["baseline_run_id", "candidate_run_id"])
def test_run_comparison_rejects_unencodable_run_ids(field_name: str) -> None:
    values: dict[str, object] = {
        "baseline_run_id": "baseline",
        "candidate_run_id": "candidate",
        "comparability": ComparabilityReport(),
        "metrics": {},
    }
    values[field_name] = _UNENCODABLE
    message = (
        f"RunComparison.{field_name} contains text that cannot be encoded as UTF-8"
    )
    with pytest.raises(EvaluationError, match=rf"^{re.escape(message)}$"):
        RunComparison(**values)  # type: ignore[arg-type]


def test_run_comparison_rejects_unencodable_metric_names() -> None:
    message = "RunComparison.metrics contains text that cannot be encoded as UTF-8"
    with pytest.raises(EvaluationError, match=rf"^{re.escape(message)}$"):
        RunComparison(
            "baseline", "candidate", ComparabilityReport(), {_UNENCODABLE: ()}
        )


def _valid_delta(**changes: object) -> MetricDelta:
    values: dict[str, object] = {
        "retriever": "bm25",
        "metric": "recall",
        "cutoff": 1,
        "baseline": 0.5,
        "candidate": 0.6,
        "absolute_delta": 0.1,
        "relative_delta": 0.2,
        "relative_status": "defined",
        "classification": "improved",
        "direction": "higher_is_better",
    }
    values.update(changes)
    return MetricDelta(**values)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "changes",
    [
        {"retriever": ""},
        {"metric": ""},
        {"cutoff": 0},
        {"baseline": float("nan")},
        {"relative_delta": float("inf")},
        {"relative_status": "other"},
        {"classification": "other"},
        {"direction": "other"},
        {"query_id": ""},
    ],
)
def test_metric_delta_rejects_invalid_values(changes: dict[str, object]) -> None:
    with pytest.raises(EvaluationError):
        _valid_delta(**changes)


def test_comparison_models_reject_invalid_nested_values() -> None:
    delta = _valid_delta()
    extreme = QueryDeltaExtreme("q1", 0.1, 0.1)
    with pytest.raises(EvaluationError):
        MetricComparison("bm25", "recall", 1, object())  # type: ignore[arg-type]
    with pytest.raises(EvaluationError):
        MetricComparison("dense", "recall", 1, delta)
    with pytest.raises(EvaluationError):
        MetricComparison("bm25", "recall", 1, delta, query_deltas=(object(),))  # type: ignore[arg-type]
    with pytest.raises(EvaluationError):
        MetricComparison("bm25", "recall", 1, delta, query_deltas=(delta,))
    with pytest.raises(EvaluationError):
        MetricComparison(
            "bm25",
            "recall",
            1,
            delta,
            query_deltas=(_valid_delta(retriever="dense", query_id="q1"),),
        )
    with pytest.raises(EvaluationError):
        MetricComparison("bm25", "recall", 1, delta, best=object())  # type: ignore[arg-type]
    with pytest.raises(EvaluationError):
        MetricComparison("bm25", "recall", 1, delta, worst=object())  # type: ignore[arg-type]
    assert (
        MetricComparison(
            "bm25",
            "recall",
            1,
            delta,
            query_deltas=(_valid_delta(query_id="q1"),),
            best=extreme,
            worst=extreme,
        ).delta
        == delta
    )
    with pytest.raises(EvaluationError):
        RunComparison("", "candidate", ComparabilityReport(), {})
    with pytest.raises(EvaluationError):
        RunComparison("baseline", "candidate", object(), {})  # type: ignore[arg-type]
    with pytest.raises(EvaluationError):
        RunComparison("baseline", "candidate", ComparabilityReport(), [])  # type: ignore[arg-type]
    with pytest.raises(EvaluationError):
        RunComparison("baseline", "candidate", ComparabilityReport(), {"": ()})
    with pytest.raises(EvaluationError):
        RunComparison(
            "baseline",
            "candidate",
            ComparabilityReport(),
            {"bm25": (object(),)},  # type: ignore[arg-type]
        )


def test_public_comparison_input_validation() -> None:
    result = _result({"bm25": (0.2, 0.4, 0.6)})
    with pytest.raises(EvaluationError):
        check_comparability(cast(EvaluationResult, object()), result)
    with pytest.raises(EvaluationError):
        check_comparability(result, cast(EvaluationResult, object()))
    with pytest.raises(EvaluationError):
        compare_runs(result, result, tolerance=cast(ComparisonTolerance, object()))


def test_comparability_issue_rejects_non_boolean_blocking() -> None:
    with pytest.raises(EvaluationError, match="blocking must be boolean"):
        ComparabilityIssue(field="x", reason="valid reason", blocking=1)  # type: ignore[arg-type]


@pytest.mark.parametrize("delta", ["bad", True])
def test_query_delta_extreme_rejects_non_numeric_delta(delta: object) -> None:
    with pytest.raises(EvaluationError, match="must be a finite number"):
        QueryDeltaExtreme("q", delta, 0.0)  # type: ignore[arg-type]


def test_report_alias_properties_expose_issues() -> None:
    issue = ComparabilityIssue("field", "reason")
    report = ComparabilityReport(issues=(issue,))

    assert report.blocking_issues == (issue,)
    assert report.reasons == (issue,)
    assert not report.is_comparable
    assert ComparabilityReport().is_comparable


def test_run_comparison_retrievers_alias_matches_metrics() -> None:
    comparison = compare_runs(
        _result({"bm25": (0.2, 0.4, 0.6)}),
        _result({"bm25": (0.4, 0.4, 0.2)}),
    )

    assert comparison.retrievers == comparison.metrics


def test_strict_field_missing_from_baseline_is_blocking() -> None:
    baseline_base = _result({"bm25": (0.2, 0.4, 0.6)})
    baseline_manifest = dict(baseline_base.manifest)
    baseline_manifest.pop("dataset_hash")
    baseline = EvaluationResult(
        run_id=baseline_base.run_id,
        metrics=baseline_base.metrics,
        query_results=baseline_base.query_results,
        manifest=baseline_manifest,
    )
    candidate = _result({"bm25": (0.2, 0.4, 0.6)})

    report = check_comparability(baseline, candidate)

    assert any(
        issue.field == "manifest.dataset_hash"
        and issue.reason == "missing from baseline"
        and issue.blocking
        for issue in report.issues
    )


@pytest.mark.parametrize(
    "query_ids",
    [
        ["q1", " ", "q3"],
        ["q1", "q1", "q2"],
    ],
)
def test_malformed_query_ids_are_missing_or_invalid(
    query_ids: list[str],
) -> None:
    baseline = _result({"bm25": (0.2, 0.4, 0.6)}, manifest={"query_ids": query_ids})
    candidate = _result({"bm25": (0.2, 0.4, 0.6)}, manifest={"query_ids": query_ids})

    report = check_comparability(baseline, candidate)

    assert not report.comparable
    assert any(
        issue.field == "manifest.query_ids"
        and issue.reason == "missing or invalid in baseline"
        and issue.blocking
        for issue in report.issues
    )
    assert any(
        issue.field == "manifest.query_ids"
        and issue.reason == "missing or invalid in candidate"
        and issue.blocking
        for issue in report.issues
    )


@pytest.mark.parametrize("top_k", [3, [1, 0], [True, 3], [1, 1]])
def test_malformed_top_k_is_invalid_in_baseline(top_k: object) -> None:
    baseline = _result({"bm25": (0.2, 0.4, 0.6)}, manifest={"top_k": top_k})
    candidate = _result({"bm25": (0.2, 0.4, 0.6)}, manifest={"top_k": top_k})

    report = check_comparability(baseline, candidate)

    assert any(
        issue.field == "manifest.top_k"
        and issue.reason == "invalid in baseline"
        and issue.blocking
        for issue in report.issues
    )


def test_invalid_candidate_top_k_is_blocking() -> None:
    baseline = _result({"bm25": (0.2, 0.4, 0.6)})
    candidate = _result({"bm25": (0.2, 0.4, 0.6)}, manifest={"top_k": []})

    report = check_comparability(baseline, candidate)

    assert any(
        issue.field == "manifest.top_k"
        and issue.reason == "invalid in candidate"
        and issue.blocking
        for issue in report.issues
    )


def test_top_k_values_differ_when_each_side_matches_its_own_cutoffs() -> None:
    baseline = _result({"bm25": (0.2, 0.4, 0.6)})
    queries = tuple(
        QueryEvaluation(
            query_id=query_id,
            retrieved_ids=(),
            metrics_by_cutoff={1: {"recall": 0.4}},
        )
        for query_id in ("q1", "q2", "q3")
    )
    candidate = EvaluationResult(
        run_id="run-id",
        metrics={"bm25": RetrieverMetrics({1: {"recall": 0.4}})},
        query_results={"bm25": queries},
        manifest={
            "dataset_hash": "dataset-hash",
            "query_ids": ["q1", "q2", "q3"],
            "relevance_level": "document",
            "metric_version": 1,
            "top_k": [1],
        },
    )

    report = check_comparability(baseline, candidate)

    assert any(
        issue.field == "manifest.top_k"
        and issue.reason == "values differ"
        and issue.blocking
        for issue in report.issues
    )


def test_latency_missing_from_baseline_is_diagnostic() -> None:
    baseline = _result({"bm25": (0.2, 0.4, 0.6)})
    candidate = _result({"bm25": (0.2, 0.4, 0.6)}, latency=True)

    report = check_comparability(baseline, candidate)

    assert report.comparable
    assert any(
        item.field == "latency"
        and item.reason == "latency is missing from baseline"
        and not item.blocking
        for item in report.diagnostics
    )


def _bootstrap_comparison(deltas: Sequence[float]) -> MetricComparison:
    query_deltas = tuple(
        _valid_delta(
            baseline=0.5,
            candidate=0.5 + delta,
            absolute_delta=delta,
            relative_delta=delta / 0.5,
            classification=(
                "improved" if delta > 0 else "regressed" if delta < 0 else "unchanged"
            ),
            query_id=f"q{index}",
        )
        for index, delta in enumerate(deltas)
    )
    aggregate = _valid_delta(
        baseline=0.5,
        candidate=0.5 + sum(deltas) / len(deltas),
        absolute_delta=sum(deltas) / len(deltas),
        relative_delta=sum(deltas) / len(deltas) / 0.5,
        classification="improved" if sum(deltas) > 0 else "unchanged",
    )
    return MetricComparison("bm25", "recall", 1, aggregate, query_deltas=query_deltas)


def test_bootstrap_rejects_overflowing_confidence_level() -> None:
    with pytest.raises(EvaluationError, match="confidence_level"):
        bootstrap_metric_delta(
            _bootstrap_comparison([0.5, 0.5]),
            confidence_level=10**400,  # type: ignore[arg-type]
        )


def test_bootstrap_rejects_non_numeric_confidence_level() -> None:
    with pytest.raises(EvaluationError, match="confidence_level"):
        bootstrap_metric_delta(
            _bootstrap_comparison([0.5, 0.5]),
            confidence_level="0.95",  # type: ignore[arg-type]
        )


def test_bootstrap_constant_deltas_have_a_point_interval() -> None:
    result = bootstrap_metric_delta(_bootstrap_comparison([0.5, 0.5, 0.5]))

    assert result.retriever == "bm25"
    assert result.metric == "recall"
    assert result.cutoff == 1
    assert result.direction == "higher_is_better"
    assert result.query_count == 3
    assert result.observed_delta == 0.5
    assert result.ci_lower == 0.5
    assert result.ci_upper == 0.5
    assert result.p_value == 0.0
    assert result.significant is True
    assert result.resamples == 1000
    assert result.seed == 42
    assert result.confidence_level == 0.95


def test_bootstrap_zero_deltas_are_not_significant() -> None:
    result = bootstrap_metric_delta(_bootstrap_comparison([0.0, 0.0, 0.0]))

    assert result.observed_delta == 0.0
    assert result.ci_lower == 0.0
    assert result.ci_upper == 0.0
    assert result.p_value == 1.0
    assert result.significant is False


def test_bootstrap_symmetric_deltas_straddle_zero() -> None:
    comparison = _bootstrap_comparison([-0.5, 0.5])
    result = bootstrap_metric_delta(comparison, resamples=2000)

    assert result.observed_delta == 0.0
    assert result.ci_lower == -0.5
    assert result.ci_upper == 0.5
    assert result.p_value > 0.5
    assert result.significant is False
    assert bootstrap_metric_delta(comparison, resamples=2000) == result


def test_bootstrap_matches_compare_runs_aggregate_delta() -> None:
    baseline = _result({"bm25": (0.2, 0.4, 0.6)})
    candidate = _result({"bm25": (0.4, 0.6, 0.8)})
    comparison = compare_runs(baseline, candidate)
    metric_comparison = comparison.metrics["bm25"][0]

    result = bootstrap_metric_delta(metric_comparison, resamples=500)

    assert result.observed_delta == pytest.approx(
        metric_comparison.aggregate.absolute_delta
    )
    assert result.ci_lower > 0.0
    assert result.significant is True


def test_bootstrap_rejects_invalid_arguments() -> None:
    comparison = _bootstrap_comparison([0.5])
    with pytest.raises(EvaluationError, match="MetricComparison"):
        bootstrap_metric_delta(object())  # type: ignore[arg-type]
    with pytest.raises(EvaluationError, match="resamples"):
        bootstrap_metric_delta(comparison, resamples=0)
    with pytest.raises(EvaluationError, match="resamples"):
        bootstrap_metric_delta(comparison, resamples=True)
    with pytest.raises(EvaluationError, match="confidence_level"):
        bootstrap_metric_delta(comparison, confidence_level=1.0)
    with pytest.raises(EvaluationError, match="confidence_level"):
        bootstrap_metric_delta(comparison, confidence_level=0.0)
    with pytest.raises(EvaluationError, match="seed"):
        bootstrap_metric_delta(comparison, seed="42")  # type: ignore[arg-type]
    empty = MetricComparison("bm25", "recall", 1, _valid_delta(), query_deltas=())
    with pytest.raises(EvaluationError, match="per-query"):
        bootstrap_metric_delta(empty)


def _bootstrap_delta_kwargs() -> dict[str, object]:
    return {
        "retriever": "bm25",
        "metric": "recall",
        "cutoff": 1,
        "direction": "higher_is_better",
        "query_count": 3,
        "observed_delta": 0.5,
        "ci_lower": 0.4,
        "ci_upper": 0.6,
        "confidence_level": 0.95,
        "resamples": 1000,
        "seed": 42,
        "p_value": 0.01,
        "significant": True,
    }


def test_bootstrap_delta_rejects_inconsistent_values() -> None:
    values = _bootstrap_delta_kwargs()
    assert BootstrapDelta(**values)  # type: ignore[arg-type]
    for changes in (
        {"ci_lower": 0.7},
        {"p_value": 1.5},
        {"significant": False},
        {"confidence_level": 1.0},
        {"query_count": 0},
        {"seed": True},
        {"direction": "other"},
    ):
        bad = dict(values)
        bad.update(changes)
        with pytest.raises(EvaluationError):
            BootstrapDelta(**bad)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"retriever": " "}, "BootstrapDelta.retriever must be non-empty"),
        ({"metric": ""}, "BootstrapDelta.metric must be non-empty"),
        ({"cutoff": 0}, "BootstrapDelta.cutoff must be positive or None"),
        ({"cutoff": True}, "BootstrapDelta.cutoff must be positive or None"),
        ({"resamples": 0}, "BootstrapDelta.resamples must be positive"),
        ({"resamples": True}, "BootstrapDelta.resamples must be positive"),
        ({"significant": "yes"}, "BootstrapDelta.significant must be boolean"),
    ],
)
def test_bootstrap_delta_rejects_invalid_fields(
    changes: dict[str, object], message: str
) -> None:
    bad = _bootstrap_delta_kwargs()
    bad.update(changes)
    with pytest.raises(EvaluationError, match=message):
        BootstrapDelta(**bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("field_name", ["retriever", "metric"])
def test_bootstrap_delta_rejects_unencodable_names(field_name: str) -> None:
    bad = _bootstrap_delta_kwargs()
    bad[field_name] = "\ud800bad"
    message = (
        f"BootstrapDelta.{field_name} contains text that cannot be encoded as UTF-8"
    )
    with pytest.raises(EvaluationError, match=f"^{re.escape(message)}$"):
        BootstrapDelta(**bad)  # type: ignore[arg-type]


def test_bootstrap_delta_accepts_non_ascii_names() -> None:
    values = _bootstrap_delta_kwargs()
    values.update({"retriever": "検索-bm25", "metric": "再現率"})
    delta = BootstrapDelta(**values)  # type: ignore[arg-type]

    assert delta.retriever == "検索-bm25"
    assert delta.metric == "再現率"


def test_bootstrap_delta_to_dict_matches_values() -> None:
    delta = BootstrapDelta(**_bootstrap_delta_kwargs())  # type: ignore[arg-type]

    payload = delta.to_dict()

    assert payload == {
        "ci_lower": 0.4,
        "ci_upper": 0.6,
        "confidence_level": 0.95,
        "cutoff": 1,
        "direction": "higher_is_better",
        "metric": "recall",
        "observed_delta": 0.5,
        "p_value": 0.01,
        "query_count": 3,
        "resamples": 1000,
        "retriever": "bm25",
        "seed": 42,
        "significant": True,
    }
    assert list(payload) == sorted(payload)


def test_bootstrap_delta_to_dict_with_cutoff_none() -> None:
    values = _bootstrap_delta_kwargs()
    values["cutoff"] = None
    delta = BootstrapDelta(**values)  # type: ignore[arg-type]

    assert delta.to_dict()["cutoff"] is None


def test_bootstrap_delta_to_dict_is_json_serializable_utf8() -> None:
    values = _bootstrap_delta_kwargs()
    values.update({"retriever": "検索-bm25", "metric": "再現率"})
    delta = BootstrapDelta(**values)  # type: ignore[arg-type]

    payload = delta.to_dict()
    encoded = json.dumps(payload, allow_nan=False, ensure_ascii=False).encode("utf-8")

    assert json.loads(encoded.decode("utf-8")) == payload
    assert payload["retriever"] == "検索-bm25"
    assert payload["metric"] == "再現率"


def test_bootstrap_metric_delta_result_to_dict() -> None:
    result = bootstrap_metric_delta(_bootstrap_comparison([0.5, 0.5, 0.5]))

    payload = result.to_dict()

    assert payload["retriever"] == result.retriever
    assert payload["observed_delta"] == result.observed_delta
    assert payload["ci_lower"] == result.ci_lower
    assert payload["significant"] == result.significant


def test_bootstrap_exact_percentile_positions_use_order_statistics() -> None:
    # 41 resamples at confidence 0.75 put both quantile positions on
    # exact sorted indices (0.125 * 40 == 5.0 and 0.875 * 40 == 35.0 in
    # binary floating point), so the endpoints are single resample
    # means rather than interpolations between neighbours.
    result = bootstrap_metric_delta(
        _bootstrap_comparison([0.0, 0.3, 0.7, 1.0]),
        resamples=41,
        confidence_level=0.75,
    )

    assert result.confidence_level == 0.75
    assert result.observed_delta == 0.5
    assert result.ci_lower == pytest.approx(0.25)
    assert result.ci_upper == pytest.approx(0.675)
    assert result.p_value == 0.0
    assert result.significant is True


@pytest.mark.parametrize("field_name", ["absolute", "relative"])
def test_comparison_tolerance_rejects_int_that_overflows_float(
    field_name: str,
) -> None:
    with pytest.raises(
        EvaluationError,
        match=rf"tolerance\.{field_name} must be a finite non-negative number",
    ) as raised:
        ComparisonTolerance(**{field_name: 10**400})  # type: ignore[arg-type]

    assert isinstance(raised.value.__cause__, OverflowError)


def test_metric_delta_rejects_int_that_overflows_float() -> None:
    with pytest.raises(
        EvaluationError, match=r"MetricDelta\.baseline must be a finite number"
    ) as raised:
        _valid_delta(baseline=10**400)

    assert isinstance(raised.value.__cause__, OverflowError)


def test_query_delta_extreme_rejects_int_that_overflows_float() -> None:
    with pytest.raises(
        EvaluationError, match="query delta must be a finite number"
    ) as raised:
        QueryDeltaExtreme("q", 10**400, 0.0)  # type: ignore[arg-type]

    assert isinstance(raised.value.__cause__, OverflowError)


def test_run_comparison_to_dict_serializes_complete_structure() -> None:
    baseline = _result({"bm25": (0.2, 0.4, 0.6)}, latency=True)
    candidate = _result({"bm25": (0.4, 0.4, 0.2)}, latency=True)

    payload = compare_runs(baseline, candidate).to_dict()

    assert payload["baseline_run_id"] == "run-id"
    assert payload["candidate_run_id"] == "run-id"
    comparability = cast(dict[str, object], payload["comparability"])
    assert comparability["comparable"] is True
    assert comparability["common_retrievers"] == ["bm25"]
    assert comparability["issues"] == []
    diagnostics = cast(list[dict[str, object]], comparability["diagnostics"])
    assert [item["field"] for item in diagnostics] == ["latency[bm25].per_query"]
    assert diagnostics[0]["blocking"] is False
    variable = cast(list[dict[str, object]], comparability["variable_differences"])
    assert variable == []
    metrics = cast(dict[str, list[dict[str, object]]], payload["metrics"])
    assert list(metrics) == ["bm25"]
    recall = metrics["bm25"][0]
    assert recall["retriever"] == "bm25"
    assert recall["metric"] == "recall"
    assert recall["cutoff"] == 1
    aggregate = cast(dict[str, object], recall["aggregate"])
    assert aggregate["baseline"] == pytest.approx(0.4)
    assert aggregate["candidate"] == pytest.approx(1.0 / 3.0)
    assert aggregate["absolute_delta"] == pytest.approx(-0.0666666666667)
    assert aggregate["relative_status"] == "defined"
    assert aggregate["classification"] == "regressed"
    assert aggregate["direction"] == "higher_is_better"
    assert aggregate["query_id"] is None
    query_deltas = cast(list[dict[str, object]], recall["query_deltas"])
    assert [delta["query_id"] for delta in query_deltas] == ["q1", "q2", "q3"]
    assert query_deltas[0]["baseline"] == pytest.approx(0.2)
    assert query_deltas[0]["candidate"] == pytest.approx(0.4)
    best = cast(dict[str, object], recall["best"])
    worst = cast(dict[str, object], recall["worst"])
    assert best["query_id"] == "q1"
    assert best["delta"] == pytest.approx(0.2)
    assert worst["query_id"] == "q3"
    assert worst["directional_delta"] == pytest.approx(-0.4)
    latency = metrics["bm25"][-1]
    assert latency["metric"] == "latency_max_ms"
    assert latency["cutoff"] is None
    assert latency["best"] is None
    assert latency["worst"] is None
    assert latency["query_deltas"] == []


def test_metric_delta_to_dict_matches_application_row_shape() -> None:
    comparison = compare_runs(
        _result({"bm25": (0.2, 0.4, 0.6)}),
        _result({"bm25": (0.4, 0.4, 0.2)}),
    )
    aggregate = comparison.metrics["bm25"][0].aggregate

    payload = aggregate.to_dict()

    assert set(payload) == {
        "absolute_delta",
        "baseline",
        "candidate",
        "classification",
        "cutoff",
        "direction",
        "metric",
        "query_id",
        "relative_delta",
        "relative_status",
        "retriever",
    }
    assert payload["relative_delta"] == pytest.approx(-1.0 / 6.0)


def test_run_comparison_to_json_is_deterministic_and_parseable() -> None:
    comparison = compare_runs(
        _result({"bm25": (0.2, 0.4, 0.6)}),
        _result({"bm25": (0.4, 0.4, 0.2)}),
    )

    text = comparison.to_json()

    assert text.endswith("\n")
    assert json.loads(text) == comparison.to_dict()
    assert comparison.to_json() == text


def test_run_comparison_to_dict_returns_fresh_containers() -> None:
    comparison = compare_runs(
        _result({"bm25": (0.2, 0.4, 0.6)}),
        _result({"bm25": (0.4, 0.4, 0.2)}),
    )

    payload = comparison.to_dict()
    metrics = cast(dict[str, object], payload["metrics"])
    metrics["injected"] = []

    assert "injected" not in comparison.to_dict()["metrics"]


def test_run_comparison_save_json_writes_parseable_file(tmp_path: Path) -> None:
    comparison = compare_runs(
        _result({"bm25": (0.2, 0.4, 0.6)}),
        _result({"bm25": (0.4, 0.4, 0.2)}),
    )
    path = tmp_path / "nested" / "comparison.json"

    comparison.save_json(path)

    assert path.read_text(encoding="utf-8") == comparison.to_json()
    assert json.loads(path.read_text(encoding="utf-8")) == comparison.to_dict()


def test_comparability_serialization_includes_issue_values() -> None:
    report = ComparabilityReport(
        issues=(
            ComparabilityIssue(
                field="manifest.top_k",
                reason="values differ",
                baseline_value=[1, 3],
                candidate_value=[1, 5],
            ),
        ),
        diagnostics=(
            ComparabilityIssue(
                field="latency",
                reason="latency is missing from candidate",
                baseline_value=True,
                candidate_value=False,
                blocking=False,
            ),
        ),
        variable_differences=(
            ComparabilityIssue(
                field="seed",
                reason="experimental variable differs",
                baseline_value=42,
                candidate_value=43,
                blocking=False,
            ),
        ),
        common_retrievers=("bm25",),
        removed_retrievers=("keyword",),
    )
    comparison = RunComparison(
        baseline_run_id="baseline",
        candidate_run_id="candidate",
        comparability=report,
        metrics={},
    )

    payload = comparison.to_dict()
    comparability = cast(dict[str, object], payload["comparability"])

    assert comparability["comparable"] is False
    assert comparability["removed_retrievers"] == ["keyword"]
    issues = cast(list[dict[str, object]], comparability["issues"])
    assert issues[0]["baseline_value"] == [1, 3]
    assert issues[0]["blocking"] is True
    diagnostics = cast(list[dict[str, object]], comparability["diagnostics"])
    assert diagnostics[0]["candidate_value"] is False
    assert json.loads(comparison.to_json()) == payload


def test_run_comparison_to_json_wraps_unserializable_state() -> None:
    report = ComparabilityReport(
        issues=(
            ComparabilityIssue(
                field="manifest.custom",
                reason="values differ",
                baseline_value=object(),  # type: ignore[arg-type]
            ),
        ),
    )
    comparison = RunComparison(
        baseline_run_id="baseline",
        candidate_run_id="candidate",
        comparability=report,
        metrics={},
    )

    with pytest.raises(EvaluationError, match="could not be serialized") as raised:
        comparison.to_json()

    assert isinstance(raised.value.__cause__, TypeError)


def test_run_comparison_save_json_wraps_write_errors(tmp_path: Path) -> None:
    comparison = compare_runs(
        _result({"bm25": (0.2, 0.4, 0.6)}),
        _result({"bm25": (0.4, 0.4, 0.2)}),
    )
    directory = tmp_path / "already-a-directory"
    directory.mkdir()

    with pytest.raises(EvaluationError, match="could not be saved"):
        comparison.save_json(directory)


def test_comparability_issue_to_dict_copies_nested_values() -> None:
    issue = ComparabilityIssue(
        field="manifest.top_k",
        reason="values differ",
        baseline_value=[1, 3],
        candidate_value={"cutoffs": [1, 5]},
    )

    payload = issue.to_dict()
    baseline_value = cast(list[object], payload["baseline_value"])
    baseline_value.append(7)
    candidate_value = cast(dict[str, list[object]], payload["candidate_value"])
    candidate_value["cutoffs"].append(9)

    assert issue.to_dict()["baseline_value"] == [1, 3]
    assert issue.to_dict()["candidate_value"] == {"cutoffs": [1, 5]}


def test_run_comparison_to_json_wraps_excessively_nested_values() -> None:
    nested: list[object] = []
    current = nested
    for _ in range(2000):
        child: list[object] = []
        current.append(child)
        current = child
    report = ComparabilityReport(
        issues=(
            ComparabilityIssue(
                field="manifest.custom",
                reason="values differ",
                baseline_value=nested,  # type: ignore[arg-type]
            ),
        ),
    )
    comparison = RunComparison(
        baseline_run_id="baseline",
        candidate_run_id="candidate",
        comparability=report,
        metrics={},
    )

    with pytest.raises(EvaluationError, match="could not be serialized"):
        comparison.to_json()


def test_run_comparison_to_json_rejects_non_finite_issue_values() -> None:
    report = ComparabilityReport(
        issues=(
            ComparabilityIssue(
                field="manifest.custom",
                reason="values differ",
                baseline_value=float("nan"),
            ),
        ),
    )
    comparison = RunComparison(
        baseline_run_id="baseline",
        candidate_run_id="candidate",
        comparability=report,
        metrics={},
    )

    with pytest.raises(EvaluationError, match="could not be serialized") as raised:
        comparison.to_json()

    assert isinstance(raised.value.__cause__, ValueError)
