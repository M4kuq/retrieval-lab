"""Typed evaluation results and canonical JSON serialization."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import cast

from retrieval_lab.evaluation.latency import LatencyStats
from retrieval_lab.exceptions import EvaluationError

from ._validation import (
    normalize_json_mapping,
    require_finite_float,
    require_non_empty_string,
    require_positive_int,
)
from .gates import QualityGateReport, QualityGateResult
from .json_types import JSONValue


def _normalize_metrics(
    values: Mapping[int, Mapping[str, float]],
    *,
    owner: str,
) -> Mapping[int, Mapping[str, float]]:
    if not isinstance(values, Mapping) or not values:
        raise EvaluationError(f"{owner}.metrics_by_cutoff must not be empty")

    normalized: dict[int, Mapping[str, float]] = {}
    for raw_cutoff, raw_metrics in values.items():
        cutoff = require_positive_int(
            raw_cutoff,
            field_name=f"{owner}.metrics_by_cutoff cutoff",
            error_type=EvaluationError,
        )
        if not isinstance(raw_metrics, Mapping) or not raw_metrics:
            raise EvaluationError(
                f"{owner}.metrics_by_cutoff[{cutoff}] must not be empty"
            )
        metrics: dict[str, float] = {}
        for raw_name, raw_value in raw_metrics.items():
            name = require_non_empty_string(
                raw_name,
                field_name=f"{owner}.metrics_by_cutoff[{cutoff}] metric name",
                error_type=EvaluationError,
            )
            metrics[name] = require_finite_float(
                raw_value,
                field_name=f"{owner}.metrics_by_cutoff[{cutoff}][{name!r}]",
                error_type=EvaluationError,
            )
        normalized[cutoff] = MappingProxyType(metrics)
    return MappingProxyType(dict(sorted(normalized.items())))


def _flatten_metrics(
    metrics_by_cutoff: Mapping[int, Mapping[str, float]],
) -> dict[str, float]:
    return {
        f"{name}@{cutoff}": value
        for cutoff, metrics in metrics_by_cutoff.items()
        for name, value in sorted(metrics.items())
    }


@dataclass(frozen=True)
class QueryEvaluation:
    """Per-query ranking evidence and metric values at each cutoff."""

    query_id: str
    retrieved_ids: tuple[str, ...]
    metrics_by_cutoff: Mapping[int, Mapping[str, float]]
    search_latency_ms: float | None = None
    warnings: tuple[str, ...] = ()
    retrieved_ids_by_cutoff: Mapping[int, tuple[str, ...]] | None = None

    def __post_init__(self) -> None:
        query_id = require_non_empty_string(
            self.query_id,
            field_name="QueryEvaluation.query_id",
            error_type=EvaluationError,
        )
        if isinstance(self.retrieved_ids, (str, bytes)) or not isinstance(
            self.retrieved_ids, Sequence
        ):
            raise EvaluationError(
                f"QueryEvaluation[{query_id!r}].retrieved_ids must be a sequence"
            )
        retrieved_ids = tuple(
            require_non_empty_string(
                item,
                field_name=f"QueryEvaluation[{query_id!r}].retrieved_ids item",
                error_type=EvaluationError,
            )
            for item in self.retrieved_ids
        )
        try:
            retrieved_unique = len(set(retrieved_ids)) == len(retrieved_ids)
        except TypeError as exc:
            raise EvaluationError(
                f"QueryEvaluation[{query_id!r}].retrieved_ids item must be "
                "a non-empty string"
            ) from exc
        if not retrieved_unique:
            raise EvaluationError(
                f"QueryEvaluation[{query_id!r}].retrieved_ids must be unique"
            )
        object.__setattr__(self, "query_id", query_id)
        object.__setattr__(self, "retrieved_ids", retrieved_ids)
        normalized_metrics = _normalize_metrics(
            self.metrics_by_cutoff,
            owner=f"QueryEvaluation[{query_id!r}]",
        )
        object.__setattr__(self, "metrics_by_cutoff", normalized_metrics)
        evidence = self.retrieved_ids_by_cutoff
        if evidence is not None:
            if not isinstance(evidence, Mapping):
                raise EvaluationError(
                    f"QueryEvaluation[{query_id!r}].retrieved_ids_by_cutoff must "
                    "be a mapping"
                )
            normalized_evidence_input: dict[int, Sequence[str]] = {}
            for raw_cutoff, raw_evidence_ids in evidence.items():
                cutoff = require_positive_int(
                    raw_cutoff,
                    field_name=(
                        f"QueryEvaluation[{query_id!r}].retrieved_ids_by_cutoff cutoff"
                    ),
                    error_type=EvaluationError,
                )
                normalized_evidence_input[cutoff] = raw_evidence_ids
            if set(normalized_evidence_input) != set(normalized_metrics):
                raise EvaluationError(
                    f"QueryEvaluation[{query_id!r}].retrieved_ids_by_cutoff must "
                    "match metric cutoffs"
                )
            normalized_evidence: dict[int, tuple[str, ...]] = {}
            previous_ids: tuple[str, ...] = ()
            for cutoff in sorted(normalized_evidence_input):
                raw_ids = normalized_evidence_input[cutoff]
                if isinstance(raw_ids, (str, bytes)) or not isinstance(
                    raw_ids, Sequence
                ):
                    raise EvaluationError(
                        f"QueryEvaluation[{query_id!r}].retrieved_ids_by_cutoff"
                        f"[{cutoff}] must be a sequence"
                    )
                ids = tuple(
                    require_non_empty_string(
                        item,
                        field_name=(
                            f"QueryEvaluation[{query_id!r}]."
                            f"retrieved_ids_by_cutoff[{cutoff}] item"
                        ),
                        error_type=EvaluationError,
                    )
                    for item in raw_ids
                )
                try:
                    ids_unique = len(set(ids)) == len(ids)
                except TypeError as exc:
                    raise EvaluationError(
                        f"QueryEvaluation[{query_id!r}]."
                        f"retrieved_ids_by_cutoff[{cutoff}] item must be "
                        "a non-empty string"
                    ) from exc
                if len(ids) > cutoff or not ids_unique:
                    raise EvaluationError(
                        f"QueryEvaluation[{query_id!r}].retrieved_ids_by_cutoff"
                        f"[{cutoff}] must contain at most {cutoff} unique IDs"
                    )
                if retrieved_ids[: len(ids)] != ids:
                    raise EvaluationError(
                        f"QueryEvaluation[{query_id!r}].retrieved_ids_by_cutoff"
                        f"[{cutoff}] must be a prefix of retrieved_ids"
                    )
                if retrieved_ids and not ids:
                    raise EvaluationError(
                        f"QueryEvaluation[{query_id!r}].retrieved_ids_by_cutoff"
                        f"[{cutoff}] must include the first retrieved ID"
                    )
                if (
                    len(ids) < len(previous_ids)
                    or ids[: len(previous_ids)] != previous_ids
                ):
                    raise EvaluationError(
                        f"QueryEvaluation[{query_id!r}].retrieved_ids_by_cutoff "
                        "must be monotonic prefix extensions"
                    )
                normalized_evidence[cutoff] = ids
                previous_ids = ids
            object.__setattr__(
                self,
                "retrieved_ids_by_cutoff",
                MappingProxyType(normalized_evidence),
            )
        if self.search_latency_ms is not None:
            latency = self.search_latency_ms
            if isinstance(latency, bool) or not isinstance(latency, (int, float)):
                raise EvaluationError(
                    f"QueryEvaluation[{query_id!r}].search_latency_ms must be a "
                    "finite non-negative number"
                )
            try:
                normalized_latency = float(latency)
            except OverflowError as exc:
                raise EvaluationError(
                    f"QueryEvaluation[{query_id!r}].search_latency_ms must be a "
                    "finite non-negative number"
                ) from exc
            if not math.isfinite(normalized_latency) or normalized_latency < 0.0:
                raise EvaluationError(
                    f"QueryEvaluation[{query_id!r}].search_latency_ms must be a "
                    "finite non-negative number"
                )
            object.__setattr__(self, "search_latency_ms", normalized_latency)
        if isinstance(self.warnings, (str, bytes)) or not isinstance(
            self.warnings, Sequence
        ):
            raise EvaluationError(
                f"QueryEvaluation[{query_id!r}].warnings must be a sequence"
            )
        warnings = tuple(self.warnings)
        if any(
            not isinstance(warning, str) or not warning.strip() for warning in warnings
        ):
            raise EvaluationError(
                f"QueryEvaluation[{query_id!r}].warnings must contain non-empty strings"
            )
        object.__setattr__(self, "warnings", warnings)

    def to_dict(self) -> dict[str, JSONValue]:
        """Return this query result in the canonical report shape."""

        metric_values: dict[str, JSONValue] = {
            key: value
            for key, value in _flatten_metrics(self.metrics_by_cutoff).items()
        }
        payload: dict[str, JSONValue] = {
            "metrics": metric_values,
            "query_id": self.query_id,
            "retrieved_ids": list(self.retrieved_ids),
        }
        if self.retrieved_ids_by_cutoff is not None:
            payload["retrieved_ids_by_cutoff"] = {
                str(cutoff): list(self.retrieved_ids_by_cutoff[cutoff])
                for cutoff in sorted(self.retrieved_ids_by_cutoff)
            }
        # Omit new optional fields for legacy manually-constructed query
        # results. Runner-produced results always carry the measured latency
        # and warning list.
        if self.search_latency_ms is not None:
            payload["search_latency_ms"] = self.search_latency_ms
            payload["warnings"] = list(self.warnings)
        elif self.warnings:
            payload["warnings"] = list(self.warnings)
        return payload


@dataclass(frozen=True)
class RetrieverMetrics:
    """Macro-averaged metric values for one retriever."""

    metrics_by_cutoff: Mapping[int, Mapping[str, float]]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "metrics_by_cutoff",
            _normalize_metrics(
                self.metrics_by_cutoff,
                owner="RetrieverMetrics",
            ),
        )

    def recall_at(self, k: int) -> float:
        """Return macro Recall@k, raising ``KeyError`` if it was not evaluated."""

        if k not in self.metrics_by_cutoff:
            raise KeyError(f"Recall@{k} was not evaluated")
        try:
            return self.metrics_by_cutoff[k]["recall"]
        except KeyError as exc:
            raise KeyError(f"Recall@{k} was not evaluated") from exc

    def to_dict(self) -> dict[str, float]:
        """Return aggregate metrics with canonical ``metric@k`` keys."""

        return _flatten_metrics(self.metrics_by_cutoff)


@dataclass(frozen=True, init=False)
class EvaluationResult:
    """A deterministic evaluation result with aggregate and query evidence."""

    run_id: str
    metrics: Mapping[str, RetrieverMetrics]
    query_results: Mapping[str, tuple[QueryEvaluation, ...]]
    manifest: Mapping[str, JSONValue]
    schema_version: int
    latency: Mapping[str, LatencyStats]
    quality_gates: tuple[QualityGateResult, ...]

    def __init__(
        self,
        run_id: str,
        metrics: Mapping[str, RetrieverMetrics],
        query_results: Mapping[str, Sequence[QueryEvaluation]],
        manifest: Mapping[str, JSONValue] | None = None,
        schema_version: int = 1,
        latency: Mapping[str, LatencyStats] | None = None,
        latency_stats: Mapping[str, LatencyStats] | None = None,
        quality_gates: Sequence[QualityGateResult] | None = None,
    ) -> None:
        """Create a result after validating retriever and schema consistency."""

        normalized_run_id = require_non_empty_string(
            run_id,
            field_name="EvaluationResult.run_id",
            error_type=EvaluationError,
        )
        if schema_version != 1:
            raise EvaluationError("EvaluationResult.schema_version must be 1")
        normalized_metrics = _normalize_retriever_metrics(metrics)
        normalized_query_results = _normalize_query_results(query_results)
        if normalized_metrics.keys() != normalized_query_results.keys():
            raise EvaluationError(
                "EvaluationResult metrics and query_results must contain the "
                "same retriever names"
            )
        normalized_manifest = normalize_json_mapping(
            {} if manifest is None else manifest,
            field_name="EvaluationResult.manifest",
            error_type=EvaluationError,
        )
        if latency is not None and latency_stats is not None:
            raise EvaluationError("provide only one of latency or latency_stats")
        normalized_latency = _normalize_latency(
            latency if latency is not None else latency_stats,
            retriever_names=normalized_metrics.keys(),
        )
        _validate_latency_evidence(normalized_query_results, normalized_latency)
        normalized_quality_gates = _normalize_quality_gates(
            quality_gates,
            candidate_run_id=normalized_run_id,
            metrics=normalized_metrics,
            latency=normalized_latency,
        )

        object.__setattr__(self, "run_id", normalized_run_id)
        object.__setattr__(self, "metrics", normalized_metrics)
        object.__setattr__(self, "query_results", normalized_query_results)
        object.__setattr__(self, "manifest", normalized_manifest)
        object.__setattr__(self, "schema_version", schema_version)
        object.__setattr__(self, "latency", normalized_latency)
        object.__setattr__(self, "quality_gates", normalized_quality_gates)

    def with_quality_gates(
        self,
        report_or_results: QualityGateReport | Sequence[QualityGateResult],
    ) -> EvaluationResult:
        """Return an immutable copy carrying typed quality-gate results."""

        if isinstance(report_or_results, QualityGateReport):
            results = report_or_results.results
            if report_or_results.candidate_run_id != self.run_id:
                raise EvaluationError("quality gate report candidate run ID differs")
        elif isinstance(report_or_results, Sequence) and not isinstance(
            report_or_results, (str, bytes)
        ):
            results = tuple(report_or_results)
        else:
            raise EvaluationError(
                "quality gates must be a QualityGateReport or a sequence of results"
            )
        return EvaluationResult(
            run_id=self.run_id,
            metrics=self.metrics,
            query_results=self.query_results,
            manifest=self.manifest,
            schema_version=self.schema_version,
            latency=self.latency if self.latency else None,
            quality_gates=results,
        )

    @property
    def latency_stats(self) -> Mapping[str, LatencyStats]:
        """Return per-retriever latency statistics (compatibility alias)."""

        return self.latency

    def to_dict(self) -> dict[str, JSONValue]:
        """Return a fresh dictionary using the canonical result schema."""

        retrievers: dict[str, JSONValue] = {}
        for name in sorted(self.metrics):
            metric_values: dict[str, JSONValue] = {
                key: value for key, value in self.metrics[name].to_dict().items()
            }
            retrievers[name] = {
                "metrics": metric_values,
                **(
                    {
                        "latency": cast(
                            dict[str, JSONValue], self.latency[name].to_dict()
                        )
                    }
                    if self.latency
                    else {}
                ),
                "per_query": [
                    query_result.to_dict() for query_result in self.query_results[name]
                ],
            }
        return {
            "quality_gates": [gate.to_dict() for gate in self.quality_gates],
            "retrievers": retrievers,
            "run": {
                "id": self.run_id,
                "manifest": _json_mapping_to_dict(self.manifest),
            },
            "schema_version": self.schema_version,
        }

    def to_json(self) -> str:
        """Serialize this result as deterministic, UTF-8-friendly JSON."""

        try:
            payload = json.dumps(
                self.to_dict(),
                allow_nan=False,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
        except (TypeError, ValueError) as exc:
            raise EvaluationError("Evaluation result could not be serialized") from exc
        return f"{payload}\n"

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> EvaluationResult:
        """Reconstruct a validated result from its canonical dictionary."""

        from retrieval_lab.artifacts.results import result_from_dict

        return result_from_dict(payload)

    @classmethod
    def from_json(cls, text: str) -> EvaluationResult:
        """Reconstruct a result from JSON text; ``text`` is never treated as a path."""

        from retrieval_lab.artifacts.results import result_from_json

        return result_from_json(text)

    @classmethod
    def load_json(
        cls,
        path: str | os.PathLike[str],
        *,
        max_bytes: int = 64 * 1024 * 1024,
    ) -> EvaluationResult:
        """Load a UTF-8 result JSON file with strict validation and size bounds."""

        from retrieval_lab.artifacts.results import load_result

        return load_result(path, max_bytes=max_bytes)

    def summary(self) -> str:
        """Return deterministic plain-text metrics without writing to stdout."""

        from retrieval_lab.reporting.summary import result_summary

        return result_summary(self)

    def to_summary_csv(self) -> str:
        """Return aggregate metrics and latency as deterministic long-form CSV."""

        from retrieval_lab.reporting.csv import summary_csv

        return summary_csv(self)

    def to_per_query_csv(self) -> str:
        """Return per-query metrics as deterministic long-form CSV."""

        from retrieval_lab.reporting.csv import per_query_csv

        return per_query_csv(self)

    def save_summary_csv(self, path: str | os.PathLike[str]) -> None:
        """Atomically save aggregate metrics as UTF-8 CSV."""

        from retrieval_lab.artifacts.results import _atomic_write_text

        _atomic_write_text(path, self.to_summary_csv())

    def save_per_query_csv(self, path: str | os.PathLike[str]) -> None:
        """Atomically save per-query metrics as UTF-8 CSV."""

        from retrieval_lab.artifacts.results import _atomic_write_text

        _atomic_write_text(path, self.to_per_query_csv())

    def save_csv(self, output_dir: str | os.PathLike[str]) -> tuple[Path, Path]:
        """Atomically save ``summary.csv`` and ``per_query.csv`` in a directory."""

        try:
            output = Path(output_dir)
        except (TypeError, ValueError) as exc:
            raise EvaluationError("CSV output directory must be a valid path") from exc
        summary_path = output / "summary.csv"
        per_query_path = output / "per_query.csv"
        self.save_summary_csv(summary_path)
        self.save_per_query_csv(per_query_path)
        return summary_path, per_query_path

    def to_html(self) -> str:
        """Return a standalone escaped HTML report with no external resources."""

        from retrieval_lab.reporting.html import result_html

        return result_html(self)

    def save_html(self, path: str | os.PathLike[str]) -> None:
        """Atomically save a standalone UTF-8 HTML report."""

        from retrieval_lab.artifacts.results import _atomic_write_text

        _atomic_write_text(path, self.to_html())

    def save_json(self, path: str | os.PathLike[str]) -> None:
        """Save canonical JSON as UTF-8, creating parent directories."""

        from retrieval_lab.artifacts.results import _atomic_write_text

        try:
            _atomic_write_text(path, self.to_json())
        except EvaluationError as exc:
            raise EvaluationError(
                f"Evaluation result could not be saved to {path!s}"
            ) from exc


def _normalize_retriever_metrics(
    values: Mapping[str, RetrieverMetrics],
) -> Mapping[str, RetrieverMetrics]:
    if not isinstance(values, Mapping) or not values:
        raise EvaluationError("EvaluationResult.metrics must not be empty")
    normalized: dict[str, RetrieverMetrics] = {}
    for raw_name, value in values.items():
        name = require_non_empty_string(
            raw_name,
            field_name="EvaluationResult.metrics retriever name",
            error_type=EvaluationError,
        )
        if not isinstance(value, RetrieverMetrics):
            raise EvaluationError(
                f"EvaluationResult.metrics[{name!r}] must be RetrieverMetrics"
            )
        normalized[name] = value
    return MappingProxyType(dict(sorted(normalized.items())))


def _normalize_latency(
    values: Mapping[str, LatencyStats] | None,
    *,
    retriever_names: Collection[str],
) -> Mapping[str, LatencyStats]:
    if values is None:
        return MappingProxyType({})
    if not isinstance(values, Mapping) or not values:
        raise EvaluationError("EvaluationResult.latency must not be empty")
    normalized: dict[str, LatencyStats] = {}
    for raw_name, value in values.items():
        name = require_non_empty_string(
            raw_name,
            field_name="EvaluationResult.latency retriever name",
            error_type=EvaluationError,
        )
        if not isinstance(value, LatencyStats):
            raise EvaluationError(
                f"EvaluationResult.latency[{name!r}] must be LatencyStats"
            )
        normalized[name] = value
    if set(normalized) != set(retriever_names):
        raise EvaluationError(
            "EvaluationResult latency and metrics must contain the same retriever names"
        )
    return MappingProxyType(dict(sorted(normalized.items())))


def _normalize_quality_gates(
    values: Sequence[QualityGateResult] | None,
    *,
    candidate_run_id: str,
    metrics: Mapping[str, RetrieverMetrics],
    latency: Mapping[str, LatencyStats],
) -> tuple[QualityGateResult, ...]:
    if values is None:
        return ()
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise EvaluationError("EvaluationResult.quality_gates must be a sequence")
    normalized = tuple(values)
    if not all(isinstance(value, QualityGateResult) for value in normalized):
        raise EvaluationError(
            "EvaluationResult.quality_gates must contain QualityGateResult"
        )
    if any(value.candidate_run_id != candidate_run_id for value in normalized):
        raise EvaluationError("EvaluationResult.quality_gates candidate run ID differs")
    if len({value.gate_index for value in normalized}) != len(normalized):
        raise EvaluationError(
            "EvaluationResult.quality_gates must not contain duplicate gate indexes"
        )
    ordered = tuple(sorted(normalized, key=lambda value: value.gate_index))
    if tuple(value.gate_index for value in ordered) != tuple(range(len(ordered))):
        raise EvaluationError(
            "EvaluationResult.quality_gates indexes must be contiguous from zero"
        )
    for gate in ordered:
        candidate_value = _quality_gate_metric_value(
            gate.retriever,
            gate.metric,
            metrics=metrics,
            latency=latency,
        )
        for check in gate.checks:
            if check.constraint in ("min_value", "max_value") and (
                check.actual is None or check.actual != candidate_value
            ):
                raise EvaluationError(
                    "EvaluationResult quality gate candidate value differs"
                )
    return ordered


def _validate_latency_evidence(
    query_results: Mapping[str, tuple[QueryEvaluation, ...]],
    latency: Mapping[str, LatencyStats],
) -> None:
    """Reject mixed timed and untimed query records alongside aggregates.

    A ``LatencyStats`` aggregate can be retained for legacy aggregate-only
    results (where every query is untimed), but a result must not mix timing
    evidence and missing timings.  A failed call is represented by
    ``failure_count`` in the aggregate; it does not make an ambiguous mixed
    per-query representation valid.
    """

    for name, stats in latency.items():
        queries = query_results[name]
        timed = sum(query.search_latency_ms is not None for query in queries)
        if 0 < timed < len(queries):
            raise EvaluationError(
                f"EvaluationResult.latency[{name!r}] has partial per-query latency "
                f"evidence (sample_count={stats.sample_count}, "
                f"failure_count={stats.failure_count})"
            )


def _quality_gate_metric_value(
    retriever: str,
    metric_reference: str,
    *,
    metrics: Mapping[str, RetrieverMetrics],
    latency: Mapping[str, LatencyStats],
) -> float:
    if retriever not in metrics:
        raise EvaluationError(
            "EvaluationResult quality gate references an unavailable retriever"
        )
    latency_fields = {
        "latency_mean_ms": "mean_ms",
        "latency_p50_ms": "p50_ms",
        "latency_p95_ms": "p95_ms",
        "latency_max_ms": "max_ms",
    }
    if metric_reference in latency_fields:
        if retriever not in latency:
            raise EvaluationError(
                "EvaluationResult quality gate references unavailable latency"
            )
        return float(getattr(latency[retriever], latency_fields[metric_reference]))
    if metric_reference.count("@") != 1:
        raise EvaluationError("EvaluationResult quality gate metric is invalid")
    metric, raw_cutoff = metric_reference.split("@")
    if not metric or not raw_cutoff.isdecimal():
        raise EvaluationError("EvaluationResult quality gate metric is invalid")
    try:
        cutoff = int(raw_cutoff)
    except ValueError as exc:
        raise EvaluationError(
            "EvaluationResult quality gate metric is invalid"
        ) from exc
    if raw_cutoff != str(cutoff):
        raise EvaluationError("EvaluationResult quality gate metric is invalid")
    if cutoff <= 0:
        raise EvaluationError("EvaluationResult quality gate metric is invalid")
    values = metrics[retriever].metrics_by_cutoff.get(cutoff)
    if values is None or metric not in values:
        raise EvaluationError(
            "EvaluationResult quality gate references an unavailable metric"
        )
    return values[metric]


def _normalize_query_results(
    values: Mapping[str, Sequence[QueryEvaluation]],
) -> Mapping[str, tuple[QueryEvaluation, ...]]:
    if not isinstance(values, Mapping) or not values:
        raise EvaluationError("EvaluationResult.query_results must not be empty")
    normalized: dict[str, tuple[QueryEvaluation, ...]] = {}
    for raw_name, raw_results in values.items():
        name = require_non_empty_string(
            raw_name,
            field_name="EvaluationResult.query_results retriever name",
            error_type=EvaluationError,
        )
        if isinstance(raw_results, (str, bytes)) or not isinstance(
            raw_results, Sequence
        ):
            raise EvaluationError(
                f"EvaluationResult.query_results[{name!r}] must be a sequence"
            )
        results = tuple(raw_results)
        if not results:
            raise EvaluationError(
                f"EvaluationResult.query_results[{name!r}] must not be empty"
            )
        if not all(isinstance(item, QueryEvaluation) for item in results):
            raise EvaluationError(
                f"EvaluationResult.query_results[{name!r}] contains an "
                "invalid query result"
            )
        query_ids = [item.query_id for item in results]
        try:
            query_ids_unique = len(set(query_ids)) == len(query_ids)
        except TypeError as exc:
            raise EvaluationError(
                f"EvaluationResult.query_results[{name!r}] query IDs must be "
                "non-empty strings"
            ) from exc
        if not query_ids_unique:
            raise EvaluationError(
                f"EvaluationResult.query_results[{name!r}] query IDs must be unique"
            )
        normalized[name] = results
    return MappingProxyType(dict(sorted(normalized.items())))


def _json_mapping_to_dict(values: Mapping[str, JSONValue]) -> dict[str, JSONValue]:
    result: dict[str, JSONValue] = {}
    for key, value in values.items():
        if isinstance(value, dict):
            result[key] = _json_mapping_to_dict(value)
        elif isinstance(value, list):
            result[key] = [
                _json_mapping_to_dict(item) if isinstance(item, dict) else item
                for item in value
            ]
        else:
            result[key] = value
    return result


__all__ = ["EvaluationResult", "QueryEvaluation", "RetrieverMetrics"]
