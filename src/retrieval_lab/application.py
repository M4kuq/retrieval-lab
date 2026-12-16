"""Application services used by the Retrieval Lab command-line adapter.

The functions in this module intentionally contain no presentation logic.  They
are a small, typed bridge between configuration loading, ``EvaluationRunner``,
and the result persistence API.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar, cast

from retrieval_lab.artifacts.results import load_result
from retrieval_lab.comparison import (
    MetricDelta,
    RunComparison,
    check_comparability,
    compare_runs,
)
from retrieval_lab.config import QualityGateConfig, RetrievalConfig, load_config
from retrieval_lab.domain import (
    EvaluationResult,
    JSONValue,
    QualityGateReport,
)
from retrieval_lab.domain._validation import (
    has_unique_items,
    require_non_empty_string,
)
from retrieval_lab.evaluation.engine import content_hash
from retrieval_lab.exceptions import (
    ConfigurationError,
    EvaluationError,
    IncomparableRunError,
)
from retrieval_lab.quality import evaluate_quality_gates
from retrieval_lab.runner import EvaluationRunner

_SUPPORTED_FORMATS = frozenset({"json", "csv", "html"})

_TEMPLATE_FILES: dict[Path, str] = {
    Path("retrieval-lab.yaml"): """schema_version: 1
experiment:
  seed: 42
corpus:
  path: corpus
  include: [\"*.md\", \"**/*.md\"]
  chunker:
    type: recursive_characters
    size: 256
    overlap: 32
dataset:
  path: evaluation.jsonl
  format: native_jsonl
  relevance_level: document
retrievers:
  - name: keyword
    type: keyword
  - name: bm25
    type: bm25
evaluation:
  top_k: [1, 3]
  metrics: [hit_rate, recall, precision, mrr, ndcg, ap, f1, r_precision, rbp, err, dcg]
  repetitions: 1
  concurrency: 1
quality_gates: []
report:
  output_dir: reports
  formats: [json, csv, html]
""",
    Path("corpus/example.md"): """# Retrieval Lab のサンプル

これはローカルで検索評価を実行するための最小コーパスです。検索品質と再現性を確認できます。
""",
    Path("evaluation.jsonl"): (
        '{"query_id":"q-example","query":"検索品質",'
        '"relevant":[{"id":"example.md","relevance":1}]}\n'
    ),
}


@dataclass(frozen=True)
class InitializedProject:
    """Files created by :func:`initialize_project`."""

    target: Path
    files: tuple[Path, ...]

    def __post_init__(self) -> None:
        target = _require_output_path(
            self.target, field_name="InitializedProject.target"
        )
        object.__setattr__(self, "target", target)
        object.__setattr__(
            self,
            "files",
            _require_output_paths(
                self.files, field_name="InitializedProject.files", target=target
            ),
        )

    def to_dict(self) -> dict[str, JSONValue]:
        """Return deterministic machine-readable initialization data.

        Only paths relative to the project directory are included, never
        the absolute target path, so private locations cannot enter
        automation output.
        """

        try:
            files: list[JSONValue] = [
                path.relative_to(self.target).as_posix() for path in self.files
            ]
        except ValueError as exc:
            raise EvaluationError("application output could not be serialized") from exc
        return {
            "command": "init",
            "files": files,
        }

    def to_json(self) -> str:
        """Return deterministic strict JSON for automation."""

        return _strict_json(self.to_dict())


@dataclass(frozen=True)
class ValidationResult:
    """Validated configuration and the input counts discovered by the runner."""

    config: RetrievalConfig
    document_count: int
    query_count: int
    retriever_names: tuple[str, ...]

    def __post_init__(self) -> None:
        if not issubclass(type(self.config), RetrievalConfig):
            raise EvaluationError("ValidationResult.config must be a RetrievalConfig")
        object.__setattr__(
            self,
            "document_count",
            _require_output_count(
                self.document_count, field_name="ValidationResult.document_count"
            ),
        )
        object.__setattr__(
            self,
            "query_count",
            _require_output_count(
                self.query_count, field_name="ValidationResult.query_count"
            ),
        )
        object.__setattr__(
            self,
            "retriever_names",
            _require_output_text_tuple(
                self.retriever_names,
                field_name="ValidationResult.retriever_names",
                unique=True,
            ),
        )

    def to_dict(self) -> dict[str, JSONValue]:
        """Return deterministic machine-readable validation data."""

        return {
            "command": "validate",
            "document_count": self.document_count,
            "query_count": self.query_count,
            "retrievers": list(self.retriever_names),
        }

    def to_json(self) -> str:
        """Return deterministic strict JSON for automation."""

        return _strict_json(self.to_dict())


@dataclass(frozen=True)
class ExperimentOutput:
    """An evaluation result and the report files written for it."""

    result: EvaluationResult
    formats: tuple[str, ...]
    paths: tuple[Path, ...]

    def __post_init__(self) -> None:
        if not issubclass(type(self.result), EvaluationResult):
            raise EvaluationError("ExperimentOutput.result must be an EvaluationResult")
        object.__setattr__(
            self,
            "formats",
            _require_output_choices(
                self.formats,
                field_name="ExperimentOutput.formats",
                allowed=tuple(sorted(_SUPPORTED_FORMATS)),
            ),
        )
        object.__setattr__(
            self,
            "paths",
            _require_output_path_tuple(self.paths, field_name="ExperimentOutput.paths"),
        )

    def to_dict(self) -> dict[str, JSONValue]:
        """Return deterministic machine-readable run data.

        Only report file names are included, never directory paths, so
        private configuration locations cannot enter automation output.
        """

        return {
            "command": "run",
            "files": [path.name for path in self.paths],
            "formats": list(self.formats),
            "run_id": self.result.run_id,
        }

    def to_json(self) -> str:
        """Return deterministic strict JSON for automation."""

        return _strict_json(self.to_dict())


@dataclass(frozen=True)
class QueryEvidence:
    """Safe, deterministic evidence for one retriever/query pair."""

    retriever: str
    query_id: str
    retrieved_ids: tuple[str, ...]
    metrics: tuple[tuple[str, float], ...]
    search_latency_ms: float | None
    warnings: tuple[str, ...]
    retrieved_ids_by_cutoff: tuple[tuple[int, tuple[str, ...]], ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "retriever",
            _require_output_text(self.retriever, field_name="QueryEvidence.retriever"),
        )
        object.__setattr__(
            self,
            "query_id",
            _require_output_text(self.query_id, field_name="QueryEvidence.query_id"),
        )
        object.__setattr__(
            self,
            "retrieved_ids",
            _require_output_text_tuple(
                self.retrieved_ids,
                field_name="QueryEvidence.retrieved_ids",
                unique=True,
            ),
        )

        def validate_metric(
            index: int, raw_name: object, raw_value: object
        ) -> tuple[str, float]:
            return (
                _require_output_text(
                    raw_name, field_name=f"QueryEvidence.metrics[{index}] name"
                ),
                _require_output_finite(
                    raw_value,
                    message=f"QueryEvidence.metrics[{index}] value must be finite",
                ),
            )

        metrics = _validate_output_pairs(
            self.metrics,
            field_name="QueryEvidence.metrics",
            validate=validate_metric,
        )
        if not has_unique_items(
            [name for name, _ in metrics],
            error_type=EvaluationError,
            error_message="QueryEvidence.metrics names must be unique",
        ):
            raise EvaluationError("QueryEvidence.metrics names must be unique")
        object.__setattr__(self, "metrics", metrics)
        if self.search_latency_ms is not None:
            object.__setattr__(
                self,
                "search_latency_ms",
                _require_output_finite(
                    self.search_latency_ms,
                    message=(
                        "QueryEvidence.search_latency_ms must be a finite "
                        "non-negative number"
                    ),
                    minimum=0.0,
                ),
            )
        object.__setattr__(
            self,
            "warnings",
            _require_output_text_tuple(
                self.warnings, field_name="QueryEvidence.warnings"
            ),
        )

        def validate_cutoff_ids(
            index: int, raw_cutoff: object, raw_ids: object
        ) -> tuple[int, tuple[str, ...]]:
            return (
                _require_output_positive_int(
                    raw_cutoff,
                    field_name=(
                        f"QueryEvidence.retrieved_ids_by_cutoff[{index}] cutoff"
                    ),
                ),
                _require_output_text_tuple(
                    raw_ids,
                    field_name=f"QueryEvidence.retrieved_ids_by_cutoff[{index}]",
                    unique=True,
                ),
            )

        by_cutoff = _validate_output_pairs(
            self.retrieved_ids_by_cutoff,
            field_name="QueryEvidence.retrieved_ids_by_cutoff",
            validate=validate_cutoff_ids,
        )
        if not has_unique_items(
            [cutoff for cutoff, _ in by_cutoff],
            error_type=EvaluationError,
            error_message=(
                "QueryEvidence.retrieved_ids_by_cutoff cutoffs must be unique"
            ),
        ):
            raise EvaluationError(
                "QueryEvidence.retrieved_ids_by_cutoff cutoffs must be unique"
            )
        object.__setattr__(self, "retrieved_ids_by_cutoff", by_cutoff)

    def to_dict(self) -> dict[str, JSONValue]:
        """Return the machine-readable query evidence shape."""

        payload: dict[str, JSONValue] = {
            "metrics": {name: value for name, value in self.metrics},
            "query_id": self.query_id,
            "retrieved_ids": list(self.retrieved_ids),
            "retriever": self.retriever,
            "search_latency_ms": self.search_latency_ms,
            "warnings": list(self.warnings),
        }
        if self.retrieved_ids_by_cutoff:
            payload["retrieved_ids_by_cutoff"] = {
                str(cutoff): list(ids) for cutoff, ids in self.retrieved_ids_by_cutoff
            }
        return payload


@dataclass(frozen=True)
class InspectionOutput:
    """Loaded result metadata and optional per-query evidence."""

    result: EvaluationResult
    query_id: str | None
    evidence: tuple[QueryEvidence, ...]

    def __post_init__(self) -> None:
        if not issubclass(type(self.result), EvaluationResult):
            raise EvaluationError("InspectionOutput.result must be an EvaluationResult")
        if self.query_id is not None:
            object.__setattr__(
                self,
                "query_id",
                _require_output_text(
                    self.query_id, field_name="InspectionOutput.query_id"
                ),
            )
        object.__setattr__(
            self,
            "evidence",
            _require_output_records(
                self.evidence,
                field_name="InspectionOutput.evidence",
                record_type=QueryEvidence,
                record_name="QueryEvidence",
            ),
        )

    @property
    def gate_status(self) -> tuple[tuple[int, str, str, bool], ...]:
        """Return gate index, retriever, metric, and pass state."""

        return tuple(
            (
                gate.gate_index,
                gate.retriever,
                gate.metric,
                gate.passed,
            )
            for gate in self.result.quality_gates
        )

    def to_dict(self) -> dict[str, JSONValue]:
        """Return deterministic machine-readable inspection data."""

        payload: dict[str, JSONValue] = {
            "command": "inspect",
            "quality_gates": [
                {
                    "gate_index": index,
                    "metric": metric,
                    "passed": passed,
                    "retriever": retriever,
                }
                for index, retriever, metric, passed in self.gate_status
            ],
            "run_id": self.result.run_id,
            "schema_version": self.result.schema_version,
            "retrievers": list(sorted(self.result.metrics)),
            "summary": self.result.summary(),
        }
        if self.query_id is not None:
            payload["query"] = {
                "evidence": [item.to_dict() for item in self.evidence],
                "query_id": self.query_id,
            }
        return payload

    def to_json(self) -> str:
        """Return deterministic strict JSON for automation."""

        return _strict_json(self.to_dict())


@dataclass(frozen=True)
class ComparisonRow:
    """One aggregate metric delta prepared for deterministic display."""

    retriever: str
    metric: str
    cutoff: int | None
    baseline: float
    candidate: float
    absolute_delta: float
    relative_delta: float | None
    relative_status: str
    direction: str
    classification: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "retriever",
            _require_output_text(self.retriever, field_name="ComparisonRow.retriever"),
        )
        object.__setattr__(
            self,
            "metric",
            _require_output_text(self.metric, field_name="ComparisonRow.metric"),
        )
        if self.cutoff is not None:
            object.__setattr__(
                self,
                "cutoff",
                _require_output_positive_int(
                    self.cutoff,
                    field_name="ComparisonRow.cutoff",
                ),
            )
        for field_name in ("baseline", "candidate", "absolute_delta"):
            object.__setattr__(
                self,
                field_name,
                _require_output_finite(
                    getattr(self, field_name),
                    message=f"ComparisonRow.{field_name} must be finite",
                ),
            )
        if self.relative_delta is not None:
            object.__setattr__(
                self,
                "relative_delta",
                _require_output_finite(
                    self.relative_delta,
                    message="ComparisonRow.relative_delta must be finite",
                ),
            )
        object.__setattr__(
            self,
            "relative_status",
            _require_output_choice(
                self.relative_status,
                field_name="ComparisonRow.relative_status",
                allowed=("defined", "baseline_zero_both_zero", "baseline_zero"),
            ),
        )
        object.__setattr__(
            self,
            "classification",
            _require_output_choice(
                self.classification,
                field_name="ComparisonRow.classification",
                allowed=("improved", "regressed", "unchanged"),
            ),
        )
        object.__setattr__(
            self,
            "direction",
            _require_output_choice(
                self.direction,
                field_name="ComparisonRow.direction",
                allowed=("higher_is_better", "lower_is_better"),
            ),
        )

    @classmethod
    def from_delta(cls, delta: MetricDelta) -> ComparisonRow:
        """Build a display row from the comparison domain record."""

        return cls(
            retriever=delta.retriever,
            metric=delta.metric,
            cutoff=delta.cutoff,
            baseline=delta.baseline,
            candidate=delta.candidate,
            absolute_delta=delta.absolute_delta,
            relative_delta=delta.relative_delta,
            relative_status=delta.relative_status,
            direction=delta.direction,
            classification=delta.classification,
        )

    def to_dict(self) -> dict[str, JSONValue]:
        """Return the machine-readable comparison row shape."""

        return {
            "absolute_delta": self.absolute_delta,
            "baseline": self.baseline,
            "candidate": self.candidate,
            "classification": self.classification,
            "cutoff": self.cutoff,
            "direction": self.direction,
            "metric": self.metric,
            "relative_delta": self.relative_delta,
            "relative_status": self.relative_status,
            "retriever": self.retriever,
        }


@dataclass(frozen=True)
class ComparisonOutput:
    """Comparable saved runs and deterministic aggregate metric rows."""

    comparison: RunComparison
    rows: tuple[ComparisonRow, ...]

    def __post_init__(self) -> None:
        if not issubclass(type(self.comparison), RunComparison):
            raise EvaluationError("ComparisonOutput.comparison must be a RunComparison")
        object.__setattr__(
            self,
            "rows",
            _require_output_records(
                self.rows,
                field_name="ComparisonOutput.rows",
                record_type=ComparisonRow,
                record_name="ComparisonRow",
            ),
        )

    def to_dict(self) -> dict[str, JSONValue]:
        """Return deterministic machine-readable comparison data."""

        report = self.comparison.comparability
        variable_differences: JSONValue = [
            {
                "field": item.field,
                "reason": item.reason,
            }
            for item in report.variable_differences
        ]
        return {
            "baseline_run_id": self.comparison.baseline_run_id,
            "candidate_run_id": self.comparison.candidate_run_id,
            "command": "compare",
            "common_retrievers": list(report.common_retrievers),
            "diagnostics": [
                {
                    "candidate_value": item.candidate_value,
                    "field": item.field,
                    "reason": item.reason,
                    "baseline_value": item.baseline_value,
                }
                for item in report.diagnostics
            ],
            "metrics": [row.to_dict() for row in self.rows],
            "variable_differences": variable_differences,
        }

    def to_json(self) -> str:
        """Return deterministic strict JSON for automation."""

        return _strict_json(self.to_dict())


@dataclass(frozen=True)
class GateOutput:
    """Configured quality-gate evaluation and its pass/fail state."""

    report: QualityGateReport

    def __post_init__(self) -> None:
        if not issubclass(type(self.report), QualityGateReport):
            raise EvaluationError("GateOutput.report must be a QualityGateReport")

    def to_dict(self) -> dict[str, JSONValue]:
        """Return deterministic machine-readable gate data."""

        return {"command": "gate", **self.report.to_dict()}

    def to_json(self) -> str:
        """Return deterministic strict JSON for automation."""

        return _strict_json(self.to_dict())


def initialize_project(
    target: str | os.PathLike[str], *, force: bool = False
) -> InitializedProject:
    """Create a safe, offline, runnable Retrieval Lab project template.

    Only the three files owned by this template are ever written.  Existing
    files are preserved unless ``force`` is true; unrelated files are never
    removed.
    """

    if not isinstance(force, bool):
        raise ConfigurationError("force must be boolean")
    project = _path_from_input(target, "project target")
    _reject_symlink_components(project, stop=project)
    try:
        if project.exists() and not project.is_dir():
            raise ConfigurationError("project target must be a directory")
    except ConfigurationError:
        raise
    except (OSError, ValueError) as exc:
        raise ConfigurationError("project target is not accessible") from exc
    try:
        project.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ConfigurationError("could not create project directory") from exc

    paths = tuple(project / relative for relative in _TEMPLATE_FILES)
    for path in paths:
        _reject_symlink_components(path, stop=project)
        try:
            if path.exists() and not path.is_file():
                raise ConfigurationError("template path must be a regular file")
        except ConfigurationError:
            raise
        except (OSError, ValueError) as exc:
            raise ConfigurationError("template path is not accessible") from exc
    if not force and any(path.exists() for path in paths):
        raise ConfigurationError("project already contains a Retrieval Lab file")

    try:
        for relative, content in _TEMPLATE_FILES.items():
            path = project / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8", newline="\n")
    except OSError as exc:
        raise ConfigurationError("could not write project template") from exc
    return InitializedProject(target=project, files=paths)


def validate_config_inputs(
    config_path: str | os.PathLike[str],
) -> ValidationResult:
    """Validate configuration, corpus, dataset, and gold IDs without searching."""

    path = _path_from_input(config_path, "config path")
    config = load_config(path)
    runner = EvaluationRunner.from_config(config)

    # Runner construction validates document-level judgments.  Chunk-level
    # judgments are checked here after deterministic chunking, still without
    # indexing, searching, or calculating evaluation metrics.
    if runner._dataset is not None and runner._relevance_level == "chunk":
        chunks = runner._chunker.chunk(runner._documents)
        runner._dataset.validate(chunks=chunks)

    return _validation_result(config, runner)


def run_configured_experiment(
    config_path: str | os.PathLike[str],
    *,
    output_dir: str | os.PathLike[str] | None = None,
    formats: Sequence[str] | None = None,
) -> ExperimentOutput:
    """Run a configured experiment and persist the selected report formats."""

    path = _path_from_input(config_path, "config path")
    config = load_config(path)
    selected = _normalize_formats(config.report.formats if formats is None else formats)
    destination = (
        _path_from_input(output_dir, "output directory")
        if output_dir is not None
        else config.report.output_dir
    )
    if destination is None:
        raise ConfigurationError(
            "an output directory is required when report.formats are selected"
        )
    _validate_output_directory(destination)
    runner = EvaluationRunner.from_config(config)
    result = runner.run()

    written: list[Path] = []
    try:
        if "json" in selected:
            json_path = destination / "result.json"
            result.save_json(json_path)
            written.append(json_path)
        if "csv" in selected:
            summary, per_query = result.save_csv(destination)
            written.extend((summary, per_query))
        if "html" in selected:
            html_path = destination / "report.html"
            result.save_html(html_path)
            written.append(html_path)
    except EvaluationError as exc:
        raise EvaluationError("could not save experiment reports") from exc
    return ExperimentOutput(
        result=result,
        formats=selected,
        paths=tuple(written),
    )


def inspect_result(
    result_path: str | os.PathLike[str],
    *,
    query_id: str | None = None,
    max_bytes: int = 64 * 1024 * 1024,
) -> InspectionOutput:
    """Load a saved result and prepare deterministic inspection data."""

    result = load_result(
        _checked_input_file(result_path, "result path"), max_bytes=max_bytes
    )
    if query_id is None:
        evidence: tuple[QueryEvidence, ...] = ()
    else:
        if not isinstance(query_id, str) or not query_id.strip():
            raise ConfigurationError("query_id must be a non-empty string")
        rows: list[QueryEvidence] = []
        for retriever in sorted(result.query_results):
            matching = tuple(
                query
                for query in result.query_results[retriever]
                if query.query_id == query_id
            )
            if not matching:
                continue
            query = matching[0]
            metrics = tuple(
                (
                    f"{metric}@{cutoff}",
                    value,
                )
                for cutoff in sorted(query.metrics_by_cutoff)
                for metric, value in sorted(query.metrics_by_cutoff[cutoff].items())
            )
            rows.append(
                QueryEvidence(
                    retriever=retriever,
                    query_id=query.query_id,
                    retrieved_ids=query.retrieved_ids,
                    metrics=metrics,
                    search_latency_ms=query.search_latency_ms,
                    warnings=query.warnings,
                    retrieved_ids_by_cutoff=(
                        ()
                        if query.retrieved_ids_by_cutoff is None
                        else tuple(query.retrieved_ids_by_cutoff.items())
                    ),
                )
            )
        if not rows:
            raise ConfigurationError(f"unknown query_id {query_id!r}")
        evidence = tuple(rows)
    return InspectionOutput(result=result, query_id=query_id, evidence=evidence)


def compare_result_files(
    baseline_path: str | os.PathLike[str],
    candidate_path: str | os.PathLike[str],
    *,
    max_bytes: int = 64 * 1024 * 1024,
) -> ComparisonOutput:
    """Load and compare two saved results through the strict public APIs."""

    baseline = load_result(
        _checked_input_file(baseline_path, "baseline result path"),
        max_bytes=max_bytes,
    )
    candidate = load_result(
        _checked_input_file(candidate_path, "candidate result path"),
        max_bytes=max_bytes,
    )
    comparison = compare_runs(baseline, candidate)
    rows = tuple(
        ComparisonRow.from_delta(item.aggregate)
        for retriever in sorted(comparison.metrics)
        for item in sorted(
            comparison.metrics[retriever],
            key=lambda value: (
                value.metric,
                -1 if value.cutoff is None else value.cutoff,
            ),
        )
    )
    return ComparisonOutput(comparison=comparison, rows=rows)


def evaluate_configured_quality_gates(
    config_path: str | os.PathLike[str] | None = None,
    candidate_path: str | os.PathLike[str] | None = None,
    *,
    baseline_path: str | os.PathLike[str] | None = None,
    max_bytes: int = 64 * 1024 * 1024,
) -> GateOutput:
    """Evaluate configured gates from a file or a candidate result manifest.

    Passing only one path uses it as the candidate result and restores the
    normalized gates embedded by a configured run. The two-path form retains
    the explicit configuration-file contract.
    """

    if candidate_path is None:
        candidate_path = config_path
        config_path = None
    if candidate_path is None:
        raise ConfigurationError("candidate result path must be provided")
    candidate = load_result(
        _checked_input_file(candidate_path, "candidate result path"),
        max_bytes=max_bytes,
    )
    baseline = (
        None
        if baseline_path is None
        else load_result(
            _checked_input_file(baseline_path, "baseline result path"),
            max_bytes=max_bytes,
        )
    )
    if config_path is None:
        _validate_embedded_candidate(candidate)
        candidate_gates = _embedded_quality_gates(candidate)
        if baseline is None:
            gates = candidate_gates
        else:
            _validate_embedded_candidate(baseline)
            baseline_gates = _embedded_quality_gates(baseline)
            if (
                candidate.manifest["quality_gate_policy_hash"]
                != baseline.manifest["quality_gate_policy_hash"]
            ):
                raise ConfigurationError(
                    "candidate and baseline embedded quality gate policies differ; "
                    "provide an explicit config"
                )
            gates = baseline_gates
    else:
        gates = load_config(
            _checked_input_file(config_path, "config path")
        ).quality_gates
    report = evaluate_quality_gates(
        candidate,
        gates,
        baseline=baseline,
    )
    return GateOutput(report=report)


def _embedded_quality_gates(
    candidate: EvaluationResult,
) -> tuple[QualityGateConfig, ...]:
    raw_config = candidate.manifest.get("config")
    if not isinstance(raw_config, Mapping):
        raise ConfigurationError(
            "candidate result does not contain embedded quality gates"
        )
    raw_gates = raw_config.get("quality_gates")
    if (
        isinstance(raw_gates, (str, bytes))
        or not isinstance(raw_gates, Sequence)
        or not raw_gates
    ):
        raise ConfigurationError(
            "candidate result does not contain embedded quality gates"
        )
    fields = {
        "max_absolute_drop",
        "max_relative_drop",
        "max_value",
        "metric",
        "min_value",
        "retriever",
    }
    gates: list[QualityGateConfig] = []
    for index, raw_gate in enumerate(raw_gates):
        if not isinstance(raw_gate, Mapping) or set(raw_gate) != fields:
            raise ConfigurationError(
                f"candidate embedded quality_gates[{index}] is invalid"
            )
        try:
            gates.append(
                QualityGateConfig(
                    retriever=_embedded_string(
                        raw_gate["retriever"],
                        f"quality_gates[{index}].retriever",
                    ),
                    metric=_embedded_string(
                        raw_gate["metric"], f"quality_gates[{index}].metric"
                    ),
                    min_value=_embedded_number(
                        raw_gate["min_value"], f"quality_gates[{index}].min_value"
                    ),
                    max_value=_embedded_number(
                        raw_gate["max_value"], f"quality_gates[{index}].max_value"
                    ),
                    max_absolute_drop=_embedded_number(
                        raw_gate["max_absolute_drop"],
                        f"quality_gates[{index}].max_absolute_drop",
                    ),
                    max_relative_drop=_embedded_number(
                        raw_gate["max_relative_drop"],
                        f"quality_gates[{index}].max_relative_drop",
                    ),
                )
            )
        except ConfigurationError as exc:
            raise ConfigurationError(
                f"candidate embedded quality_gates[{index}] is invalid"
            ) from exc
    policy_hash = candidate.manifest.get("quality_gate_policy_hash")
    expected_policy_hash = content_hash(cast(JSONValue, raw_gates))
    if policy_hash != expected_policy_hash:
        raise ConfigurationError(
            "candidate embedded quality gate policy does not match its run identity"
        )
    return tuple(gates)


def _validate_embedded_candidate(candidate: EvaluationResult) -> None:
    """Validate producer invariants before trusting an embedded gate policy."""

    report = check_comparability(candidate, candidate)
    if not report.comparable:
        raise IncomparableRunError(
            "candidate result violates producer manifest invariants; inspect .issues",
            issues=report.issues,
        )
    required = {
        "chunk_hash",
        "dataset_hash",
        "index_hashes",
        "metric_version",
        "quality_gate_policy_hash",
        "relevance_level",
        "retrievers",
        "retriever_settings",
        "seed",
        "top_k",
    }
    missing = sorted(required - set(candidate.manifest))
    if missing:
        raise ConfigurationError(
            "candidate result is missing configured run identity fields"
        )
    manifest = candidate.manifest
    for field in (
        "chunk_hash",
        "dataset_hash",
        "quality_gate_policy_hash",
    ):
        if not _is_sha256(manifest[field]):
            raise ConfigurationError(
                f"candidate result manifest.{field} must be a SHA-256 hash"
            )
    seed = manifest["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ConfigurationError(
            "candidate result manifest.seed must be a non-negative integer"
        )
    raw_retrievers = manifest["retrievers"]
    if (
        isinstance(raw_retrievers, (str, bytes))
        or not isinstance(raw_retrievers, Sequence)
        or not raw_retrievers
        or any(not isinstance(name, str) or not name.strip() for name in raw_retrievers)
        or len(set(raw_retrievers)) != len(raw_retrievers)
        or set(raw_retrievers) != set(candidate.metrics)
    ):
        raise ConfigurationError(
            "candidate result manifest.retrievers does not match result retrievers"
        )
    retriever_settings = manifest["retriever_settings"]
    if (
        not isinstance(retriever_settings, Mapping)
        or set(retriever_settings) != set(candidate.metrics)
        or any(not isinstance(value, Mapping) for value in retriever_settings.values())
    ):
        raise ConfigurationError(
            "candidate result manifest.retriever_settings is invalid"
        )
    index_hashes = manifest["index_hashes"]
    if not isinstance(index_hashes, Mapping) or any(
        not isinstance(key, str) or not key.strip() or not _is_sha256(value)
        for key, value in index_hashes.items()
    ):
        raise ConfigurationError("candidate result manifest.index_hashes is invalid")
    if not _is_sha256(candidate.run_id):
        raise ConfigurationError("candidate result run ID must be a SHA-256 hash")
    expected_run_id = content_hash({key: manifest[key] for key in sorted(required)})
    if candidate.run_id != expected_run_id:
        raise ConfigurationError(
            "candidate result run identity does not match its manifest"
        )


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _embedded_string(value: object, field: str) -> str:
    if not isinstance(value, str):
        raise ConfigurationError(f"candidate embedded {field} must be a string")
    return value


def _embedded_number(value: object, field: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigurationError(f"candidate embedded {field} must be numeric")
    try:
        return float(value)
    except OverflowError as exc:
        raise ConfigurationError(f"candidate embedded {field} must be finite") from exc


def _path_from_input(value: str | os.PathLike[str] | None, field: str) -> Path:
    if value is None:
        raise ConfigurationError(f"{field} must be provided")
    if isinstance(value, str) and not value.strip():
        raise ConfigurationError(f"{field} must not be empty")
    try:
        path = Path(value)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(f"{field} must be a valid path") from exc
    return path


def _checked_input_file(value: str | os.PathLike[str], field: str) -> Path:
    path = _path_from_input(value, field)
    absolute = path.absolute()
    _reject_symlink_components(absolute, stop=absolute)
    try:
        if not path.exists() or not path.is_file():
            raise ConfigurationError(f"{field} must be an existing file")
    except ConfigurationError:
        raise
    except (OSError, ValueError) as exc:
        raise ConfigurationError(f"{field} is not accessible") from exc
    return path


_WINDOWS_DRIVE_PREFIX = re.compile(r"^[A-Za-z]:")


def _require_output_path(value: object, *, field_name: str) -> Path:
    message = f"{field_name} must be a path"
    try:
        if issubclass(type(value), (str, bytes, bytearray)) or not issubclass(
            type(value), os.PathLike
        ):
            raise EvaluationError(message)
        raw = os.fspath(cast(os.PathLike[str], value))
        if issubclass(type(raw), bytes):
            raise EvaluationError(message)
        plain = str.__str__(raw)
        if "\x00" in plain:
            raise EvaluationError(message)
        path = Path(plain)
        parts = path.parts
    except EvaluationError:
        raise
    except Exception as exc:
        raise EvaluationError(message) from exc
    if ".." in parts:
        raise EvaluationError(message)
    return path


def _require_output_paths(
    values: object, *, field_name: str, target: Path
) -> tuple[Path, ...]:
    message = f"{field_name} must be a sequence of paths"
    try:
        if issubclass(
            type(values), (str, bytes, bytearray, memoryview)
        ) or not issubclass(type(values), Sequence):
            raise EvaluationError(message)
        paths = [
            _require_output_path(value, field_name=f"{field_name}[{index}]")
            for index, value in enumerate(cast(Sequence[object], values))
        ]
    except EvaluationError:
        raise
    except Exception as exc:
        raise EvaluationError(message) from exc
    for path in paths:
        if path == target:
            raise EvaluationError(f"{field_name} must be within the target directory")
        try:
            relative = path.relative_to(target)
        except ValueError as exc:
            raise EvaluationError(
                f"{field_name} must be within the target directory"
            ) from exc
        serialized = relative.as_posix()
        first_part = relative.parts[0] if relative.parts else ""
        if (
            _WINDOWS_DRIVE_PREFIX.match(first_part)
            or serialized.startswith("/")
            or "\\" in serialized
        ):
            raise EvaluationError(f"{field_name} must be within the target directory")
    return tuple(paths)


def _require_output_path_tuple(values: object, *, field_name: str) -> tuple[Path, ...]:
    message = f"{field_name} must be a sequence of paths"
    paths: list[Path] = []
    try:
        if issubclass(
            type(values), (str, bytes, bytearray, memoryview)
        ) or not issubclass(type(values), Sequence):
            raise EvaluationError(message)
        for index, value in enumerate(cast(Sequence[object], values)):
            item_name = f"{field_name}[{index}]"
            item_message = f"{item_name} must be a path"
            if issubclass(type(value), (str, bytes, bytearray)) or not issubclass(
                type(value), os.PathLike
            ):
                raise EvaluationError(item_message)
            raw = os.fspath(cast(os.PathLike[str], value))
            if issubclass(type(raw), bytes):
                raise EvaluationError(item_message)
            paths.append(Path(str.__str__(raw)))
    except EvaluationError:
        raise
    except Exception as exc:
        raise EvaluationError(message) from exc
    return tuple(paths)


def _require_output_choices(
    values: object, *, field_name: str, allowed: tuple[str, ...]
) -> tuple[str, ...]:
    message = f"{field_name} must be a sequence of strings"
    try:
        if issubclass(
            type(values), (str, bytes, bytearray, memoryview)
        ) or not issubclass(type(values), Sequence):
            raise EvaluationError(message)
        items = [
            _require_output_choice(
                value, field_name=f"{field_name}[{index}]", allowed=allowed
            )
            for index, value in enumerate(cast(Sequence[object], values))
        ]
    except EvaluationError:
        raise
    except Exception as exc:
        raise EvaluationError(message) from exc
    return tuple(items)


_RecordT = TypeVar("_RecordT")


def _require_output_records(
    values: object,
    *,
    field_name: str,
    record_type: type[_RecordT],
    record_name: str,
) -> tuple[_RecordT, ...]:
    message = f"{field_name} must be a sequence of {record_name} values"
    records: list[_RecordT] = []
    try:
        if issubclass(
            type(values), (str, bytes, bytearray, memoryview)
        ) or not issubclass(type(values), Sequence):
            raise EvaluationError(message)
        for index, value in enumerate(cast(Sequence[object], values)):
            if not issubclass(type(value), record_type):
                raise EvaluationError(f"{field_name}[{index}] must be a {record_name}")
            records.append(cast(_RecordT, value))
    except EvaluationError:
        raise
    except Exception as exc:
        raise EvaluationError(message) from exc
    return tuple(records)


def _require_output_text(value: object, *, field_name: str) -> str:
    if not issubclass(type(value), str):
        raise EvaluationError(f"{field_name} must be a non-empty string")
    return require_non_empty_string(
        str.__str__(cast(str, value)),
        field_name=field_name,
        error_type=EvaluationError,
    )


def _require_output_text_tuple(
    values: object, *, field_name: str, unique: bool = False
) -> tuple[str, ...]:
    message = f"{field_name} must be a sequence of strings"
    try:
        if issubclass(
            type(values), (str, bytes, bytearray, memoryview)
        ) or not issubclass(type(values), Sequence):
            raise EvaluationError(message)
        items = [
            _require_output_text(value, field_name=f"{field_name}[{index}]")
            for index, value in enumerate(cast(Sequence[object], values))
        ]
    except EvaluationError:
        raise
    except Exception as exc:
        raise EvaluationError(message) from exc
    result = tuple(items)
    if unique and not has_unique_items(
        result,
        error_type=EvaluationError,
        error_message=f"{field_name} must be unique",
    ):
        raise EvaluationError(f"{field_name} must be unique")
    return result


_PairT = TypeVar("_PairT")


def _validate_output_pairs(
    values: object,
    *,
    field_name: str,
    validate: Callable[[int, object, object], _PairT],
) -> tuple[_PairT, ...]:
    message = f"{field_name} must be a sequence of pairs"
    pairs: list[_PairT] = []
    try:
        if issubclass(
            type(values), (str, bytes, bytearray, memoryview)
        ) or not issubclass(type(values), Sequence):
            raise EvaluationError(message)
        for index, pair in enumerate(cast(Sequence[object], values)):
            if issubclass(
                type(pair), (str, bytes, bytearray, memoryview)
            ) or not issubclass(type(pair), Sequence):
                raise EvaluationError(f"{field_name}[{index}] must be a pair")
            iterator = iter(cast(Sequence[object], pair))
            try:
                first = next(iterator)
                second = next(iterator)
            except StopIteration:
                raise EvaluationError(f"{field_name}[{index}] must be a pair") from None
            validated = validate(index, first, second)
            try:
                next(iterator)
            except StopIteration:
                pass
            else:
                raise EvaluationError(f"{field_name}[{index}] must be a pair")
            pairs.append(validated)
    except EvaluationError:
        raise
    except Exception as exc:
        raise EvaluationError(message) from exc
    return tuple(pairs)


def _require_output_count(value: object, *, field_name: str) -> int:
    message = f"{field_name} must be a non-negative integer"
    if issubclass(type(value), bool) or not issubclass(type(value), int):
        raise EvaluationError(message)
    plain = int.__add__(cast(int, value), 0)
    if plain < 0:
        raise EvaluationError(message)
    try:
        str(plain)
    except (OverflowError, ValueError) as exc:
        raise EvaluationError(message) from exc
    return plain


def _require_output_positive_int(value: object, *, field_name: str) -> int:
    message = f"{field_name} must be a positive integer"
    if issubclass(type(value), bool) or not issubclass(type(value), int):
        raise EvaluationError(message)
    plain = int.__add__(cast(int, value), 0)
    if plain <= 0:
        raise EvaluationError(message)
    try:
        str(plain)
    except (OverflowError, ValueError) as exc:
        raise EvaluationError(message) from exc
    return plain


def _require_output_choice(
    value: object, *, field_name: str, allowed: tuple[str, ...]
) -> str:
    message = f"{field_name} must be one of {sorted(allowed)}"
    if not issubclass(type(value), str):
        raise EvaluationError(message)
    plain = str.__str__(cast(str, value))
    if plain not in allowed:
        raise EvaluationError(message)
    return plain


def _require_output_finite(
    value: object, *, message: str, minimum: float | None = None
) -> float:
    if issubclass(type(value), bool) or not issubclass(type(value), (int, float)):
        raise EvaluationError(message)
    try:
        if issubclass(type(value), int):
            plain = float(int.__add__(cast(int, value), 0))
        else:
            plain = float.__float__(cast(float, value))
    except Exception as exc:
        raise EvaluationError(message) from exc
    if not math.isfinite(plain) or (minimum is not None and plain < minimum):
        raise EvaluationError(message)
    return plain


def _strict_json(value: dict[str, JSONValue]) -> str:
    try:
        return (
            json.dumps(
                value,
                allow_nan=False,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
    except (TypeError, ValueError) as exc:
        raise EvaluationError("application output could not be serialized") from exc


def _validation_result(
    config: RetrievalConfig, runner: EvaluationRunner
) -> ValidationResult:
    """Adapt runner's validated input snapshot to the application result."""

    # EvaluationRunner intentionally owns corpus/dataset construction.  This
    # is the only adapter that reads its validated private snapshot; no CLI
    # code depends on runner internals.
    return ValidationResult(
        config=config,
        document_count=len(runner._documents),
        query_count=len(runner._queries),
        retriever_names=tuple(retriever.name for retriever in runner._retrievers),
    )


def _reject_symlink_components(path: Path, *, stop: Path) -> None:
    """Reject existing symlinks from ``path`` through the owned ``stop`` path."""

    current = path
    try:
        while True:
            if current.is_symlink():
                raise ConfigurationError("path symlinks are not allowed")
            if current == stop:
                break
            parent = current.parent
            if parent == current:
                break
            current = parent
    except ConfigurationError:
        raise
    except (OSError, ValueError) as exc:
        raise ConfigurationError("path is not accessible") from exc


def _validate_output_directory(path: Path) -> None:
    _reject_symlink_components(path, stop=path)
    try:
        if path.exists() and not path.is_dir():
            raise ConfigurationError("output directory must be a directory")
    except ConfigurationError:
        raise
    except (OSError, ValueError) as exc:
        raise ConfigurationError("output directory is not accessible") from exc


def _normalize_formats(values: Sequence[str]) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise ConfigurationError("formats must be a sequence of values")
    selected: list[str] = []
    try:
        iterator = iter(values)
    except TypeError as exc:
        raise ConfigurationError("formats must be a sequence of values") from exc
    for value in iterator:
        if not isinstance(value, str) or value not in _SUPPORTED_FORMATS:
            raise ConfigurationError("format must be one of json, csv, or html")
        if value not in selected:
            selected.append(value)
    if not selected:
        raise ConfigurationError("at least one report format is required")
    return tuple(
        format_name
        for format_name in ("json", "csv", "html")
        if format_name in selected
    )


__all__ = [
    "ComparisonOutput",
    "ComparisonRow",
    "ExperimentOutput",
    "GateOutput",
    "InitializedProject",
    "InspectionOutput",
    "QueryEvidence",
    "ValidationResult",
    "compare_result_files",
    "evaluate_configured_quality_gates",
    "initialize_project",
    "inspect_result",
    "run_configured_experiment",
    "validate_config_inputs",
]
