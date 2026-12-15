"""Safe loading and atomic persistence for evaluation result JSON."""

from __future__ import annotations

import json
import os
import stat
import tempfile
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

from retrieval_lab.domain import ConstraintType, QualityGateCheck, QualityGateResult
from retrieval_lab.domain._strict_json import DuplicateKeyError as _DuplicateKey
from retrieval_lab.domain._strict_json import parse_finite_float as _parse_float
from retrieval_lab.domain._strict_json import reject_constant as _reject_constant
from retrieval_lab.domain._strict_json import unique_object_pairs as _object_pairs
from retrieval_lab.domain._validation import (
    require_finite_float,
    require_non_empty_string,
    require_non_negative_int,
    require_positive_int,
    require_unique_excluded_query_ids,
)
from retrieval_lab.domain.json_types import JSONValue
from retrieval_lab.evaluation.latency import LatencyStats
from retrieval_lab.exceptions import EvaluationError

if TYPE_CHECKING:
    from retrieval_lab.domain import (
        EvaluationResult,
        QueryEvaluation,
        RetrieverMetrics,
    )


_MAX_RESULT_BYTES = 64 * 1024 * 1024
_READ_CHUNK_BYTES = 64 * 1024
_REQUIRED_ROOT = {"schema_version", "run", "retrievers", "quality_gates"}
_REQUIRED_RUN = {"id", "manifest"}
_REQUIRED_RETRIEVER = {"metrics", "per_query"}
_REQUIRED_QUERY = {"query_id", "retrieved_ids", "metrics"}
_REQUIRED_GATE = {
    "gate_index",
    "retriever",
    "metric",
    "checks",
    "passed",
    "candidate_run_id",
    "baseline_run_id",
}
_REQUIRED_GATE_CHECK = {
    "constraint",
    "actual",
    "threshold",
    "passed",
    "reason",
    "absolute_tolerance",
    "relative_tolerance",
    "status",
}
_REQUIRED_LATENCY = {
    "mean_ms",
    "p50_ms",
    "p95_ms",
    "max_ms",
    "sample_count",
    "failure_count",
}


def _parse_json(text: str) -> Mapping[str, object]:
    try:
        value = json.loads(
            text,
            object_pairs_hook=_object_pairs,
            parse_constant=_reject_constant,
            parse_float=_parse_float,
        )
    except (json.JSONDecodeError, _DuplicateKey, TypeError, ValueError) as exc:
        raise EvaluationError(f"evaluation result JSON is invalid: {exc}") from exc
    if not isinstance(value, Mapping):
        raise EvaluationError("evaluation result JSON root must be an object")
    return value


def _mapping(value: object, path: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise EvaluationError(f"{path} must be an object")
    if any(not isinstance(key, str) for key in value):
        raise EvaluationError(f"{path} keys must be strings")
    return cast(Mapping[str, object], value)


def _required_mapping(
    value: object, path: str, fields: set[str]
) -> Mapping[str, object]:
    result = _mapping(value, path)
    missing = sorted(fields - set(result))
    if missing:
        raise EvaluationError(f"{path} missing required fields {missing!r}")
    return result


def _metric_key(value: object, path: str) -> tuple[str, int]:
    key = require_non_empty_string(value, field_name=path, error_type=EvaluationError)
    if key.count("@") != 1:
        raise EvaluationError(f"{path} must use exactly one metric@cutoff separator")
    name, raw_cutoff = key.split("@")
    if not name or not raw_cutoff or not raw_cutoff.isdecimal():
        raise EvaluationError(f"{path} must use a non-empty metric and cutoff")
    if raw_cutoff != str(int(raw_cutoff)):
        raise EvaluationError(f"{path} cutoff must be canonical decimal")
    cutoff = require_positive_int(
        int(raw_cutoff), field_name=f"{path} cutoff", error_type=EvaluationError
    )
    return name, cutoff


def _flattened_metrics(value: object, path: str) -> dict[int, dict[str, float]]:
    mapping = _mapping(value, path)
    if not mapping:
        raise EvaluationError(f"{path} must not be empty")
    result: dict[int, dict[str, float]] = {}
    for raw_key, raw_value in mapping.items():
        name, cutoff = _metric_key(raw_key, f"{path}.{raw_key}")
        metrics = result.setdefault(cutoff, {})
        if name in metrics:
            raise EvaluationError(f"{path} contains duplicate metric {name!r}")
        metrics[name] = require_finite_float(
            raw_value, field_name=f"{path}.{raw_key}", error_type=EvaluationError
        )
    return result


def _parse_latency(value: object, path: str) -> LatencyStats:
    mapping = _required_mapping(value, path, _REQUIRED_LATENCY)
    warnings_value = mapping.get("warnings", [])
    if not isinstance(warnings_value, Sequence) or isinstance(
        warnings_value, (str, bytes)
    ):
        raise EvaluationError(f"{path}.warnings must be a list of strings")
    warnings = tuple(
        require_non_empty_string(
            item, field_name=f"{path}.warnings[]", error_type=EvaluationError
        )
        for item in warnings_value
    )
    return LatencyStats(
        mean_ms=require_finite_float(
            mapping["mean_ms"], field_name=f"{path}.mean_ms", error_type=EvaluationError
        ),
        p50_ms=require_finite_float(
            mapping["p50_ms"], field_name=f"{path}.p50_ms", error_type=EvaluationError
        ),
        p95_ms=require_finite_float(
            mapping["p95_ms"], field_name=f"{path}.p95_ms", error_type=EvaluationError
        ),
        max_ms=require_finite_float(
            mapping["max_ms"], field_name=f"{path}.max_ms", error_type=EvaluationError
        ),
        sample_count=require_non_negative_int(
            mapping["sample_count"],
            field_name=f"{path}.sample_count",
            error_type=EvaluationError,
        ),
        failure_count=require_non_negative_int(
            mapping["failure_count"],
            field_name=f"{path}.failure_count",
            error_type=EvaluationError,
        ),
        warnings=warnings,
    )


def _optional_string(value: object, path: str) -> str | None:
    if value is None:
        return None
    return require_non_empty_string(value, field_name=path, error_type=EvaluationError)


def _boolean(value: object, path: str) -> bool:
    if not isinstance(value, bool):
        raise EvaluationError(f"{path} must be boolean")
    return value


def _parse_quality_gates(
    value: object,
    path: str,
    *,
    candidate_run_id: str,
) -> tuple[QualityGateResult, ...]:
    if not isinstance(value, list):
        raise EvaluationError(f"{path} must be a list")
    results: list[QualityGateResult] = []
    identities: set[int] = set()
    for index, raw_gate in enumerate(value):
        gate_path = f"{path}[{index}]"
        gate = _required_mapping(raw_gate, gate_path, _REQUIRED_GATE)
        retriever = require_non_empty_string(
            gate["retriever"],
            field_name=f"{gate_path}.retriever",
            error_type=EvaluationError,
        )
        metric = require_non_empty_string(
            gate["metric"], field_name=f"{gate_path}.metric", error_type=EvaluationError
        )
        gate_index = require_non_negative_int(
            gate["gate_index"],
            field_name=f"{gate_path}.gate_index",
            error_type=EvaluationError,
        )
        baseline_run_id = _optional_string(
            gate["baseline_run_id"], f"{gate_path}.baseline_run_id"
        )
        stored_candidate = require_non_empty_string(
            gate["candidate_run_id"],
            field_name=f"{gate_path}.candidate_run_id",
            error_type=EvaluationError,
        )
        if stored_candidate != candidate_run_id:
            raise EvaluationError(
                f"{gate_path}.candidate_run_id does not match result run"
            )
        raw_checks = gate["checks"]
        if not isinstance(raw_checks, list) or not raw_checks:
            raise EvaluationError(f"{gate_path}.checks must be a non-empty list")
        checks: list[QualityGateCheck] = []
        for check_index, raw_check in enumerate(raw_checks):
            check_path = f"{gate_path}.checks[{check_index}]"
            check = _required_mapping(raw_check, check_path, _REQUIRED_GATE_CHECK)
            constraint = require_non_empty_string(
                check["constraint"],
                field_name=f"{check_path}.constraint",
                error_type=EvaluationError,
            )
            actual_value = check["actual"]
            actual = (
                None
                if actual_value is None
                else require_finite_float(
                    actual_value,
                    field_name=f"{check_path}.actual",
                    error_type=EvaluationError,
                )
            )
            threshold = require_finite_float(
                check["threshold"],
                field_name=f"{check_path}.threshold",
                error_type=EvaluationError,
            )
            passed = _boolean(check["passed"], f"{check_path}.passed")
            reason = require_non_empty_string(
                check["reason"],
                field_name=f"{check_path}.reason",
                error_type=EvaluationError,
            )
            absolute_tolerance = require_finite_float(
                check["absolute_tolerance"],
                field_name=f"{check_path}.absolute_tolerance",
                error_type=EvaluationError,
            )
            relative_tolerance = require_finite_float(
                check["relative_tolerance"],
                field_name=f"{check_path}.relative_tolerance",
                error_type=EvaluationError,
            )
            status = require_non_empty_string(
                check["status"],
                field_name=f"{check_path}.status",
                error_type=EvaluationError,
            )
            check_retriever = _optional_string(
                check.get("retriever"), f"{check_path}.retriever"
            )
            check_metric = _optional_string(check.get("metric"), f"{check_path}.metric")
            check_candidate = _optional_string(
                check.get("candidate_run_id"), f"{check_path}.candidate_run_id"
            )
            check_baseline = _optional_string(
                check.get("baseline_run_id"), f"{check_path}.baseline_run_id"
            )
            if check_retriever is not None and check_retriever != retriever:
                raise EvaluationError(f"{check_path}.retriever does not match gate")
            if check_metric is not None and check_metric != metric:
                raise EvaluationError(f"{check_path}.metric does not match gate")
            if check_candidate is not None and check_candidate != stored_candidate:
                raise EvaluationError(
                    f"{check_path}.candidate_run_id does not match gate"
                )
            if check_baseline is not None and check_baseline != baseline_run_id:
                raise EvaluationError(
                    f"{check_path}.baseline_run_id does not match gate"
                )
            checks.append(
                QualityGateCheck(
                    retriever=retriever,
                    metric=metric,
                    constraint=cast(ConstraintType, constraint),
                    actual=actual,
                    threshold=threshold,
                    passed=passed,
                    reason=reason,
                    candidate_run_id=stored_candidate,
                    baseline_run_id=baseline_run_id,
                    absolute_tolerance=absolute_tolerance,
                    relative_tolerance=relative_tolerance,
                    status=cast(
                        Literal["defined", "undefined_baseline_zero_regression"],
                        status,
                    ),
                )
            )
        result = QualityGateResult(
            retriever=retriever,
            metric=metric,
            checks=tuple(checks),
            passed=_boolean(gate["passed"], f"{gate_path}.passed"),
            candidate_run_id=stored_candidate,
            baseline_run_id=baseline_run_id,
            gate_index=gate_index,
        )
        if gate_index in identities:
            raise EvaluationError(f"{path} contains duplicate gate")
        identities.add(gate_index)
        results.append(result)
    return tuple(results)


def _parse_query(value: object, path: str) -> QueryEvaluation:
    from retrieval_lab.domain import QueryEvaluation

    mapping = _required_mapping(value, path, _REQUIRED_QUERY)
    retrieved = mapping["retrieved_ids"]
    if not isinstance(retrieved, Sequence) or isinstance(retrieved, (str, bytes)):
        raise EvaluationError(f"{path}.retrieved_ids must be a list of strings")
    retrieved_ids = tuple(
        require_non_empty_string(
            item, field_name=f"{path}.retrieved_ids[]", error_type=EvaluationError
        )
        for item in retrieved
    )
    latency_value = mapping.get("search_latency_ms")
    search_latency = (
        None
        if latency_value is None
        else require_finite_float(
            latency_value,
            field_name=f"{path}.search_latency_ms",
            error_type=EvaluationError,
        )
    )
    warnings_value = mapping.get("warnings", [])
    if not isinstance(warnings_value, Sequence) or isinstance(
        warnings_value, (str, bytes)
    ):
        raise EvaluationError(f"{path}.warnings must be a list of strings")
    warnings = tuple(
        require_non_empty_string(
            item, field_name=f"{path}.warnings[]", error_type=EvaluationError
        )
        for item in warnings_value
    )
    raw_cutoff_evidence = mapping.get("retrieved_ids_by_cutoff")
    cutoff_evidence: dict[int, tuple[str, ...]] | None = None
    if raw_cutoff_evidence is not None:
        evidence_mapping = _mapping(
            raw_cutoff_evidence, f"{path}.retrieved_ids_by_cutoff"
        )
        cutoff_evidence = {}
        for raw_cutoff, raw_ids in evidence_mapping.items():
            try:
                cutoff = int(raw_cutoff)
            except (OverflowError, ValueError) as exc:
                raise EvaluationError(
                    f"{path}.retrieved_ids_by_cutoff keys must be canonical "
                    "positive integers"
                ) from exc
            if str(cutoff) != raw_cutoff or cutoff <= 0:
                raise EvaluationError(
                    f"{path}.retrieved_ids_by_cutoff keys must be canonical "
                    "positive integers"
                )
            if isinstance(raw_ids, (str, bytes)) or not isinstance(raw_ids, Sequence):
                raise EvaluationError(
                    f"{path}.retrieved_ids_by_cutoff[{raw_cutoff}] must be a list"
                )
            cutoff_evidence[cutoff] = tuple(
                require_non_empty_string(
                    item,
                    field_name=f"{path}.retrieved_ids_by_cutoff[{raw_cutoff}][]",
                    error_type=EvaluationError,
                )
                for item in raw_ids
            )
    return QueryEvaluation(
        query_id=require_non_empty_string(
            mapping["query_id"],
            field_name=f"{path}.query_id",
            error_type=EvaluationError,
        ),
        retrieved_ids=retrieved_ids,
        metrics_by_cutoff=_flattened_metrics(mapping["metrics"], f"{path}.metrics"),
        search_latency_ms=search_latency,
        warnings=warnings,
        retrieved_ids_by_cutoff=cutoff_evidence,
    )


def _same_metric_shape(
    left: Mapping[int, Mapping[str, float]],
    right: Mapping[int, Mapping[str, float]],
) -> bool:
    return {(cutoff, name) for cutoff, values in left.items() for name in values} == {
        (cutoff, name) for cutoff, values in right.items() for name in values
    }


def _validate_aggregate(
    aggregate: RetrieverMetrics,
    queries: Sequence[QueryEvaluation],
    path: str,
) -> None:
    expected: dict[int, dict[str, float]] = {}
    for cutoff, metric_values in aggregate.metrics_by_cutoff.items():
        expected[cutoff] = {}
        for name in metric_values:
            expected[cutoff][name] = sum(
                query.metrics_by_cutoff[cutoff][name] for query in queries
            ) / len(queries)
    for cutoff, values in aggregate.metrics_by_cutoff.items():
        for name, actual in values.items():
            if abs(actual - expected[cutoff][name]) > 1e-12:
                raise EvaluationError(
                    f"{path}.metrics.{name}@{cutoff} does not match per-query aggregate"
                )


def result_from_dict(payload: Mapping[str, object]) -> EvaluationResult:
    """Reconstruct a validated result from the canonical JSON-compatible shape."""

    from retrieval_lab.domain import EvaluationResult, RetrieverMetrics

    root = _required_mapping(payload, "result", _REQUIRED_ROOT)
    schema_version = root["schema_version"]
    if isinstance(schema_version, bool) or schema_version != 1:
        raise EvaluationError("result.schema_version must be exactly 1")
    quality_gates = root["quality_gates"]
    run = _required_mapping(root["run"], "result.run", _REQUIRED_RUN)
    run_id = require_non_empty_string(
        run["id"], field_name="result.run.id", error_type=EvaluationError
    )
    manifest = _mapping(run["manifest"], "result.run.manifest")
    excluded_query_ids: tuple[str, ...] | None = None
    if "excluded_query_ids" in manifest:
        excluded_query_ids = require_unique_excluded_query_ids(
            manifest["excluded_query_ids"], error_type=EvaluationError
        )
    parsed_quality_gates = _parse_quality_gates(
        quality_gates,
        "result.quality_gates",
        candidate_run_id=run_id,
    )
    retriever_mapping = _mapping(root["retrievers"], "result.retrievers")
    if not retriever_mapping:
        raise EvaluationError("result.retrievers must not be empty")

    metrics: dict[str, RetrieverMetrics] = {}
    query_results: dict[str, tuple[QueryEvaluation, ...]] = {}
    latency: dict[str, LatencyStats] = {}
    expected_query_ids: tuple[str, ...] | None = None
    expected_metric_shape: Mapping[int, Mapping[str, float]] | None = None
    latency_presence: bool | None = None
    for name, raw_retriever in retriever_mapping.items():
        retriever_name = require_non_empty_string(
            name, field_name="result.retrievers name", error_type=EvaluationError
        )
        mapping = _required_mapping(
            raw_retriever,
            f"result.retrievers[{retriever_name!r}]",
            _REQUIRED_RETRIEVER,
        )
        aggregate_shape = _flattened_metrics(
            mapping["metrics"],
            f"result.retrievers[{retriever_name!r}].metrics",
        )
        aggregate = RetrieverMetrics(metrics_by_cutoff=aggregate_shape)
        raw_queries = mapping["per_query"]
        if not isinstance(raw_queries, Sequence) or isinstance(
            raw_queries, (str, bytes)
        ):
            raise EvaluationError(
                f"result.retrievers[{retriever_name!r}].per_query must be a list"
            )
        queries = tuple(
            _parse_query(
                item, f"result.retrievers[{retriever_name!r}].per_query[{index}]"
            )
            for index, item in enumerate(raw_queries)
        )
        if not queries:
            raise EvaluationError(
                f"result.retrievers[{retriever_name!r}].per_query must not be empty"
            )
        query_ids = tuple(query.query_id for query in queries)
        if len(set(query_ids)) != len(query_ids):
            raise EvaluationError(
                f"result.retrievers[{retriever_name!r}].per_query query IDs "
                "must be unique"
            )
        if expected_query_ids is None:
            expected_query_ids = query_ids
        elif query_ids != expected_query_ids:
            raise EvaluationError(
                f"result.retrievers[{retriever_name!r}].per_query query "
                "IDs/order differ"
            )
        if expected_metric_shape is None:
            expected_metric_shape = aggregate_shape
        elif not _same_metric_shape(expected_metric_shape, aggregate_shape):
            raise EvaluationError(
                f"result.retrievers[{retriever_name!r}].metrics shape differs"
            )
        for index, query in enumerate(queries):
            if not _same_metric_shape(aggregate_shape, query.metrics_by_cutoff):
                raise EvaluationError(
                    f"result.retrievers[{retriever_name!r}].per_query[{index}]"
                    ".metrics shape differs"
                )
        _validate_aggregate(
            aggregate,
            queries,
            f"result.retrievers[{retriever_name!r}]",
        )
        has_latency = "latency" in mapping
        if latency_presence is None:
            latency_presence = has_latency
        elif latency_presence != has_latency:
            raise EvaluationError(
                "result.retrievers must either all contain latency or all omit it"
            )
        if has_latency:
            latency[retriever_name] = _parse_latency(
                mapping["latency"], f"result.retrievers[{retriever_name!r}].latency"
            )
        metrics[retriever_name] = aggregate
        query_results[retriever_name] = queries

    if excluded_query_ids is not None and expected_query_ids is not None:
        overlap = sorted(set(excluded_query_ids) & set(expected_query_ids))
        if overlap:
            raise EvaluationError(
                "result.run.manifest.excluded_query_ids must not overlap "
                f"evaluated query IDs: {', '.join(overlap)}"
            )

    return EvaluationResult(
        run_id=run_id,
        metrics=metrics,
        query_results=query_results,
        manifest=cast(Mapping[str, JSONValue], manifest),
        schema_version=1,
        latency=latency if latency_presence else None,
        quality_gates=parsed_quality_gates,
    )


def result_from_json(text: str) -> EvaluationResult:
    """Load a result from JSON text without reading a path or executing objects."""

    if not isinstance(text, str):
        raise EvaluationError("result JSON text must be a string")
    return result_from_dict(_parse_json(text))


def _validate_max_bytes(max_bytes: object) -> int:
    if type(max_bytes) is bool or not issubclass(type(max_bytes), int):
        raise EvaluationError("max_bytes must be a positive integer")
    normalized = int.__int__(cast(int, max_bytes))
    if normalized <= 0:
        raise EvaluationError("max_bytes must be a positive integer")
    return normalized


class _ResultReadLimitError(EvaluationError):
    pass


def _read_bounded(path: Path, limit: int) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    descriptor = os.open(path, flags)
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode):
            raise OSError("result path is not a regular file")
        if metadata.st_size > limit:
            raise _ResultReadLimitError(f"result file exceeds max_bytes ({limit})")
        data = bytearray()
        while True:
            request = min(_READ_CHUNK_BYTES, limit + 1 - len(data))
            assert request > 0
            block = os.read(descriptor, request)
            if not block:
                return bytes(data)
            data.extend(block)
            if len(data) > limit:
                raise _ResultReadLimitError(f"result file exceeds max_bytes ({limit})")
    finally:
        os.close(descriptor)


def load_result(
    path: str | os.PathLike[str],
    *,
    max_bytes: int = _MAX_RESULT_BYTES,
) -> EvaluationResult:
    """Load and validate a UTF-8 result JSON file under a size limit."""

    limit = _validate_max_bytes(max_bytes)
    try:
        source = Path(path)
        raw = _read_bounded(source, limit)
        text = raw.decode("utf-8")
    except EvaluationError:
        raise
    except (OSError, TypeError, ValueError, UnicodeError) as exc:
        raise EvaluationError(f"could not read result JSON from {path!s}") from exc
    return result_from_json(text)


def _atomic_write_text(path: str | os.PathLike[str], text: str) -> Path:
    """Write UTF-8 text through fsync and same-directory replacement."""

    try:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
    except (OSError, TypeError, ValueError) as exc:
        raise EvaluationError(f"could not prepare output path {path!s}") from exc
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=output.parent,
            prefix=f".{output.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, output)
        temporary = None
        return output
    except (OSError, TypeError, ValueError) as exc:
        raise EvaluationError(f"could not atomically write {output}") from exc
    finally:
        if temporary is not None:
            with suppress(OSError):
                temporary.unlink()


__all__ = [
    "_atomic_write_text",
    "load_result",
    "result_from_dict",
    "result_from_json",
]
