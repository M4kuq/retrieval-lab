"""Immutable, typed configuration records for Retrieval Lab.

The records in this module contain no I/O and are intentionally independent of
the YAML parser.  They are also the normalized configuration representation
recorded in an evaluation manifest.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath
from typing import Literal, TypeAlias, TypeVar

from retrieval_lab._dataset_defaults import DEFAULT_SPLIT_BY_FORMAT
from retrieval_lab.domain import JSONValue
from retrieval_lab.domain._validation import (
    is_plain_file_name,
    require_finite_float,
    require_non_empty_string,
    require_non_negative_int,
    require_positive_int,
)
from retrieval_lab.exceptions import ConfigurationError

ChunkerType = Literal["recursive_characters", "sentence_boundary"]
DatasetFormat = Literal["native_jsonl", "beir", "msmarco", "natural_questions"]
BENCHMARK_FORMATS = ("beir", "msmarco", "natural_questions")
DATASET_FORMATS = ("native_jsonl", *BENCHMARK_FORMATS)
SPLIT_FORMATS = ("beir", "msmarco")


def default_split_for(dataset_format: DatasetFormat) -> str | None:
    """Return the split a benchmark loader uses when none is configured."""

    return DEFAULT_SPLIT_BY_FORMAT.get(dataset_format)


def effective_split_for(dataset: DatasetConfig) -> str | None:
    """Return the configured split, or the loader default for the format."""

    if dataset.split is not None:
        return dataset.split
    return default_split_for(dataset.format)


def dataset_format_choices() -> str:
    """Return the dataset format names formatted for an error message."""

    quoted = [f"'{name}'" for name in DATASET_FORMATS]
    return ", ".join(quoted[:-1]) + f", or {quoted[-1]}"


def split_format_choices() -> str:
    """Return the split format names formatted for an error message."""

    quoted = [f"'{name}'" for name in SPLIT_FORMATS]
    return " and ".join(quoted)


RelevanceLevel = Literal["document", "chunk"]
RetrieverType = Literal["keyword", "bm25", "dense", "hybrid"]
SUPPORTED_METRICS = (
    "hit_rate",
    "recall",
    "precision",
    "mrr",
    "ndcg",
    "ap",
    "f1",
    "r_precision",
    "rbp",
    "err",
    "dcg",
)
LEGACY_METRICS = ("hit_rate", "recall", "precision", "mrr", "ndcg", "ap", "f1")
_ORIGINAL_METRICS = ("hit_rate", "recall", "precision", "mrr", "ndcg", "ap")
_PRE_RBP_METRICS = (
    "hit_rate",
    "recall",
    "precision",
    "mrr",
    "ndcg",
    "ap",
    "f1",
    "r_precision",
)
_PRE_ERR_METRICS = (*_PRE_RBP_METRICS, "rbp")
_PRE_DCG_METRICS = (*_PRE_ERR_METRICS, "err")
LEGACY_METRIC_SETS = (
    frozenset(LEGACY_METRICS),
    frozenset(_ORIGINAL_METRICS),
    frozenset(_PRE_RBP_METRICS),
    frozenset(_PRE_ERR_METRICS),
    frozenset(_PRE_DCG_METRICS),
)
ACCEPTED_METRIC_SETS = (frozenset(SUPPORTED_METRICS), *LEGACY_METRIC_SETS)
SUPPORTED_LATENCY_METRICS = (
    "latency_mean_ms",
    "latency_p50_ms",
    "latency_p95_ms",
    "latency_max_ms",
)
SUPPORTED_REPORT_FORMATS = ("json", "csv", "html")


_ValueT = TypeVar("_ValueT")


def _unique_set(values: Iterable[_ValueT], error_message: str) -> set[_ValueT]:
    try:
        return set(values)
    except TypeError as exc:
        raise ConfigurationError(error_message) from exc


def _non_empty(value: object, field_name: str) -> str:
    return require_non_empty_string(
        value, field_name=field_name, error_type=ConfigurationError
    )


def _finite(value: object, field_name: str) -> float:
    return require_finite_float(
        value, field_name=field_name, error_type=ConfigurationError
    )


def _path(value: object, field_name: str) -> Path:
    if not isinstance(value, Path):
        raise ConfigurationError(f"{field_name} must be a Path")
    return value


def _quality_metric(value: str) -> None:
    if value in SUPPORTED_LATENCY_METRICS:
        return
    if value.count("@") != 1:
        raise ConfigurationError(
            "quality_gates.metric must be metric@positive_cutoff or a supported "
            "latency metric"
        )
    name, raw_cutoff = value.split("@")
    if name not in SUPPORTED_METRICS or not raw_cutoff.isdecimal():
        raise ConfigurationError("quality_gates.metric is not supported")
    try:
        cutoff = int(raw_cutoff)
    except ValueError as exc:
        raise ConfigurationError(
            "quality_gates.metric cutoff must be a canonical positive integer"
        ) from exc
    if cutoff <= 0 or raw_cutoff != str(cutoff):
        raise ConfigurationError(
            "quality_gates.metric cutoff must be canonical positive integer"
        )


@dataclass(frozen=True)
class ChunkerConfig:
    """Configuration for the deterministic character chunker."""

    type: ChunkerType = "recursive_characters"
    size: int = 512
    overlap: int = 64

    def __post_init__(self) -> None:
        if self.type not in ("recursive_characters", "sentence_boundary"):
            raise ConfigurationError(
                "corpus.chunker.type must be 'recursive_characters' "
                "or 'sentence_boundary'"
            )
        size = require_positive_int(
            self.size, field_name="corpus.chunker.size", error_type=ConfigurationError
        )
        overlap = require_non_negative_int(
            self.overlap,
            field_name="corpus.chunker.overlap",
            error_type=ConfigurationError,
        )
        if overlap >= size:
            raise ConfigurationError(
                "corpus.chunker.overlap must be smaller than corpus.chunker.size"
            )
        object.__setattr__(self, "size", size)
        object.__setattr__(self, "overlap", overlap)


@dataclass(frozen=True)
class ExperimentConfig:
    """Experiment identity and reproducibility settings."""

    name: str | None = None
    seed: int = 42
    workspace: Path | None = None
    cache_dir: Path | None = None

    def __post_init__(self) -> None:
        if self.name is not None:
            _non_empty(self.name, "experiment.name")
        require_non_negative_int(
            self.seed, field_name="experiment.seed", error_type=ConfigurationError
        )
        if self.workspace is not None:
            _path(self.workspace, "experiment.workspace")
        if self.cache_dir is not None:
            _path(self.cache_dir, "experiment.cache_dir")

    @property
    def effective_cache_dir(self) -> Path | None:
        """Return explicit cache_dir, falling back to workspace."""

        if self.cache_dir is not None:
            return self.cache_dir
        return self.workspace / "cache" if self.workspace is not None else None


@dataclass(frozen=True)
class CorpusConfig:
    """Corpus source, include filters, and chunking settings."""

    path: Path | None = None
    include: tuple[str, ...] = ()
    chunker: ChunkerConfig = field(default_factory=ChunkerConfig)

    def __post_init__(self) -> None:
        if self.path is not None:
            _path(self.path, "corpus.path")
        if isinstance(self.include, (str, bytes)) or not isinstance(
            self.include, Sequence
        ):
            raise ConfigurationError("corpus.include must be a sequence")
        if any(
            not isinstance(value, str) or not value.strip() for value in self.include
        ):
            raise ConfigurationError("corpus.include must contain non-empty strings")
        object.__setattr__(self, "include", tuple(self.include))
        if not isinstance(self.chunker, ChunkerConfig):
            raise ConfigurationError("corpus.chunker must be a ChunkerConfig")


@dataclass(frozen=True)
class DatasetConfig:
    """Evaluation dataset settings for native JSONL or a benchmark loader."""

    path: Path
    format: DatasetFormat = "native_jsonl"
    relevance_level: RelevanceLevel = "document"
    split: str | None = None

    def __post_init__(self) -> None:
        _path(self.path, "dataset.path")
        if self.format not in DATASET_FORMATS:
            raise ConfigurationError(
                f"dataset.format must be {dataset_format_choices()}"
            )
        if self.relevance_level not in ("document", "chunk"):
            raise ConfigurationError(
                "dataset.relevance_level must be 'document' or 'chunk'"
            )
        if self.format in BENCHMARK_FORMATS and self.relevance_level != "document":
            raise ConfigurationError(
                "dataset.relevance_level must be 'document' for benchmark formats"
            )
        if self.split is not None:
            if self.format not in SPLIT_FORMATS:
                raise ConfigurationError(
                    "dataset.split is only valid for the "
                    f"{split_format_choices()} formats"
                )
            _non_empty(self.split, "dataset.split")
            if not is_plain_file_name(self.split):
                raise ConfigurationError("dataset.split must be a plain file name")


@dataclass(frozen=True)
class KeywordRetrieverConfig:
    """Configuration for the deterministic keyword retriever."""

    name: str
    type: Literal["keyword"] = "keyword"

    def __post_init__(self) -> None:
        _non_empty(self.name, "retriever.name")
        if self.type != "keyword":
            raise ConfigurationError("retriever.type must be 'keyword'")


@dataclass(frozen=True)
class BM25RetrieverConfig:
    """Configuration for dependency-free BM25 retrieval."""

    name: str
    type: Literal["bm25"] = "bm25"
    tokenizer: Literal["default"] = "default"
    k1: float = 1.5
    b: float = 0.75

    def __post_init__(self) -> None:
        _non_empty(self.name, "retriever.name")
        if self.type != "bm25":
            raise ConfigurationError("retriever.type must be 'bm25'")
        if self.tokenizer != "default":
            raise ConfigurationError("retriever.tokenizer must be 'default'")
        k1 = _finite(self.k1, "retriever.k1")
        b = _finite(self.b, "retriever.b")
        if k1 <= 0.0:
            raise ConfigurationError("retriever.k1 must be greater than zero")
        if not 0.0 <= b <= 1.0:
            raise ConfigurationError("retriever.b must be between zero and one")
        object.__setattr__(self, "k1", k1)
        object.__setattr__(self, "b", b)


@dataclass(frozen=True)
class DenseRetrieverConfig:
    """Configuration for lazy optional exact dense retrieval."""

    name: str
    type: Literal["dense"] = "dense"
    model: str = "intfloat/multilingual-e5-small"
    model_revision: str | None = None
    normalize_embeddings: bool = True
    query_prompt: str = "query: "
    document_prompt: str = "passage: "
    batch_size: int = 32

    def __post_init__(self) -> None:
        _non_empty(self.name, "retriever.name")
        if self.type != "dense":
            raise ConfigurationError("retriever.type must be 'dense'")
        _non_empty(self.model, "retriever.model")
        if self.model_revision is not None:
            _non_empty(self.model_revision, "retriever.model_revision")
        if not isinstance(self.normalize_embeddings, bool):
            raise ConfigurationError("retriever.normalize_embeddings must be boolean")
        if not isinstance(self.query_prompt, str):
            raise ConfigurationError("retriever.query_prompt must be a string")
        if not isinstance(self.document_prompt, str):
            raise ConfigurationError("retriever.document_prompt must be a string")
        require_positive_int(
            self.batch_size,
            field_name="retriever.batch_size",
            error_type=ConfigurationError,
        )


@dataclass(frozen=True)
class HybridRetrieverConfig:
    """Configuration for reciprocal-rank fusion over named sources."""

    name: str
    type: Literal["hybrid"] = "hybrid"
    sources: tuple[str, ...] = ()
    fusion: Literal["rrf"] = "rrf"
    rrf_k: int = 60
    candidate_k: int = 100

    def __post_init__(self) -> None:
        _non_empty(self.name, "retriever.name")
        if self.type != "hybrid":
            raise ConfigurationError("retriever.type must be 'hybrid'")
        if self.fusion != "rrf":
            raise ConfigurationError("retriever.fusion must be 'rrf'")
        if isinstance(self.sources, (str, bytes)) or not isinstance(
            self.sources, Sequence
        ):
            raise ConfigurationError("retriever.sources must be a sequence")
        if len(self.sources) < 2:
            raise ConfigurationError(
                "retriever.sources must contain at least two names"
            )
        if any(
            not isinstance(value, str) or not value.strip() for value in self.sources
        ):
            raise ConfigurationError("retriever.sources must contain non-empty strings")
        if len(
            _unique_set(
                self.sources, "retriever.sources must contain non-empty strings"
            )
        ) != len(self.sources):
            raise ConfigurationError("retriever.sources must not contain duplicates")
        object.__setattr__(self, "sources", tuple(self.sources))
        require_positive_int(
            self.rrf_k, field_name="retriever.rrf_k", error_type=ConfigurationError
        )
        require_positive_int(
            self.candidate_k,
            field_name="retriever.candidate_k",
            error_type=ConfigurationError,
        )


RetrieverConfig: TypeAlias = (
    KeywordRetrieverConfig
    | BM25RetrieverConfig
    | DenseRetrieverConfig
    | HybridRetrieverConfig
)


@dataclass(frozen=True)
class EvaluationConfig:
    """Metric cutoffs and v0.1 execution controls."""

    top_k: tuple[int, ...] = (1, 3, 5, 10)
    metrics: tuple[str, ...] = SUPPORTED_METRICS
    repetitions: int = 1
    concurrency: int = 1

    def __post_init__(self) -> None:
        if isinstance(self.top_k, (str, bytes)) or not isinstance(self.top_k, Sequence):
            raise ConfigurationError("evaluation.top_k must be a sequence")
        if not self.top_k:
            raise ConfigurationError("evaluation.top_k must not be empty")
        if any(
            isinstance(k, bool) or not isinstance(k, int) or k <= 0 for k in self.top_k
        ):
            raise ConfigurationError("evaluation.top_k must contain positive integers")
        if len(
            _unique_set(self.top_k, "evaluation.top_k must contain positive integers")
        ) != len(self.top_k):
            raise ConfigurationError("evaluation.top_k must not contain duplicates")
        if isinstance(self.metrics, (str, bytes)) or not isinstance(
            self.metrics, Sequence
        ):
            raise ConfigurationError("evaluation.metrics must be a sequence")
        if any(
            not isinstance(metric, str) or not metric.strip() for metric in self.metrics
        ):
            raise ConfigurationError(
                "evaluation.metrics must contain non-empty strings"
            )
        metric_set = _unique_set(
            self.metrics, "evaluation.metrics must contain non-empty strings"
        )
        if len(metric_set) != len(self.metrics):
            raise ConfigurationError("evaluation.metrics must not contain duplicates")
        if metric_set not in ACCEPTED_METRIC_SETS:
            raise ConfigurationError(
                "evaluation.metrics must contain hit_rate, recall, precision, mrr, "
                "ndcg, ap, f1, r_precision, rbp, err, and dcg in v0.1"
            )
        if isinstance(self.repetitions, bool) or self.repetitions != 1:
            raise ConfigurationError("evaluation.repetitions must be 1 in v0.1")
        if isinstance(self.concurrency, bool) or self.concurrency != 1:
            raise ConfigurationError("evaluation.concurrency must be 1 in v0.1")
        object.__setattr__(self, "top_k", tuple(sorted(self.top_k)))
        object.__setattr__(self, "metrics", SUPPORTED_METRICS)


@dataclass(frozen=True)
class QualityGateConfig:
    """A validated but not-yet-executed quality gate."""

    retriever: str
    metric: str
    min_value: float | None = None
    max_value: float | None = None
    max_absolute_drop: float | None = None
    max_relative_drop: float | None = None

    def __post_init__(self) -> None:
        _non_empty(self.retriever, "quality_gates.retriever")
        _non_empty(self.metric, "quality_gates.metric")
        _quality_metric(self.metric)
        if all(
            value is None
            for value in (
                self.min_value,
                self.max_value,
                self.max_absolute_drop,
                self.max_relative_drop,
            )
        ):
            raise ConfigurationError(
                "quality_gates entries require at least one constraint"
            )
        if self.min_value is not None:
            object.__setattr__(
                self, "min_value", _finite(self.min_value, "quality_gates.min_value")
            )
        if self.max_value is not None:
            object.__setattr__(
                self, "max_value", _finite(self.max_value, "quality_gates.max_value")
            )
        for field_name in ("max_absolute_drop", "max_relative_drop"):
            value = getattr(self, field_name)
            if value is None:
                continue
            normalized = _finite(value, f"quality_gates.{field_name}")
            if normalized < 0.0:
                raise ConfigurationError(
                    f"quality_gates.{field_name} must be non-negative"
                )
            object.__setattr__(self, field_name, normalized)
        if (
            self.min_value is not None
            and self.max_value is not None
            and self.min_value > self.max_value
        ):
            raise ConfigurationError(
                "quality_gates.min_value must not exceed max_value"
            )


@dataclass(frozen=True)
class ReportConfig:
    """Report settings retained for future report execution."""

    output_dir: Path | None = None
    formats: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.output_dir is not None:
            _path(self.output_dir, "report.output_dir")
        if isinstance(self.formats, (str, bytes)) or not isinstance(
            self.formats, Sequence
        ):
            raise ConfigurationError("report.formats must be a sequence")
        if any(
            not isinstance(value, str) or not value.strip() for value in self.formats
        ):
            raise ConfigurationError("report.formats must contain non-empty strings")
        format_set = _unique_set(
            self.formats, "report.formats must contain non-empty strings"
        )
        if len(format_set) != len(self.formats):
            raise ConfigurationError("report.formats must not contain duplicates")
        unknown = sorted(format_set - set(SUPPORTED_REPORT_FORMATS))
        if unknown:
            raise ConfigurationError(
                f"report.formats contains unsupported values: {unknown!r}"
            )
        object.__setattr__(self, "formats", tuple(self.formats))


@dataclass(frozen=True)
class RetrievalConfig:
    """Complete schema-versioned Retrieval Lab configuration."""

    schema_version: Literal[1]
    corpus: CorpusConfig
    dataset: DatasetConfig
    retrievers: tuple[RetrieverConfig, ...]
    evaluation: EvaluationConfig
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    quality_gates: tuple[QualityGateConfig, ...] = ()
    report: ReportConfig = field(default_factory=ReportConfig)
    source_dir: Path | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if isinstance(self.schema_version, bool) or self.schema_version != 1:
            raise ConfigurationError("schema_version must be 1")
        if not isinstance(self.corpus, CorpusConfig):
            raise ConfigurationError("corpus must be a CorpusConfig")
        if not isinstance(self.dataset, DatasetConfig):
            raise ConfigurationError("dataset must be a DatasetConfig")
        if not isinstance(self.evaluation, EvaluationConfig):
            raise ConfigurationError("evaluation must be an EvaluationConfig")
        if not isinstance(self.experiment, ExperimentConfig):
            raise ConfigurationError("experiment must be an ExperimentConfig")
        if not isinstance(self.report, ReportConfig):
            raise ConfigurationError("report must be a ReportConfig")
        if isinstance(self.retrievers, (str, bytes)) or not isinstance(
            self.retrievers, Sequence
        ):
            raise ConfigurationError("retrievers must be a sequence")
        if not self.retrievers:
            raise ConfigurationError("retrievers must not be empty")
        if not all(
            isinstance(
                retriever,
                (
                    KeywordRetrieverConfig,
                    BM25RetrieverConfig,
                    DenseRetrieverConfig,
                    HybridRetrieverConfig,
                ),
            )
            for retriever in self.retrievers
        ):
            raise ConfigurationError("retrievers contains an invalid config")
        object.__setattr__(self, "retrievers", tuple(self.retrievers))
        names = [retriever.name for retriever in self.retrievers]
        name_set = _unique_set(names, "retriever.name must be a non-empty string")
        if len(name_set) != len(names):
            raise ConfigurationError("retrievers names must be unique")
        for retriever in self.retrievers:
            if retriever.name != retriever.type:
                raise ConfigurationError(
                    "built-in retriever names must equal their type in v0.1"
                )
        if isinstance(self.quality_gates, (str, bytes)) or not isinstance(
            self.quality_gates, Sequence
        ):
            raise ConfigurationError("quality_gates must be a sequence")
        if not all(isinstance(gate, QualityGateConfig) for gate in self.quality_gates):
            raise ConfigurationError("quality_gates contains an invalid config")
        object.__setattr__(self, "quality_gates", tuple(self.quality_gates))
        configured_names = name_set
        max_k = max(self.evaluation.top_k)
        for retriever in self.retrievers:
            if not isinstance(retriever, HybridRetrieverConfig):
                continue
            if retriever.candidate_k < max_k:
                raise ConfigurationError(
                    "hybrid candidate_k must be at least max(evaluation.top_k)"
                )
            if retriever.name in retriever.sources:
                raise ConfigurationError("hybrid retriever cannot reference itself")
            for source in retriever.sources:
                if source not in configured_names:
                    raise ConfigurationError(
                        f"hybrid retriever references unknown source {source!r}"
                    )
        for gate in self.quality_gates:
            try:
                gate_retriever_known = gate.retriever in configured_names
            except TypeError as exc:
                raise ConfigurationError(
                    "quality_gates.retriever must be a non-empty string"
                ) from exc
            if not gate_retriever_known:
                raise ConfigurationError(
                    f"quality gate references unknown retriever {gate.retriever!r}"
                )
            if gate.metric not in SUPPORTED_LATENCY_METRICS:
                _, raw_cutoff = gate.metric.split("@")
                cutoff = int(raw_cutoff)
                if cutoff not in self.evaluation.top_k:
                    raise ConfigurationError(
                        "quality gate cutoff must be present in evaluation.top_k"
                    )
        if self.dataset.format == "native_jsonl":
            if self.corpus.path is None:
                raise ConfigurationError(
                    "corpus.path is required for the 'native_jsonl' dataset format"
                )
        else:
            if self.corpus.path is not None:
                raise ConfigurationError(
                    "corpus.path must not be set for benchmark dataset formats; "
                    "the benchmark loader provides the corpus documents"
                )
            if self.corpus.include:
                raise ConfigurationError(
                    "corpus.include must be empty for benchmark dataset formats"
                )
        if self.source_dir is not None:
            _path(self.source_dir, "source_dir")

    @property
    def cache_dir(self) -> Path | None:
        """Return the configured cache path, if any."""

        return self.experiment.effective_cache_dir

    def _effective_split(self) -> str | None:
        return effective_split_for(self.dataset)

    def normalized_settings(self) -> dict[str, JSONValue]:
        """Return JSON-compatible settings with no absolute filesystem paths."""

        base = self.source_dir
        return {
            "corpus": {
                "chunker": {
                    "overlap": self.corpus.chunker.overlap,
                    "size": self.corpus.chunker.size,
                    "type": self.corpus.chunker.type,
                },
                "include": list(self.corpus.include),
                "path": (
                    _display_path(self.corpus.path, base)
                    if self.corpus.path is not None
                    else None
                ),
            },
            "dataset": {
                "format": self.dataset.format,
                "path": _display_path(self.dataset.path, base),
                "relevance_level": self.dataset.relevance_level,
                **(
                    {"split": split}
                    if (split := self._effective_split()) is not None
                    else {}
                ),
            },
            "evaluation": {
                "concurrency": self.evaluation.concurrency,
                "metrics": list(self.evaluation.metrics),
                "repetitions": self.evaluation.repetitions,
                "top_k": list(self.evaluation.top_k),
            },
            "experiment": {
                "cache_dir": (
                    _display_path(self.experiment.cache_dir, base)
                    if self.experiment.cache_dir is not None
                    else None
                ),
                "name": self.experiment.name,
                "seed": self.experiment.seed,
                "workspace": (
                    _display_path(self.experiment.workspace, base)
                    if self.experiment.workspace is not None
                    else None
                ),
            },
            "quality_gates": [
                {
                    "max_value": gate.max_value,
                    "max_absolute_drop": gate.max_absolute_drop,
                    "max_relative_drop": gate.max_relative_drop,
                    "metric": gate.metric,
                    "min_value": gate.min_value,
                    "retriever": gate.retriever,
                }
                for gate in self.quality_gates
            ],
            "report": {
                "formats": list(self.report.formats),
                "output_dir": (
                    _display_path(self.report.output_dir, base)
                    if self.report.output_dir is not None
                    else None
                ),
            },
            "retrievers": [_retriever_settings(item) for item in self.retrievers],
            "schema_version": self.schema_version,
        }

    def to_dict(self) -> dict[str, JSONValue]:
        """Alias for :meth:`normalized_settings` used by public callers."""

        return self.normalized_settings()


def _display_path(path: Path, base: Path | None) -> str:
    if base is not None:
        try:
            return path.relative_to(base).as_posix()
        except ValueError:
            pass
    if path.is_absolute() or PureWindowsPath(path.as_posix()).is_absolute():
        return f"<absolute>/{path.name}"
    return path.as_posix()


def _retriever_settings(value: RetrieverConfig) -> dict[str, JSONValue]:
    if isinstance(value, KeywordRetrieverConfig):
        return {"name": value.name, "type": value.type}
    if isinstance(value, BM25RetrieverConfig):
        return {
            "b": value.b,
            "k1": value.k1,
            "name": value.name,
            "tokenizer": value.tokenizer,
            "type": value.type,
        }
    if isinstance(value, DenseRetrieverConfig):
        return {
            "batch_size": value.batch_size,
            "document_prompt": value.document_prompt,
            "model": value.model,
            "model_revision": value.model_revision,
            "name": value.name,
            "normalize_embeddings": value.normalize_embeddings,
            "query_prompt": value.query_prompt,
            "type": value.type,
        }
    return {
        "candidate_k": value.candidate_k,
        "fusion": value.fusion,
        "name": value.name,
        "rrf_k": value.rrf_k,
        "sources": list(value.sources),
        "type": value.type,
    }


__all__ = [
    "ACCEPTED_METRIC_SETS",
    "LEGACY_METRICS",
    "LEGACY_METRIC_SETS",
    "SUPPORTED_LATENCY_METRICS",
    "SUPPORTED_METRICS",
    "SUPPORTED_REPORT_FORMATS",
    "BM25RetrieverConfig",
    "ChunkerConfig",
    "CorpusConfig",
    "DatasetConfig",
    "DenseRetrieverConfig",
    "EvaluationConfig",
    "ExperimentConfig",
    "HybridRetrieverConfig",
    "KeywordRetrieverConfig",
    "QualityGateConfig",
    "ReportConfig",
    "RetrievalConfig",
    "RetrieverConfig",
]
