from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from retrieval_lab import (
    BM25RetrieverConfig,
    ChunkerConfig,
    ConfigurationError,
    CorpusConfig,
    CorpusValidationError,
    DatasetConfig,
    DenseRetrieverConfig,
    EvaluationConfig,
    EvaluationDataset,
    EvaluationQuery,
    EvaluationRunner,
    ExperimentConfig,
    FixedSizeChunker,
    HybridRetrieverConfig,
    KeywordRetriever,
    KeywordRetrieverConfig,
    QualityGateConfig,
    ReportConfig,
    RetrievalConfig,
    load_config,
    load_documents,
)
from retrieval_lab._dataset_defaults import DEFAULT_SPLIT_BY_FORMAT

_CURRENT_METRICS_LINE = (
    "metrics: [hit_rate, recall, precision, mrr, ndcg, ap, f1, "
    "r_precision, rbp, err, dcg]"
)
_PRE_DCG_METRICS_LINE = (
    "metrics: [hit_rate, recall, precision, mrr, ndcg, ap, f1, r_precision, rbp, err]"
)
_PRE_ERR_METRICS_LINE = (
    "metrics: [hit_rate, recall, precision, mrr, ndcg, ap, f1, r_precision, rbp]"
)


def _write_fixture(tmp_path: Path, *, extra: str = "") -> Path:
    (tmp_path / "docs").mkdir(exist_ok=True)
    (tmp_path / "docs" / "a.txt").write_text("one relevant", encoding="utf-8")
    (tmp_path / "eval.jsonl").write_text(
        '{"query_id":"q1","query":"one","relevant":[{"id":"a.txt","relevance":1}]}\n',
        encoding="utf-8",
    )
    lines = [
        "schema_version: 1",
        "experiment:",
        "  seed: 42",
        "  cache_dir: cache",
        "corpus:",
        "  path: docs",
        '  include: ["**/*.txt"]',
        "  chunker:",
        "    type: recursive_characters",
        "    size: 32",
        "    overlap: 4",
        "dataset:",
        "  path: eval.jsonl",
        "  format: native_jsonl",
        "  relevance_level: document",
        "retrievers:",
        "  - name: keyword",
        "    type: keyword",
        "evaluation:",
        "  top_k: [1, 3]",
        f"  {_CURRENT_METRICS_LINE}",
        "  repetitions: 1",
        "  concurrency: 1",
        "quality_gates:",
        "  - retriever: keyword",
        "    metric: recall@1",
        "    min_value: 0.5",
        "report:",
        "  output_dir: reports",
        "  formats: [json, csv, html]",
    ]
    config = tmp_path / "experiment.yaml"
    config.write_text("\n".join(lines) + "\n" + extra, encoding="utf-8")
    return config


def test_load_config_and_yaml_runner_are_deterministic(tmp_path: Path) -> None:
    config_path = _write_fixture(tmp_path)
    config = load_config(config_path)

    assert isinstance(config, RetrievalConfig)
    assert config.corpus.path == (tmp_path / "docs").resolve()
    assert config.dataset.path == (tmp_path / "eval.jsonl").resolve()
    assert config.normalized_settings()["corpus"] == {
        "chunker": {"overlap": 4, "size": 32, "type": "recursive_characters"},
        "include": ["**/*.txt"],
        "path": "docs",
    }
    result = EvaluationRunner.from_config(config_path).run()
    typed_result = EvaluationRunner.from_config(config).run()
    direct = EvaluationRunner(
        documents=load_documents(tmp_path / "docs"),
        dataset=EvaluationDataset.from_jsonl(tmp_path / "eval.jsonl"),
        retrievers=[KeywordRetriever()],
        top_k=[1, 3],
        chunker=FixedSizeChunker(size=32, overlap=4),
        seed=42,
    ).run()
    assert typed_result.run_id == result.run_id
    assert "excluded_query_ids" not in result.manifest
    assert result.run_id != direct.run_id
    assert result.manifest["quality_gate_policy_hash"]
    assert typed_result.metrics == result.metrics
    assert result.metrics == direct.metrics
    assert result.manifest["config"]["experiment"]["cache_dir"] == "cache"  # type: ignore[index]
    assert str(tmp_path) not in result.to_json()


def test_config_pipeline_loads_dataset_saved_with_save_jsonl(
    tmp_path: Path,
) -> None:
    config_path = _write_fixture(tmp_path)
    dataset = EvaluationDataset(
        [EvaluationQuery("q1", "one", relevant_document_ids=frozenset({"a.txt"}))]
    )
    dataset.save_jsonl(tmp_path / "eval.jsonl")

    assert load_config(config_path).dataset.format == "native_jsonl"
    result = EvaluationRunner.from_config(config_path).run()
    direct = EvaluationRunner.from_config(load_config(config_path)).run()

    assert result.metrics == direct.metrics
    assert result.metrics["keyword"].recall_at(1) == 1.0


def test_load_config_treats_null_include_as_omitted(tmp_path: Path) -> None:
    path = _write_fixture(tmp_path)
    text = path.read_text(encoding="utf-8")
    path.write_text(
        text.replace('  include: ["**/*.txt"]', "  include:"), encoding="utf-8"
    )
    config = load_config(path)
    assert config.corpus.include == ()
    assert config.normalized_settings()["corpus"]["include"] == []  # type: ignore[index]

    path.write_text(text.replace('  include: ["**/*.txt"]\n', ""), encoding="utf-8")
    assert load_config(path).corpus == config.corpus


def test_runner_config_include_no_match_reports_actionable_error(
    tmp_path: Path,
) -> None:
    path = _write_fixture(tmp_path)
    path.write_text(
        path.read_text(encoding="utf-8").replace(
            'include: ["**/*.txt"]', 'include: ["**/*.md"]'
        ),
        encoding="utf-8",
    )

    with pytest.raises(CorpusValidationError, match="include matched no documents"):
        EvaluationRunner.from_config(path)


@pytest.mark.parametrize(
    ("extra", "expected"),
    [
        ("unknown: true\n", "config.unknown"),
        ("schema_version: 2\n", "schema_version"),
        ("corpus:\n  typo: true\n", "corpus.typo"),
    ],
)
def test_config_rejects_schema_and_unknown_fields(
    tmp_path: Path, extra: str, expected: str
) -> None:
    path = _write_fixture(tmp_path)
    if extra.startswith("schema_version"):
        path.write_text(
            path.read_text(encoding="utf-8").replace(
                "schema_version: 1", "schema_version: 2"
            ),
            encoding="utf-8",
        )
    elif extra.startswith("corpus"):
        path.write_text(
            path.read_text(encoding="utf-8").replace(
                "  path: docs", "  path: docs\n  typo: true"
            ),
            encoding="utf-8",
        )
    else:
        path.write_text(path.read_text(encoding="utf-8") + extra, encoding="utf-8")
    with pytest.raises(ConfigurationError, match=expected):
        load_config(path)


def test_load_config_rejects_unusable_corpus_path(tmp_path: Path) -> None:
    path = _write_fixture(tmp_path)
    path.write_text(
        path.read_text(encoding="utf-8").replace("path: docs", 'path: "bad\\0path"'),
        encoding="utf-8",
    )
    with pytest.raises(
        ConfigurationError, match=r"corpus\.path: must be a usable path"
    ):
        load_config(path)

    path = _write_fixture(tmp_path)
    path.write_text(
        path.read_text(encoding="utf-8").replace("path: docs", 'path: "/bad\\0path"'),
        encoding="utf-8",
    )
    with pytest.raises(
        ConfigurationError, match=r"corpus\.path: must be a usable path"
    ):
        load_config(path)


def test_load_config_rejects_unresolvable_corpus_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _write_fixture(tmp_path)
    corpus_dir = tmp_path / "docs"
    original_resolve = Path.resolve

    def failing_resolve(self: Path, strict: bool = False) -> Path:
        if self == corpus_dir:
            raise OSError("cannot resolve corpus path")
        return original_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", failing_resolve)
    with pytest.raises(
        ConfigurationError, match=r"corpus\.path: must be a usable path"
    ):
        load_config(path)


def test_config_rejects_tags_and_does_not_expand_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _write_fixture(tmp_path)
    path.write_text(
        path.read_text(encoding="utf-8").replace(
            "path: docs", "path: !!python/object/apply:os.system ['x']"
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="invalid YAML"):
        load_config(path)

    path = _write_fixture(tmp_path)
    monkeypatch.setenv("CORPUS_DIR", str(tmp_path / "docs"))
    text = path.read_text(encoding="utf-8").replace("path: docs", "path: ${CORPUS_DIR}")
    path.write_text(text, encoding="utf-8")
    loaded = load_config(path)
    assert loaded.corpus.path.name == "${CORPUS_DIR}"
    assert loaded.corpus.path != tmp_path / "docs"


def test_config_reports_independent_retriever_errors(tmp_path: Path) -> None:
    path = _write_fixture(tmp_path)
    text = path.read_text(encoding="utf-8")
    start = text.index("retrievers:\n")
    end = text.index("evaluation:\n")
    replacement = (
        "retrievers:\n"
        "  - name: bm25\n"
        "    type: bm25\n"
        "    b: 2\n"
        "  - name: keyword\n"
        "    type: keyword\n"
        "  - name: hybrid\n"
        "    type: hybrid\n"
        "    sources: [bm25, bm25, keyword]\n"
        "    candidate_k: 1\n"
    )
    path.write_text(text[:start] + replacement + text[end:], encoding="utf-8")
    with pytest.raises(ConfigurationError) as captured:
        load_config(path)
    message = str(captured.value)
    assert "retrievers[0].b" in message
    assert "retrievers[2].candidate_k" in message
    assert "retrievers[2].sources" in message


def test_config_rejects_an_unknown_builtin_retriever_type(tmp_path: Path) -> None:
    path = _write_fixture(tmp_path)
    text = path.read_text(encoding="utf-8")
    path.write_text(
        text.replace(
            "  - name: keyword\n    type: keyword",
            "  - name: vector-magic\n    type: vector-magic",
        ),
        encoding="utf-8",
    )

    with pytest.raises(ConfigurationError) as captured:
        load_config(path)
    message = str(captured.value)
    assert "unsupported built-in type 'vector-magic'" in message
    assert "Hint: use keyword, bm25, dense, or hybrid" in message


def test_config_supports_windows_relative_path_spelling(tmp_path: Path) -> None:
    path = _write_fixture(tmp_path)
    text = path.read_text(encoding="utf-8").replace("path: docs", "path: docs\\docs")
    path.write_text(text, encoding="utf-8")
    loaded = load_config(path)
    assert loaded.corpus.path == (tmp_path / "docs" / "docs").resolve()


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        ("size: 32", "size: 0", "corpus.chunker.size"),
        ("top_k: [1, 3]", "top_k: [0]", r"evaluation.top_k\[0\]"),
        ("seed: 42", "seed: -1", "experiment.seed"),
        ("type: keyword", "type: keyword\n    batch_size: 2", "batch_size"),
        ("formats: [json, csv, html]", "formats: [xml]", "report.formats"),
        (
            _CURRENT_METRICS_LINE,
            "metrics: [recall]",
            "evaluation.metrics",
        ),
    ],
)
def test_config_rejects_invalid_boundaries_and_type_specific_fields(
    tmp_path: Path, old: str, new: str, expected: str
) -> None:
    path = _write_fixture(tmp_path)
    path.write_text(
        path.read_text(encoding="utf-8").replace(old, new),
        encoding="utf-8",
    )

    with pytest.raises(ConfigurationError, match=expected):
        load_config(path)


def test_config_rejects_duplicate_yaml_keys(tmp_path: Path) -> None:
    path = _write_fixture(tmp_path)
    path.write_text(
        path.read_text(encoding="utf-8") + "schema_version: 1\n",
        encoding="utf-8",
    )

    with pytest.raises(ConfigurationError, match="duplicate key 'schema_version'"):
        load_config(path)


def test_typed_config_applies_workspace_cache_and_cross_validation(
    tmp_path: Path,
) -> None:
    corpus = CorpusConfig(path=tmp_path / "docs", chunker=ChunkerConfig())
    dataset = DatasetConfig(path=tmp_path / "eval.jsonl")
    evaluation = EvaluationConfig(top_k=(1, 3))
    config = RetrievalConfig(
        schema_version=1,
        corpus=corpus,
        dataset=dataset,
        retrievers=(KeywordRetrieverConfig(name="keyword"),),
        evaluation=evaluation,
        experiment=ExperimentConfig(workspace=tmp_path / ".retrieval-lab"),
        report=ReportConfig(formats=("json",)),
        source_dir=tmp_path,
    )

    assert config.cache_dir == tmp_path / ".retrieval-lab" / "cache"
    assert config.normalized_settings()["experiment"] == {
        "cache_dir": None,
        "name": None,
        "seed": 42,
        "workspace": ".retrieval-lab",
    }

    with pytest.raises(ConfigurationError, match="candidate_k"):
        RetrievalConfig(
            schema_version=1,
            corpus=corpus,
            dataset=dataset,
            retrievers=(
                KeywordRetrieverConfig(name="keyword"),
                BM25RetrieverConfig(name="bm25"),
                HybridRetrieverConfig(
                    name="hybrid", sources=("keyword", "bm25"), candidate_k=1
                ),
            ),
            evaluation=EvaluationConfig(top_k=(3,)),
        )


def test_hybrid_sources_may_follow_hybrid_in_yaml(tmp_path: Path) -> None:
    path = _write_fixture(tmp_path)
    text = path.read_text(encoding="utf-8")
    start = text.index("retrievers:\n")
    end = text.index("evaluation:\n")
    replacement = (
        "retrievers:\n"
        "  - name: hybrid\n"
        "    type: hybrid\n"
        "    sources: [keyword, bm25]\n"
        "    candidate_k: 3\n"
        "  - name: keyword\n"
        "    type: keyword\n"
        "  - name: bm25\n"
        "    type: bm25\n"
    )
    path.write_text(text[:start] + replacement + text[end:], encoding="utf-8")

    result = EvaluationRunner.from_config(path).run()

    assert set(result.metrics) == {"hybrid", "keyword", "bm25"}


def test_dense_config_is_lazy_about_optional_dependency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _write_fixture(tmp_path)
    text = path.read_text(encoding="utf-8")
    start = text.index("retrievers:\n")
    end = text.index("evaluation:\n")
    dense = "retrievers:\n  - name: dense\n    type: dense\n"
    updated = (text[:start] + dense + text[end:]).replace(
        "retriever: keyword", "retriever: dense"
    )
    path.write_text(updated, encoding="utf-8")

    def unexpected_import(name: str) -> object:
        raise AssertionError(f"unexpected optional import: {name}")

    monkeypatch.setattr(
        "retrieval_lab.retrievers.dense.import_module", unexpected_import
    )

    runner = EvaluationRunner.from_config(path)

    assert isinstance(runner, EvaluationRunner)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: EvaluationConfig(metrics=("recall",)),
        lambda: EvaluationConfig(repetitions=True),
        lambda: ReportConfig(formats=("xml",)),
    ],
)
def test_typed_config_models_reject_unsupported_values(
    factory: Callable[[], object],
) -> None:
    with pytest.raises(ConfigurationError):
        factory()


@pytest.mark.parametrize(
    ("factory", "expected"),
    [
        (lambda: ChunkerConfig(type="other"), "chunker.type"),  # type: ignore[arg-type]
        (lambda: ChunkerConfig(size=0), "chunker.size"),
        (lambda: ChunkerConfig(size=2, overlap=2), "chunker.overlap"),
        (lambda: ExperimentConfig(name=" "), "experiment.name"),
        (lambda: ExperimentConfig(seed=True), "experiment.seed"),
        (lambda: ExperimentConfig(workspace="cache"), "workspace"),  # type: ignore[arg-type]
        (lambda: CorpusConfig(path=Path("docs"), include="*.md"), "include"),  # type: ignore[arg-type]
        (lambda: CorpusConfig(path=Path("docs"), include=("",)), "include"),
        (lambda: CorpusConfig(path=Path("docs"), chunker=object()), "chunker"),  # type: ignore[arg-type]
        (lambda: DatasetConfig(path=Path("data"), format="csv"), "format"),  # type: ignore[arg-type]
        (
            lambda: DatasetConfig(path=Path("data"), relevance_level="other"),  # type: ignore[arg-type]
            "relevance_level",
        ),
        (lambda: KeywordRetrieverConfig(name=""), "retriever.name"),
        (
            lambda: KeywordRetrieverConfig(name="keyword", type="bm25"),  # type: ignore[arg-type]
            "retriever.type",
        ),
        (lambda: BM25RetrieverConfig(name="bm25", tokenizer="unicode"), "tokenizer"),  # type: ignore[arg-type]
        (lambda: BM25RetrieverConfig(name="bm25", k1=True), "finite"),
        (lambda: BM25RetrieverConfig(name="bm25", k1=float("nan")), "finite"),
        (lambda: BM25RetrieverConfig(name="bm25", k1=0), "retriever.k1"),
        (lambda: BM25RetrieverConfig(name="bm25", b=2), "retriever.b"),
        (lambda: DenseRetrieverConfig(name="dense", model=""), "retriever.model"),
        (
            lambda: DenseRetrieverConfig(name="dense", model_revision=""),
            "model_revision",
        ),
        (
            lambda: DenseRetrieverConfig(name="dense", normalize_embeddings=1),  # type: ignore[arg-type]
            "normalize_embeddings",
        ),
        (lambda: DenseRetrieverConfig(name="dense", batch_size=0), "batch_size"),
        (
            lambda: DenseRetrieverConfig(name="dense", query_prompt=1),  # type: ignore[arg-type]
            "query_prompt",
        ),
        (
            lambda: DenseRetrieverConfig(name="dense", document_prompt=1),  # type: ignore[arg-type]
            "document_prompt",
        ),
        (
            lambda: HybridRetrieverConfig(name="hybrid", sources="bm25"),  # type: ignore[arg-type]
            "sources",
        ),
        (
            lambda: HybridRetrieverConfig(name="hybrid", sources=("bm25",)),
            "at least two",
        ),
        (
            lambda: HybridRetrieverConfig(name="hybrid", sources=("bm25", "bm25")),
            "duplicates",
        ),
        (
            lambda: HybridRetrieverConfig(
                name="hybrid",
                sources=("bm25", "dense"),
                fusion="sum",  # type: ignore[arg-type]
            ),
            "fusion",
        ),
        (
            lambda: HybridRetrieverConfig(
                name="hybrid", sources=("bm25", "dense"), rrf_k=0
            ),
            "rrf_k",
        ),
        (
            lambda: HybridRetrieverConfig(
                name="hybrid", sources=("bm25", "dense"), candidate_k=0
            ),
            "candidate_k",
        ),
        (lambda: EvaluationConfig(top_k=()), "top_k"),
        (lambda: EvaluationConfig(top_k=(1, 1)), "duplicates"),
        (lambda: EvaluationConfig(metrics="recall"), "metrics"),  # type: ignore[arg-type]
        (lambda: EvaluationConfig(concurrency=2), "concurrency"),
        (
            lambda: QualityGateConfig(retriever="keyword", metric="recall@1"),
            "require",
        ),
        (
            lambda: QualityGateConfig(retriever="", metric="recall@1", min_value=0.5),
            "retriever",
        ),
        (
            lambda: QualityGateConfig(retriever="keyword", metric="", min_value=0.5),
            "metric",
        ),
        (
            lambda: QualityGateConfig(
                retriever="keyword", metric="recall@1", max_value=float("inf")
            ),
            "finite",
        ),
        (
            lambda: QualityGateConfig(
                retriever="keyword", metric="recall@1", max_absolute_drop=-0.1
            ),
            "non-negative",
        ),
        (
            lambda: QualityGateConfig(
                retriever="keyword",
                metric="recall@1",
                min_value=0.8,
                max_value=0.2,
            ),
            "exceed",
        ),
        (
            lambda: QualityGateConfig(
                retriever="keyword", metric="unsupported@1", min_value=0.5
            ),
            "supported",
        ),
        (lambda: ReportConfig(output_dir="reports"), "output_dir"),  # type: ignore[arg-type]
        (lambda: ReportConfig(formats="json"), "formats"),  # type: ignore[arg-type]
        (lambda: ReportConfig(formats=("json", "json")), "duplicates"),
    ],
)
def test_typed_config_model_validation_branches(
    factory: Callable[[], object], expected: str
) -> None:
    with pytest.raises(ConfigurationError, match=expected):
        factory()


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        ("experiment:\n  seed: 42", "experiment: []", "experiment"),
        ("seed: 42", "seed: true", "experiment.seed"),
        ("path: docs", "path: [docs]", "corpus.path"),
        ('include: ["**/*.txt"]', "include: '*.txt'", "corpus.include"),
        ("type: recursive_characters", "type: words", "chunker.type"),
        ("overlap: 4", "overlap: 32", "chunker.overlap"),
        ("format: native_jsonl", "format: csv", "dataset.format"),
        ("relevance_level: document", "relevance_level: other", "relevance_level"),
        ("top_k: [1, 3]", "top_k: one", "evaluation.top_k"),
        ("top_k: [1, 3]", "top_k: [1, true]", r"top_k\[1\]"),
        ("top_k: [1, 3]", "top_k: [1, 1]", "duplicates"),
        ("repetitions: 1", "repetitions: 2", "repetitions"),
        ("concurrency: 1", "concurrency: 0", "concurrency"),
        ("formats: [json, csv, html]", "formats: json", "report.formats"),
        ("formats: [json, csv, html]", "formats: [json, json]", "duplicates"),
        ("min_value: 0.5", "unknown_threshold: 0.5", "unknown_threshold"),
    ],
)
def test_yaml_loader_validation_branches(
    tmp_path: Path, old: str, new: str, expected: str
) -> None:
    path = _write_fixture(tmp_path)
    original = path.read_text(encoding="utf-8")
    assert old in original
    path.write_text(original.replace(old, new), encoding="utf-8")

    with pytest.raises(ConfigurationError, match=expected):
        load_config(path)


def test_quality_gate_drop_fields_are_normalized_and_unknown_fields_rejected(
    tmp_path: Path,
) -> None:
    path = _write_fixture(tmp_path)
    text = path.read_text(encoding="utf-8").replace(
        "    min_value: 0.5\n",
        "    min_value: 0.5\n    max_absolute_drop: 0.1\n    max_relative_drop: 0.2\n",
    )
    path.write_text(text, encoding="utf-8")
    config = load_config(path)
    gate = config.quality_gates[0]
    assert gate.max_absolute_drop == 0.1
    assert gate.max_relative_drop == 0.2
    assert config.normalized_settings()["quality_gates"][0] == {
        "max_absolute_drop": 0.1,
        "max_relative_drop": 0.2,
        "max_value": None,
        "metric": "recall@1",
        "min_value": 0.5,
        "retriever": "keyword",
    }
    path.write_text(
        text.replace("max_relative_drop: 0.2", "typo: 0.2"), encoding="utf-8"
    )
    with pytest.raises(ConfigurationError, match=r"quality_gates\[0\]\.typo"):
        load_config(path)


def test_hybrid_sources_are_normalized_to_an_immutable_tuple() -> None:
    sources = ["bm25", "dense"]

    config = HybridRetrieverConfig(
        name="hybrid",
        sources=sources,  # type: ignore[arg-type]
    )
    sources.append("keyword")

    assert config.sources == ("bm25", "dense")


def test_quality_gate_wraps_oversized_numeric_values() -> None:
    with pytest.raises(ConfigurationError, match="cutoff"):
        QualityGateConfig(
            retriever="bm25",
            metric="recall@" + "9" * 5000,
            min_value=0.5,
        )
    with pytest.raises(ConfigurationError, match="finite"):
        QualityGateConfig(
            retriever="bm25",
            metric="recall@1",
            min_value=10**10000,
        )


def test_config_rejects_unreadable_and_non_mapping_inputs(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="cannot read"):
        load_config(tmp_path / "missing.yaml")

    path = tmp_path / "list.yaml"
    path.write_text("- not\n- a\n- mapping\n", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="config"):
        load_config(path)


def test_config_rejects_invalid_utf8_as_configuration_error(tmp_path: Path) -> None:
    path = tmp_path / "invalid.yaml"
    path.write_bytes(b"schema_version: 1\n\xff")

    with pytest.raises(ConfigurationError, match="cannot read configuration"):
        load_config(path)


def test_config_rejects_huge_yaml_numeric_conversion(tmp_path: Path) -> None:
    path = _write_fixture(tmp_path)
    text = path.read_text(encoding="utf-8")
    text = text.replace(
        "  - name: keyword\n    type: keyword",
        "  - name: bm25\n    type: bm25\n    k1: " + "9" * 4000,
    ).replace("retriever: keyword", "retriever: bm25")
    path.write_text(text, encoding="utf-8")

    with pytest.raises(ConfigurationError, match=r"invalid YAML|retrievers\[0\]\.k1"):
        load_config(path)


@pytest.mark.parametrize(
    "content",
    [
        "[unhashable]: value\n",
        "schema_version: 1\nexperiment:\n  1: value\n",
        "schema_version: 1\nexperiment:\n  1: value\n  text: value\n",
    ],
)
def test_config_rejects_unhashable_and_non_string_yaml_mapping_keys(
    tmp_path: Path, content: str
) -> None:
    path = tmp_path / "invalid.yaml"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(ConfigurationError, match=r"invalid YAML|field names"):
        load_config(path)


def test_retrieval_config_rejects_invalid_nested_contracts(tmp_path: Path) -> None:
    corpus = CorpusConfig(path=tmp_path / "docs")
    dataset = DatasetConfig(path=tmp_path / "eval.jsonl")
    evaluation = EvaluationConfig(top_k=(1,))
    keyword = KeywordRetrieverConfig(name="keyword")
    base: dict[str, object] = {
        "schema_version": 1,
        "corpus": corpus,
        "dataset": dataset,
        "retrievers": (keyword,),
        "evaluation": evaluation,
    }
    cases: list[tuple[dict[str, object], str]] = [
        ({"schema_version": True}, "schema_version"),
        ({"corpus": object()}, "corpus"),
        ({"dataset": object()}, "dataset"),
        ({"evaluation": object()}, "evaluation"),
        ({"experiment": object()}, "experiment"),
        ({"report": object()}, "report"),
        ({"retrievers": "keyword"}, "retrievers"),
        ({"retrievers": ()}, "must not be empty"),
        ({"retrievers": (object(),)}, "invalid config"),
        ({"retrievers": (keyword, keyword)}, "unique"),
        (
            {"retrievers": (KeywordRetrieverConfig(name="custom"),)},
            "names must equal",
        ),
        ({"quality_gates": "gate"}, "quality_gates"),
        ({"quality_gates": (object(),)}, "invalid config"),
        ({"source_dir": "relative"}, "source_dir"),
        (
            {
                "retrievers": (
                    keyword,
                    HybridRetrieverConfig(name="hybrid", sources=("hybrid", "keyword")),
                )
            },
            "itself",
        ),
        (
            {
                "retrievers": (
                    keyword,
                    HybridRetrieverConfig(name="hybrid", sources=("keyword", "dense")),
                )
            },
            "unknown source",
        ),
        (
            {
                "quality_gates": (
                    QualityGateConfig(
                        retriever="bm25", metric="recall@1", min_value=0.5
                    ),
                )
            },
            "unknown retriever",
        ),
    ]

    for overrides, expected in cases:
        values = {**base, **overrides}
        with pytest.raises(ConfigurationError, match=expected):
            RetrievalConfig(**values)  # type: ignore[arg-type]


def _replace_block(
    tmp_path: Path, start_marker: str, end_marker: str, replacement: str
) -> Path:
    path = _write_fixture(tmp_path)
    text = path.read_text(encoding="utf-8")
    start = text.index(start_marker)
    end = text.index(end_marker)
    path.write_text(text[:start] + replacement + text[end:], encoding="utf-8")
    return path


def _replace_retrievers(tmp_path: Path, replacement: str) -> Path:
    return _replace_block(tmp_path, "retrievers:\n", "evaluation:\n", replacement)


def test_load_config_rejects_invalid_path_type() -> None:
    with pytest.raises(ConfigurationError, match="config path must be a valid path"):
        load_config(None)  # type: ignore[arg-type]


def test_load_config_resolves_relative_path_from_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _write_fixture(tmp_path)
    monkeypatch.chdir(tmp_path)

    loaded = load_config(Path(path.name))

    assert loaded.source_dir == tmp_path.resolve()
    assert loaded.corpus.path == (tmp_path / "docs").resolve()


def test_load_config_keeps_absolute_corpus_path(tmp_path: Path) -> None:
    path = _write_fixture(tmp_path)
    absolute = str(tmp_path / "docs")
    path.write_text(
        path.read_text(encoding="utf-8").replace("path: docs", f"path: {absolute}"),
        encoding="utf-8",
    )

    loaded = load_config(path)

    assert loaded.corpus.path == (tmp_path / "docs").resolve()


def test_config_rejects_cache_dir_defined_twice(tmp_path: Path) -> None:
    path = _write_fixture(tmp_path, extra="cache_dir: root-cache\n")

    with pytest.raises(ConfigurationError, match=r"duplicates experiment\.cache_dir"):
        load_config(path)


def test_config_root_cache_dir_fills_experiment_cache_dir(tmp_path: Path) -> None:
    path = _write_fixture(tmp_path, extra="cache_dir: root-cache\n")
    text = path.read_text(encoding="utf-8").replace("  cache_dir: cache\n", "")
    assert "cache_dir: cache" not in text
    path.write_text(text, encoding="utf-8")

    loaded = load_config(path)

    assert loaded.experiment.cache_dir == (tmp_path / "root-cache").resolve()


def test_config_rejects_quality_gate_for_unknown_retriever(tmp_path: Path) -> None:
    path = _write_fixture(tmp_path)
    path.write_text(
        path.read_text(encoding="utf-8").replace(
            "- retriever: keyword", "- retriever: missing"
        ),
        encoding="utf-8",
    )

    with pytest.raises(ConfigurationError, match="unknown retriever 'missing'"):
        load_config(path)


@pytest.mark.parametrize(
    ("metrics", "expected", "unexpected"),
    [
        ("ndcg", "must be a list of strings", None),
        (
            "[hit_rate, recall, precision, mrr, ndcg, ap, f1, r_precision, bogus]",
            "unsupported metric 'bogus'",
            None,
        ),
        (
            "[hit_rate, hit_rate, recall, precision, mrr, ndcg, ap, f1]",
            "must not contain duplicates",
            "must contain all eleven",
        ),
    ],
)
def test_config_rejects_invalid_metrics(
    tmp_path: Path, metrics: str, expected: str, unexpected: str | None
) -> None:
    path = _write_fixture(tmp_path)
    path.write_text(
        path.read_text(encoding="utf-8").replace(
            _CURRENT_METRICS_LINE,
            f"metrics: {metrics}",
        ),
        encoding="utf-8",
    )

    with pytest.raises(ConfigurationError) as captured:
        load_config(path)

    message = str(captured.value)
    assert expected in message
    if unexpected is not None:
        assert unexpected not in message


def test_config_accepts_legacy_six_metric_list(tmp_path: Path) -> None:
    path = _write_fixture(tmp_path)
    path.write_text(
        path.read_text(encoding="utf-8").replace(
            _CURRENT_METRICS_LINE,
            "metrics: [hit_rate, recall, precision, mrr, ndcg, ap]",
        ),
        encoding="utf-8",
    )

    config = load_config(path)

    assert "f1" in config.evaluation.metrics
    assert "r_precision" in config.evaluation.metrics
    assert "rbp" in config.evaluation.metrics
    assert "err" in config.evaluation.metrics
    assert "dcg" in config.evaluation.metrics
    assert len(config.evaluation.metrics) == 11


def test_evaluation_config_accepts_legacy_six_metric_list() -> None:
    config = EvaluationConfig(
        metrics=("hit_rate", "recall", "precision", "mrr", "ndcg", "ap")
    )

    assert "f1" in config.metrics
    assert "r_precision" in config.metrics
    assert "rbp" in config.metrics
    assert "err" in config.metrics
    assert "dcg" in config.metrics
    assert len(config.metrics) == 11


def test_config_accepts_legacy_seven_metric_list(tmp_path: Path) -> None:
    path = _write_fixture(tmp_path)
    path.write_text(
        path.read_text(encoding="utf-8").replace(
            _CURRENT_METRICS_LINE,
            "metrics: [hit_rate, recall, precision, mrr, ndcg, ap, f1]",
        ),
        encoding="utf-8",
    )

    config = load_config(path)

    assert "r_precision" in config.evaluation.metrics
    assert "rbp" in config.evaluation.metrics
    assert "err" in config.evaluation.metrics
    assert "dcg" in config.evaluation.metrics
    assert len(config.evaluation.metrics) == 11


def test_evaluation_config_accepts_legacy_seven_metric_list() -> None:
    config = EvaluationConfig(
        metrics=("hit_rate", "recall", "precision", "mrr", "ndcg", "ap", "f1")
    )

    assert "r_precision" in config.metrics
    assert "rbp" in config.metrics
    assert "err" in config.metrics
    assert "dcg" in config.metrics
    assert len(config.metrics) == 11


def test_config_accepts_legacy_eight_metric_list(tmp_path: Path) -> None:
    path = _write_fixture(tmp_path)
    path.write_text(
        path.read_text(encoding="utf-8").replace(
            _CURRENT_METRICS_LINE,
            "metrics: [hit_rate, recall, precision, mrr, ndcg, ap, f1, r_precision]",
        ),
        encoding="utf-8",
    )

    config = load_config(path)

    assert "rbp" in config.evaluation.metrics
    assert "err" in config.evaluation.metrics
    assert "dcg" in config.evaluation.metrics
    assert len(config.evaluation.metrics) == 11


def test_evaluation_config_accepts_legacy_eight_metric_list() -> None:
    config = EvaluationConfig(
        metrics=(
            "hit_rate",
            "recall",
            "precision",
            "mrr",
            "ndcg",
            "ap",
            "f1",
            "r_precision",
        )
    )

    assert "rbp" in config.metrics
    assert "err" in config.metrics
    assert "dcg" in config.metrics
    assert len(config.metrics) == 11


def test_config_accepts_legacy_nine_metric_list(tmp_path: Path) -> None:
    path = _write_fixture(tmp_path)
    path.write_text(
        path.read_text(encoding="utf-8").replace(
            _CURRENT_METRICS_LINE,
            _PRE_ERR_METRICS_LINE,
        ),
        encoding="utf-8",
    )

    config = load_config(path)

    assert "err" in config.evaluation.metrics
    assert "dcg" in config.evaluation.metrics
    assert len(config.evaluation.metrics) == 11


def test_evaluation_config_accepts_legacy_nine_metric_list() -> None:
    config = EvaluationConfig(
        metrics=(
            "hit_rate",
            "recall",
            "precision",
            "mrr",
            "ndcg",
            "ap",
            "f1",
            "r_precision",
            "rbp",
        )
    )

    assert "err" in config.metrics
    assert "dcg" in config.metrics
    assert len(config.metrics) == 11


def test_config_accepts_legacy_ten_metric_list(tmp_path: Path) -> None:
    path = _write_fixture(tmp_path)
    path.write_text(
        path.read_text(encoding="utf-8").replace(
            _CURRENT_METRICS_LINE,
            _PRE_DCG_METRICS_LINE,
        ),
        encoding="utf-8",
    )

    config = load_config(path)

    assert "dcg" in config.evaluation.metrics
    assert len(config.evaluation.metrics) == 11


def test_evaluation_config_accepts_legacy_ten_metric_list() -> None:
    config = EvaluationConfig(
        metrics=(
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
        )
    )

    assert "dcg" in config.metrics
    assert len(config.metrics) == 11


def test_config_rejects_retriever_name_that_differs_from_type(
    tmp_path: Path,
) -> None:
    path = _replace_retrievers(
        tmp_path,
        "retrievers:\n  - name: other\n    type: keyword\n",
    )

    with pytest.raises(ConfigurationError, match="must equal type 'keyword'"):
        load_config(path)


def test_config_rejects_duplicate_retriever_names(tmp_path: Path) -> None:
    path = _replace_retrievers(
        tmp_path,
        "retrievers:\n"
        "  - name: keyword\n"
        "    type: keyword\n"
        "  - name: keyword\n"
        "    type: keyword\n",
    )

    with pytest.raises(ConfigurationError, match="duplicate retriever name 'keyword'"):
        load_config(path)


def test_config_rejects_unsupported_bm25_tokenizer(tmp_path: Path) -> None:
    path = _replace_retrievers(
        tmp_path,
        "retrievers:\n  - name: bm25\n    type: bm25\n    tokenizer: custom\n",
    )

    with pytest.raises(ConfigurationError, match="unsupported tokenizer 'custom'"):
        load_config(path)


@pytest.mark.parametrize(
    ("k1", "expected"),
    [
        ("0", "must be greater than zero"),
        ("high", "must be a finite number"),
        (".inf", "must be a finite number"),
        ("1" + "0" * 400, "must be a finite number"),
    ],
)
def test_config_rejects_invalid_bm25_k1(tmp_path: Path, k1: str, expected: str) -> None:
    path = _replace_retrievers(
        tmp_path,
        f"retrievers:\n  - name: bm25\n    type: bm25\n    k1: {k1}\n",
    )

    with pytest.raises(ConfigurationError, match=expected):
        load_config(path)


@pytest.mark.parametrize(
    ("field", "expected"),
    [
        ("batch_size: 0", "batch_size.*must be a positive integer"),
        ("query_prompt: 5", "query_prompt.*must be a string"),
        ("normalize_embeddings: 5", "normalize_embeddings.*must be boolean"),
    ],
)
def test_config_rejects_invalid_dense_fields(
    tmp_path: Path, field: str, expected: str
) -> None:
    path = _replace_retrievers(
        tmp_path,
        f"retrievers:\n  - name: dense\n    type: dense\n    {field}\n",
    )

    with pytest.raises(ConfigurationError, match=expected):
        load_config(path)


_HYBRID_BASE = (
    "retrievers:\n"
    "  - name: keyword\n"
    "    type: keyword\n"
    "  - name: bm25\n"
    "    type: bm25\n"
    "  - name: hybrid\n"
    "    type: hybrid\n"
)


@pytest.mark.parametrize(
    ("hybrid_lines", "expected"),
    [
        ("    sources: keyword\n", "must be a list of retriever names"),
        (
            "    sources: [keyword, bm25]\n    fusion: weighted\n",
            "fusion.*must be 'rrf'",
        ),
        (
            "    sources: [keyword, bm25]\n    rrf_k: 0\n",
            "rrf_k.*must be a positive integer",
        ),
        (
            "    sources: [keyword, bm25]\n    candidate_k: 0\n",
            "candidate_k.*must be a positive integer",
        ),
        ("    sources: [keyword]\n", "at least two"),
        ("    sources: [keyword, ghost]\n", "unknown retriever 'ghost'"),
        ("    sources: [keyword, hybrid]\n", "cannot reference itself"),
    ],
)
def test_config_rejects_invalid_hybrid_definitions(
    tmp_path: Path, hybrid_lines: str, expected: str
) -> None:
    path = _replace_retrievers(tmp_path, _HYBRID_BASE + hybrid_lines)

    with pytest.raises(ConfigurationError, match=expected):
        load_config(path)


def test_config_rejects_non_list_quality_gates(tmp_path: Path) -> None:
    path = _replace_block(
        tmp_path, "quality_gates:\n", "report:\n", "quality_gates: none\n"
    )

    with pytest.raises(ConfigurationError, match="quality_gates: must be a list"):
        load_config(path)


def test_config_loads_dense_retriever_text_and_bool_settings(
    tmp_path: Path,
) -> None:
    path = _replace_retrievers(
        tmp_path,
        "retrievers:\n"
        "  - name: keyword\n"
        "    type: keyword\n"
        "  - name: dense\n"
        "    type: dense\n"
        "    query_prompt: 'search: '\n"
        "    document_prompt: 'doc: '\n"
        "    normalize_embeddings: false\n",
    )

    loaded = load_config(path)

    dense = loaded.retrievers[1]
    assert isinstance(dense, DenseRetrieverConfig)
    assert dense.query_prompt == "search: "
    assert dense.document_prompt == "doc: "
    assert dense.normalize_embeddings is False


def test_quality_gate_accepts_supported_latency_metric() -> None:
    gate = QualityGateConfig(retriever="bm25", metric="latency_p95_ms", max_value=100.0)

    assert gate.metric == "latency_p95_ms"


@pytest.mark.parametrize("metric", ["recall", "recall@1@3"])
def test_quality_gate_rejects_metric_without_single_cutoff(metric: str) -> None:
    with pytest.raises(ConfigurationError, match="metric@positive_cutoff"):
        QualityGateConfig(retriever="bm25", metric=metric, min_value=0.5)


@pytest.mark.parametrize("metric", ["recall@0", "recall@03"])
def test_quality_gate_rejects_non_canonical_cutoff(metric: str) -> None:
    with pytest.raises(ConfigurationError, match="canonical"):
        QualityGateConfig(retriever="bm25", metric=metric, min_value=0.5)


def test_retriever_configs_reject_mismatched_type_literals() -> None:
    with pytest.raises(ConfigurationError, match="must be 'bm25'"):
        BM25RetrieverConfig(name="bm25", type="dense")  # type: ignore[arg-type]
    with pytest.raises(ConfigurationError, match="must be 'dense'"):
        DenseRetrieverConfig(name="dense", type="bm25")  # type: ignore[arg-type]
    with pytest.raises(ConfigurationError, match="must be 'hybrid'"):
        HybridRetrieverConfig(
            name="hybrid",
            sources=("keyword", "bm25"),
            type="bm25",  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("sources", [("keyword", " "), ("keyword", 42)])
def test_hybrid_sources_reject_blank_or_non_string_names(
    sources: tuple[object, ...],
) -> None:
    with pytest.raises(ConfigurationError, match="non-empty strings"):
        HybridRetrieverConfig(name="hybrid", sources=sources)  # type: ignore[arg-type]


def test_evaluation_rejects_non_sequence_top_k() -> None:
    with pytest.raises(ConfigurationError, match="top_k must be a sequence"):
        EvaluationConfig(top_k=3)  # type: ignore[arg-type]


@pytest.mark.parametrize("metrics", [("recall", ""), ("recall", 42)])
def test_evaluation_rejects_blank_or_non_string_metrics(
    metrics: tuple[object, ...],
) -> None:
    with pytest.raises(ConfigurationError, match="non-empty strings"):
        EvaluationConfig(metrics=metrics)  # type: ignore[arg-type]


def test_evaluation_rejects_duplicate_metrics() -> None:
    with pytest.raises(ConfigurationError, match="must not contain duplicates"):
        EvaluationConfig(
            metrics=(
                "hit_rate",
                "recall",
                "precision",
                "mrr",
                "ndcg",
                "ap",
                "f1",
                "recall",
            )
        )


@pytest.mark.parametrize("formats", [("",), (42,)])
def test_report_rejects_blank_or_non_string_formats(
    formats: tuple[object, ...],
) -> None:
    with pytest.raises(ConfigurationError, match="non-empty strings"):
        ReportConfig(formats=formats)  # type: ignore[arg-type]


def _direct_config(tmp_path: Path, **changes: object) -> RetrievalConfig:
    values: dict[str, object] = {
        "schema_version": 1,
        "corpus": CorpusConfig(path=tmp_path / "docs", chunker=ChunkerConfig()),
        "dataset": DatasetConfig(path=tmp_path / "eval.jsonl"),
        "retrievers": (KeywordRetrieverConfig(name="keyword"),),
        "evaluation": EvaluationConfig(top_k=(1, 3)),
    }
    values.update(changes)
    return RetrievalConfig(**values)  # type: ignore[arg-type]


def test_quality_gate_cutoff_must_exist_in_evaluation_top_k(
    tmp_path: Path,
) -> None:
    gate = QualityGateConfig(retriever="keyword", metric="recall@7", min_value=0.5)

    with pytest.raises(
        ConfigurationError, match=r"cutoff must be present in evaluation\.top_k"
    ):
        _direct_config(tmp_path, quality_gates=(gate,))


def test_latency_quality_gate_skips_cutoff_membership_check(
    tmp_path: Path,
) -> None:
    gate = QualityGateConfig(
        retriever="keyword", metric="latency_mean_ms", max_value=50.0
    )

    config = _direct_config(tmp_path, quality_gates=(gate,))

    assert config.quality_gates == (gate,)


def test_to_dict_aliases_normalized_settings(tmp_path: Path) -> None:
    config = _direct_config(tmp_path)

    assert config.to_dict() == config.normalized_settings()


def test_display_paths_hide_absolute_locations(tmp_path: Path) -> None:
    outside = _direct_config(tmp_path, source_dir=tmp_path / "project")
    assert outside.normalized_settings()["corpus"]["path"] == "<absolute>/docs"

    no_base = _direct_config(tmp_path)
    assert no_base.normalized_settings()["corpus"]["path"] == "<absolute>/docs"


def test_display_path_keeps_relative_paths(tmp_path: Path) -> None:
    config = _direct_config(
        tmp_path,
        corpus=CorpusConfig(path=Path("docs"), chunker=ChunkerConfig()),
        dataset=DatasetConfig(path=Path("eval.jsonl")),
    )

    settings = config.normalized_settings()

    assert settings["corpus"]["path"] == "docs"
    assert settings["dataset"]["path"] == "eval.jsonl"


class _UnhashableStr(str):
    __hash__ = None  # type: ignore[assignment]


class _UnhashableInt(int):
    __hash__ = None  # type: ignore[assignment]


def test_evaluation_config_rejects_unhashable_metric_name() -> None:
    with pytest.raises(
        ConfigurationError, match=r"evaluation\.metrics must contain non-empty strings"
    ):
        EvaluationConfig(metrics=(_UnhashableStr("recall"),))


def test_evaluation_config_rejects_unhashable_top_k() -> None:
    with pytest.raises(
        ConfigurationError, match=r"evaluation\.top_k must contain positive integers"
    ):
        EvaluationConfig(top_k=(_UnhashableInt(1),))


def test_hybrid_config_rejects_unhashable_source_name() -> None:
    with pytest.raises(
        ConfigurationError, match=r"retriever\.sources must contain non-empty strings"
    ):
        HybridRetrieverConfig(
            name="hybrid",
            sources=(_UnhashableStr("keyword"), _UnhashableStr("bm25")),
        )


def test_report_config_rejects_unhashable_format() -> None:
    with pytest.raises(
        ConfigurationError, match=r"report\.formats must contain non-empty strings"
    ):
        ReportConfig(formats=(_UnhashableStr("json"),))


def test_retrieval_config_rejects_unhashable_retriever_name(tmp_path: Path) -> None:
    with pytest.raises(
        ConfigurationError, match=r"retriever\.name must be a non-empty string"
    ):
        _direct_config(
            tmp_path,
            retrievers=(KeywordRetrieverConfig(name=_UnhashableStr("keyword")),),
        )


def test_retrieval_config_rejects_unhashable_quality_gate_retriever(
    tmp_path: Path,
) -> None:
    gate = QualityGateConfig(
        retriever=_UnhashableStr("keyword"), metric="recall@1", min_value=0.5
    )

    with pytest.raises(
        ConfigurationError, match=r"quality_gates\.retriever must be a non-empty string"
    ):
        _direct_config(tmp_path, quality_gates=(gate,))


_EXAMPLES_DIR = Path(__file__).parents[2] / "examples"


def _write_benchmark_config(
    tmp_path: Path,
    *,
    dataset_format: str,
    dataset_path: Path,
    split_yaml: str | None = None,
    relevance_level: str = "document",
    corpus_lines: tuple[str, ...] = (),
) -> Path:
    lines = ["schema_version: 1"]
    if corpus_lines:
        lines.append("corpus:")
        lines.extend(corpus_lines)
    lines.extend(
        [
            "dataset:",
            f"  path: {dataset_path}",
            f"  format: {dataset_format}",
            f"  relevance_level: {relevance_level}",
        ]
    )
    if split_yaml is not None:
        lines.append(f"  split: {split_yaml}")
    lines.extend(
        [
            "retrievers:",
            "  - name: keyword",
            "    type: keyword",
            "evaluation:",
            "  top_k: [1, 3]",
            f"  {_CURRENT_METRICS_LINE}",
        ]
    )
    config = tmp_path / "benchmark.yaml"
    config.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return config


@pytest.mark.parametrize(
    ("dataset_format", "relative_path", "split_yaml", "expected_split"),
    [
        ("beir", "beir-mini", None, None),
        ("beir", "beir-mini", "test", "test"),
        ("msmarco", "msmarco-mini", None, None),
        ("msmarco", "msmarco-mini", "train", "train"),
        ("natural_questions", "nq-mini.jsonl", None, None),
    ],
)
def test_load_config_accepts_benchmark_formats(
    tmp_path: Path,
    dataset_format: str,
    relative_path: str,
    split_yaml: str | None,
    expected_split: str | None,
) -> None:
    config = load_config(
        _write_benchmark_config(
            tmp_path,
            dataset_format=dataset_format,
            dataset_path=_EXAMPLES_DIR / relative_path,
            split_yaml=split_yaml,
        )
    )

    assert config.dataset.format == dataset_format
    assert config.dataset.split == expected_split
    assert config.corpus.path is None
    assert config.corpus.chunker == ChunkerConfig()
    settings = config.normalized_settings()
    assert settings["corpus"]["path"] is None  # type: ignore[index]
    effective_split = expected_split or DEFAULT_SPLIT_BY_FORMAT.get(dataset_format)
    if effective_split is None:
        assert "split" not in settings["dataset"]  # type: ignore[operator]
    else:
        assert settings["dataset"]["split"] == effective_split  # type: ignore[index]
    assert settings["dataset"]["format"] == dataset_format  # type: ignore[index]


def test_native_normalized_settings_have_no_split_key(tmp_path: Path) -> None:
    config = _direct_config(tmp_path)

    assert config.normalized_settings()["dataset"] == {
        "format": "native_jsonl",
        "path": "<absolute>/eval.jsonl",
        "relevance_level": "document",
    }


def test_load_config_benchmark_format_accepts_empty_corpus_block(
    tmp_path: Path,
) -> None:
    path = tmp_path / "empty-corpus.yaml"
    path.write_text(
        "\n".join(
            [
                "schema_version: 1",
                "corpus: {}",
                "dataset:",
                f"  path: {_EXAMPLES_DIR / 'beir-mini'}",
                "  format: beir",
                "retrievers:",
                "  - name: keyword",
                "    type: keyword",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    config = load_config(path)

    assert config.corpus.path is None
    assert config.dataset.format == "beir"


def test_load_config_benchmark_wrong_typed_corpus_path_single_error(
    tmp_path: Path,
) -> None:
    path = _write_benchmark_config(
        tmp_path,
        dataset_format="beir",
        dataset_path=_EXAMPLES_DIR / "beir-mini",
        corpus_lines=("  path: 42",),
    )

    with pytest.raises(ConfigurationError) as raised:
        load_config(path)

    message = str(raised.value)
    assert "corpus.path: must be a non-empty string" in message
    assert "must not be set" not in message


def test_load_config_unknown_format_with_non_plain_split_reports_both(
    tmp_path: Path,
) -> None:
    path = _write_benchmark_config(
        tmp_path,
        dataset_format="csv",
        dataset_path=Path("eval.jsonl"),
        split_yaml="../escape",
    )

    with pytest.raises(ConfigurationError) as raised:
        load_config(path)

    message = str(raised.value)
    assert "dataset.format" in message
    assert "plain file name" in message


def test_load_config_benchmark_wrong_typed_path_with_include_errors(
    tmp_path: Path,
) -> None:
    path = _write_benchmark_config(
        tmp_path,
        dataset_format="beir",
        dataset_path=_EXAMPLES_DIR / "beir-mini",
        corpus_lines=("  path: 42", '  include: ["**/*.txt"]'),
    )

    with pytest.raises(ConfigurationError) as raised:
        load_config(path)

    message = str(raised.value)
    assert "corpus.path: must be a non-empty string" in message
    assert "corpus.include" in message
    assert "corpus.path: must not be set" not in message


def test_load_config_empty_format_reports_one_error(tmp_path: Path) -> None:
    path = _write_benchmark_config(
        tmp_path,
        dataset_format='""',
        dataset_path=Path("eval.jsonl"),
        split_yaml="test",
        corpus_lines=("  path: docs",),
    )

    with pytest.raises(ConfigurationError) as raised:
        load_config(path)

    message = str(raised.value)
    assert message.count("dataset.format") == 1
    assert "dataset.split" not in message
    assert "corpus.path" not in message


def test_load_config_non_string_split_reports_one_error(tmp_path: Path) -> None:
    path = _write_benchmark_config(
        tmp_path,
        dataset_format="beir",
        dataset_path=_EXAMPLES_DIR / "beir-mini",
        split_yaml="5",
    )

    with pytest.raises(ConfigurationError) as raised:
        load_config(path)

    assert str(raised.value).count("dataset.split") == 1


def test_load_config_benchmark_empty_corpus_path_single_error(
    tmp_path: Path,
) -> None:
    path = _write_benchmark_config(
        tmp_path,
        dataset_format="beir",
        dataset_path=_EXAMPLES_DIR / "beir-mini",
        corpus_lines=('  path: ""',),
    )

    with pytest.raises(ConfigurationError) as raised:
        load_config(path)

    message = str(raised.value)
    assert "corpus.path: must be a non-empty string" in message
    assert "must not be set" not in message


def test_load_config_non_mapping_dataset_still_reports_missing_corpus_path(
    tmp_path: Path,
) -> None:
    path = tmp_path / "bad-dataset.yaml"
    path.write_text(
        "\n".join(
            [
                "schema_version: 1",
                "dataset: [beir]",
                "retrievers:",
                "  - name: keyword",
                "    type: keyword",
                "evaluation:",
                "  top_k: [1, 3]",
                f"  {_CURRENT_METRICS_LINE}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ConfigurationError) as raised:
        load_config(path)

    message = str(raised.value)
    assert "dataset: must be a mapping" in message
    assert "corpus: must be a mapping" in message


def test_load_config_non_mapping_dataset_with_empty_corpus_block(
    tmp_path: Path,
) -> None:
    path = tmp_path / "bad-dataset-empty-corpus.yaml"
    path.write_text(
        "\n".join(
            [
                "schema_version: 1",
                "dataset: [beir]",
                "corpus:",
                "  chunker:",
                "    size: 512",
                "retrievers:",
                "  - name: keyword",
                "    type: keyword",
                "evaluation:",
                "  top_k: [1, 3]",
                f"  {_CURRENT_METRICS_LINE}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ConfigurationError) as raised:
        load_config(path)

    message = str(raised.value)
    assert "dataset: must be a mapping" in message
    assert "corpus.path: must be a non-empty string" in message


def test_load_config_missing_dataset_and_corpus_reports_both(tmp_path: Path) -> None:
    path = tmp_path / "no-dataset.yaml"
    path.write_text(
        "\n".join(
            [
                "schema_version: 1",
                "retrievers:",
                "  - name: keyword",
                "    type: keyword",
                "evaluation:",
                "  top_k: [1, 3]",
                f"  {_CURRENT_METRICS_LINE}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ConfigurationError) as raised:
        load_config(path)

    message = str(raised.value)
    assert "dataset: must be a mapping" in message
    assert "corpus: must be a mapping" in message
    assert "corpus.path: must be a non-empty string" in message


@pytest.mark.parametrize(
    ("dataset_format", "relative_path"),
    [("beir", "beir-mini"), ("msmarco", "msmarco-mini")],
)
def test_load_config_benchmark_format_accepts_null_split(
    tmp_path: Path, dataset_format: str, relative_path: str
) -> None:
    config = load_config(
        _write_benchmark_config(
            tmp_path,
            dataset_format=dataset_format,
            dataset_path=_EXAMPLES_DIR / relative_path,
            split_yaml="null",
        )
    )

    assert config.dataset.split is None


def test_load_config_benchmark_format_keeps_corpus_chunker(tmp_path: Path) -> None:
    config = load_config(
        _write_benchmark_config(
            tmp_path,
            dataset_format="beir",
            dataset_path=_EXAMPLES_DIR / "beir-mini",
            corpus_lines=(
                "  chunker:",
                "    type: sentence_boundary",
                "    size: 32",
                "    overlap: 4",
            ),
        )
    )

    assert config.corpus.path is None
    assert config.corpus.chunker.type == "sentence_boundary"
    assert config.corpus.chunker.size == 32


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        (
            {
                "dataset_format": "native_jsonl",
                "dataset_path": Path("eval.jsonl"),
                "split_yaml": "test",
                "corpus_lines": ("  path: docs",),
            },
            r"dataset\.split",
        ),
        (
            {
                "dataset_format": "native_jsonl",
                "dataset_path": Path("eval.jsonl"),
                "split_yaml": "null",
                "corpus_lines": ("  path: docs",),
            },
            r"dataset\.split",
        ),
        (
            {
                "dataset_format": "natural_questions",
                "dataset_path": _EXAMPLES_DIR / "nq-mini.jsonl",
                "split_yaml": "null",
            },
            r"dataset\.split",
        ),
        (
            {
                "dataset_format": "natural_questions",
                "dataset_path": _EXAMPLES_DIR / "nq-mini.jsonl",
                "split_yaml": "test",
            },
            r"dataset\.split",
        ),
        (
            {
                "dataset_format": "beir",
                "dataset_path": _EXAMPLES_DIR / "beir-mini",
                "split_yaml": "../escape",
            },
            "plain file name",
        ),
        (
            {
                "dataset_format": "beir",
                "dataset_path": _EXAMPLES_DIR / "beir-mini",
                "split_yaml": '""',
            },
            r"dataset\.split",
        ),
        (
            {
                "dataset_format": "beir",
                "dataset_path": _EXAMPLES_DIR / "beir-mini",
                "split_yaml": "C:x",
            },
            "plain file name",
        ),
        (
            {
                "dataset_format": "beir",
                "dataset_path": _EXAMPLES_DIR / "beir-mini",
                "split_yaml": '" test"',
            },
            "plain file name",
        ),
        (
            {
                "dataset_format": "beir",
                "dataset_path": _EXAMPLES_DIR / "beir-mini",
                "corpus_lines": ("  path: docs",),
            },
            r"corpus\.path",
        ),
        (
            {
                "dataset_format": "beir",
                "dataset_path": _EXAMPLES_DIR / "beir-mini",
                "corpus_lines": ('  include: ["**/*.txt"]',),
            },
            r"corpus\.include",
        ),
        (
            {
                "dataset_format": "beir",
                "dataset_path": _EXAMPLES_DIR / "beir-mini",
                "corpus_lines": ("  include: []",),
            },
            r"corpus\.include",
        ),
        (
            {
                "dataset_format": "beir",
                "dataset_path": _EXAMPLES_DIR / "beir-mini",
                "corpus_lines": (
                    "  include: []",
                    "  chunker:",
                    "    type: sentence_boundary",
                ),
            },
            r"corpus\.include",
        ),
        (
            {
                "dataset_format": "native_jsonl",
                "dataset_path": Path("eval.jsonl"),
            },
            r"corpus\.path",
        ),
        (
            {
                "dataset_format": "msmarco",
                "dataset_path": _EXAMPLES_DIR / "msmarco-mini",
                "relevance_level": "chunk",
            },
            r"dataset\.relevance_level",
        ),
        (
            {
                "dataset_format": "beir",
                "dataset_path": _EXAMPLES_DIR / "beir-mini",
                "relevance_level": "chunk",
            },
            r"dataset\.relevance_level",
        ),
        (
            {
                "dataset_format": "natural_questions",
                "dataset_path": _EXAMPLES_DIR / "nq-mini.jsonl",
                "relevance_level": "chunk",
            },
            r"dataset\.relevance_level",
        ),
        (
            {
                "dataset_format": "msmarco",
                "dataset_path": _EXAMPLES_DIR / "msmarco-mini",
                "corpus_lines": ("  path: docs",),
            },
            r"corpus\.path",
        ),
        (
            {
                "dataset_format": "natural_questions",
                "dataset_path": _EXAMPLES_DIR / "nq-mini.jsonl",
                "corpus_lines": ('  include: ["**/*.txt"]',),
            },
            r"corpus\.include",
        ),
    ],
)
def test_load_config_rejects_invalid_benchmark_combinations(
    tmp_path: Path, kwargs: dict[str, object], expected: str
) -> None:
    path = _write_benchmark_config(tmp_path, **kwargs)  # type: ignore[arg-type]

    with pytest.raises(ConfigurationError, match=expected):
        load_config(path)


def test_load_config_rejects_explicit_null_corpus_path(tmp_path: Path) -> None:
    for dataset_format, dataset_path, expected in (
        ("beir", _EXAMPLES_DIR / "beir-mini", "corpus.path: must not be set"),
        (
            "native_jsonl",
            Path("eval.jsonl"),
            "corpus.path: must be a non-empty string",
        ),
    ):
        path = _write_benchmark_config(
            tmp_path,
            dataset_format=dataset_format,
            dataset_path=dataset_path,
            corpus_lines=("  path: null",),
        )

        with pytest.raises(ConfigurationError) as raised:
            load_config(path)

        assert expected in str(raised.value)


def test_load_config_rejects_null_corpus_block(tmp_path: Path) -> None:
    path = tmp_path / "null-corpus.yaml"
    path.write_text(
        "\n".join(
            [
                "schema_version: 1",
                "corpus: null",
                "dataset:",
                f"  path: {_EXAMPLES_DIR / 'beir-mini'}",
                "  format: beir",
                "retrievers:",
                "  - name: keyword",
                "    type: keyword",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ConfigurationError) as raised:
        load_config(path)

    message = str(raised.value)
    assert "corpus: must be a mapping" in message
    assert "field is required" not in message

    path.write_text(
        path.read_text(encoding="utf-8").replace(
            "  format: beir", "  format: native_jsonl"
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError) as raised:
        load_config(path)

    message = str(raised.value)
    assert "corpus: must be a mapping" in message
    assert "field is required" not in message


def test_runner_rejects_benchmark_config_with_bypassed_corpus_settings(
    tmp_path: Path,
) -> None:
    config = _direct_config(
        tmp_path,
        corpus=CorpusConfig(),
        dataset=DatasetConfig(
            path=_EXAMPLES_DIR / "beir-mini",
            format="beir",
        ),
    )
    object.__setattr__(config.corpus, "path", tmp_path / "docs")
    with pytest.raises(ConfigurationError, match=r"corpus\.path must not be set"):
        EvaluationRunner.from_config(config)

    object.__setattr__(config.corpus, "path", None)
    object.__setattr__(config.corpus, "include", ("**/*.txt",))
    with pytest.raises(ConfigurationError, match=r"corpus\.include must be empty"):
        EvaluationRunner.from_config(config)


def test_runner_rejects_native_config_with_bypassed_corpus_path(
    tmp_path: Path,
) -> None:
    config = _direct_config(tmp_path)
    object.__setattr__(config.corpus, "path", None)

    with pytest.raises(ConfigurationError, match=r"corpus\.path is required"):
        EvaluationRunner.from_config(config)


def test_runner_rejects_config_with_bypassed_dataset_format(
    tmp_path: Path,
) -> None:
    config = _direct_config(
        tmp_path,
        corpus=CorpusConfig(),
        dataset=DatasetConfig(path=tmp_path / "beir", format="beir"),
    )
    object.__setattr__(config.dataset, "format", "csv")

    with pytest.raises(ConfigurationError, match=r"dataset\.format must be"):
        EvaluationRunner.from_config(config)


def test_load_config_treats_null_format_as_native_jsonl(tmp_path: Path) -> None:
    path = _write_benchmark_config(
        tmp_path,
        dataset_format="null",
        dataset_path=Path("eval.jsonl"),
        corpus_lines=("  path: docs",),
    )

    config = load_config(path)

    assert config.dataset.format == "native_jsonl"
    assert config.corpus.path is not None


def test_load_config_null_format_with_split_is_rejected(tmp_path: Path) -> None:
    path = _write_benchmark_config(
        tmp_path,
        dataset_format="null",
        dataset_path=Path("eval.jsonl"),
        split_yaml="test",
        corpus_lines=("  path: docs",),
    )

    with pytest.raises(ConfigurationError, match=r"dataset\.split: is only valid"):
        load_config(path)


def test_load_config_native_format_requires_path_with_empty_corpus_block(
    tmp_path: Path,
) -> None:
    path = _write_benchmark_config(
        tmp_path,
        dataset_format="native_jsonl",
        dataset_path=Path("eval.jsonl"),
        corpus_lines=("  chunker:", "    size: 512"),
    )

    with pytest.raises(
        ConfigurationError, match=r"corpus\.path: must be a non-empty string"
    ):
        load_config(path)


def test_load_config_unknown_format_still_reports_null_corpus_path(
    tmp_path: Path,
) -> None:
    path = _write_benchmark_config(
        tmp_path,
        dataset_format="csv",
        dataset_path=Path("eval.jsonl"),
        corpus_lines=("  path: null",),
    )

    with pytest.raises(ConfigurationError) as raised:
        load_config(path)

    message = str(raised.value)
    assert "dataset.format" in message
    assert "corpus.path: must be a non-empty string" in message


def test_load_config_non_string_format_does_not_add_corpus_error(
    tmp_path: Path,
) -> None:
    path = _write_benchmark_config(
        tmp_path,
        dataset_format="1",
        dataset_path=Path("eval.jsonl"),
    )

    with pytest.raises(ConfigurationError) as raised:
        load_config(path)

    message = str(raised.value)
    assert "dataset.format" in message
    assert "corpus.path" not in message


def test_load_config_non_string_format_with_split_adds_no_split_error(
    tmp_path: Path,
) -> None:
    path = _write_benchmark_config(
        tmp_path,
        dataset_format="1",
        dataset_path=Path("eval.jsonl"),
        split_yaml="test",
    )

    with pytest.raises(ConfigurationError) as raised:
        load_config(path)

    message = str(raised.value)
    assert "dataset.format" in message
    assert "dataset.split is only valid" not in message
    assert "corpus.path" not in message


def test_load_config_unknown_format_does_not_add_corpus_error(
    tmp_path: Path,
) -> None:
    path = _write_benchmark_config(
        tmp_path,
        dataset_format="csv",
        dataset_path=Path("eval.jsonl"),
    )

    with pytest.raises(ConfigurationError) as raised:
        load_config(path)

    message = str(raised.value)
    assert "dataset.format" in message
    assert "corpus.path" not in message


def test_load_config_unknown_format_with_split_keeps_aggregated_errors(
    tmp_path: Path,
) -> None:
    path = tmp_path / "unknown-format.yaml"
    path.write_text(
        "\n".join(
            [
                "schema_version: 1",
                "dataset:",
                "  path: eval.jsonl",
                "  format: csv",
                "  split: test",
                "  bogus: 1",
                "retrievers:",
                "  - name: keyword",
                "    type: keyword",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ConfigurationError) as raised:
        load_config(path)

    message = str(raised.value)
    assert "dataset.format" in message
    assert "dataset.bogus" in message
    assert "dataset.split is only valid" not in message


@pytest.mark.parametrize("dataset_format", ["beir", "msmarco", "natural_questions"])
def test_dataset_config_accepts_benchmark_formats(
    tmp_path: Path, dataset_format: str
) -> None:
    config = DatasetConfig(
        path=tmp_path / "dataset",
        format=dataset_format,  # type: ignore[arg-type]
    )

    assert config.format == dataset_format
    assert config.split is None


@pytest.mark.parametrize("dataset_format", ["beir", "msmarco"])
def test_dataset_config_accepts_non_default_split(
    tmp_path: Path, dataset_format: str
) -> None:
    config = DatasetConfig(
        path=tmp_path / "dataset",
        format=dataset_format,  # type: ignore[arg-type]
        split="dev",
    )

    assert config.split == "dev"


@pytest.mark.parametrize("dataset_format", ["native_jsonl", "natural_questions"])
def test_dataset_config_rejects_split_without_splits(
    tmp_path: Path, dataset_format: str
) -> None:
    with pytest.raises(ConfigurationError, match=r"dataset\.split is only valid"):
        DatasetConfig(
            path=tmp_path / "dataset",
            format=dataset_format,  # type: ignore[arg-type]
            split="test",
        )


@pytest.mark.parametrize(
    "split",
    [
        "../escape",
        "a/b",
        "a\\b",
        ".",
        "..",
        "",
        "  ",
        " test",
        "test ",
        "C:x",
        "te\0st",
        "test.",
        "a|b",
        "CON",
        "nul",
        "CONIN$",
        "COM¹",
        "COM0",
        "CON .x",
        42,
    ],
)
def test_dataset_config_rejects_invalid_split_values(
    tmp_path: Path, split: object
) -> None:
    with pytest.raises(ConfigurationError, match=r"dataset\.split"):
        DatasetConfig(
            path=tmp_path / "dataset",
            format="beir",
            split=split,  # type: ignore[arg-type]
        )


def test_dataset_config_rejects_unknown_format(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match=r"dataset\.format must be"):
        DatasetConfig(
            path=tmp_path / "dataset",
            format="csv",  # type: ignore[arg-type]
        )


def test_dataset_config_rejects_chunk_relevance_for_benchmark(
    tmp_path: Path,
) -> None:
    with pytest.raises(
        ConfigurationError, match=r"dataset\.relevance_level must be 'document'"
    ):
        DatasetConfig(path=tmp_path / "dataset", format="beir", relevance_level="chunk")


@pytest.mark.parametrize("dataset_format", ["beir", "msmarco", "natural_questions"])
def test_retrieval_config_benchmark_corpus_rules(
    tmp_path: Path, dataset_format: str
) -> None:
    benchmark_dataset = DatasetConfig(
        path=tmp_path / "benchmark",
        format=dataset_format,  # type: ignore[arg-type]
    )

    config = _direct_config(tmp_path, corpus=CorpusConfig(), dataset=benchmark_dataset)
    assert config.corpus.path is None
    assert config.normalized_settings()["corpus"]["path"] is None  # type: ignore[index]
    expected_split = DEFAULT_SPLIT_BY_FORMAT.get(dataset_format)
    if expected_split is None:
        assert "split" not in config.normalized_settings()["dataset"]  # type: ignore[operator]
    else:
        assert config.normalized_settings()["dataset"]["split"] == expected_split  # type: ignore[index]

    empty_include = _direct_config(
        tmp_path, corpus=CorpusConfig(include=()), dataset=benchmark_dataset
    )
    assert empty_include.corpus.include == ()

    with pytest.raises(ConfigurationError, match=r"corpus\.path is required"):
        _direct_config(tmp_path, corpus=CorpusConfig())
    with pytest.raises(ConfigurationError, match=r"corpus\.path must not be set"):
        _direct_config(
            tmp_path,
            corpus=CorpusConfig(path=tmp_path / "docs"),
            dataset=benchmark_dataset,
        )
    with pytest.raises(ConfigurationError, match=r"corpus\.include must be empty"):
        _direct_config(
            tmp_path,
            corpus=CorpusConfig(include=("**/*.txt",)),
            dataset=benchmark_dataset,
        )
