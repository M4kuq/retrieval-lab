from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pytest

import retrieval_lab.runner as runner_module
from retrieval_lab import (
    BaseRetriever,
    BenchmarkDataset,
    BM25Retriever,
    Chunk,
    ConfigurationError,
    CorpusValidationError,
    DatasetValidationError,
    DenseRetriever,
    Document,
    EmbeddingModelMetadata,
    EvaluationError,
    EvaluationQuery,
    EvaluationRunner,
    FixedSizeChunker,
    HybridRetriever,
    KeywordRetriever,
    RetrieverContractError,
    SearchResult,
    SentenceBoundaryChunker,
    load_beir_dataset,
    load_msmarco_dataset,
    load_natural_questions_dataset,
)
from retrieval_lab._dataset_defaults import (
    BEIR_DEFAULT_SPLIT,
    DEFAULT_SPLIT_BY_FORMAT,
    MSMARCO_DEFAULT_SPLIT,
)


def test_quick_evaluate_runs_readme_vertical_slice(tmp_path: Path) -> None:
    result = EvaluationRunner.quick_evaluate(
        documents=[
            Document(id="doc-1", text="RAGでは検索品質の評価が重要です。"),
            Document(id="doc-2", text="Pythonではpytestを利用できます。"),
        ],
        queries=[
            EvaluationQuery(
                id="q-1",
                query="RAG 検索品質",
                relevant_document_ids={"doc-1"},
            )
        ],
        strategies=["keyword"],
        top_k=[1],
    )

    assert result.metrics["keyword"].recall_at(1) == 1.0
    assert result.query_results["keyword"][0].retrieved_ids == ("doc-1",)
    assert result.query_results["keyword"][0].warnings
    assert len(result.run_id) == 64

    output = tmp_path / "nested" / "result.json"
    result.save_json(output)
    assert output.read_text(encoding="utf-8") == result.to_json()
    assert json.loads(result.to_json())["run"]["id"] == result.run_id


def test_runner_measures_r_precision_over_r_retrieved_documents() -> None:
    result = EvaluationRunner.quick_evaluate(
        documents=[
            Document(id=f"doc-{index}", text="alpha shared term") for index in range(3)
        ],
        queries=[
            EvaluationQuery(
                id="q-1",
                query="alpha",
                relevant_document_ids={"doc-0", "doc-1", "doc-2"},
            )
        ],
        strategies=["keyword"],
        top_k=[1],
    )

    metrics = result.query_results["keyword"][0].metrics_by_cutoff[1]
    assert metrics["r_precision"] == 1.0


def test_runner_omits_latency_warnings_at_twenty_queries() -> None:
    documents = [
        Document(id=f"doc-{index}", text=f"shared unique{index:02d}")
        for index in range(20)
    ]
    queries = [
        EvaluationQuery(
            id=f"q-{index}",
            query=f"unique{index:02d}",
            relevant_document_ids={f"doc-{index}"},
        )
        for index in range(20)
    ]

    result = EvaluationRunner(
        documents=documents,
        queries=queries,
        strategies=["keyword"],
        top_k=[1],
    ).run()

    assert result.metrics["keyword"].recall_at(1) == 1.0
    assert result.latency["keyword"].sample_count == 20
    assert result.latency["keyword"].warnings == ()
    assert all(
        evaluation.warnings == () for evaluation in result.query_results["keyword"]
    )


def test_runner_macro_averages_queries_and_normalizes_cutoffs() -> None:
    result = EvaluationRunner.quick_evaluate(
        documents=[
            Document(id="hit", text="shared relevant"),
            Document(id="miss", text="unrelated"),
        ],
        queries=[
            EvaluationQuery(
                id="hit-query",
                query="shared",
                relevant_document_ids={"hit"},
            ),
            EvaluationQuery(
                id="miss-query",
                query="absent",
                relevant_document_ids={"miss"},
            ),
        ],
        top_k=[3, 1],
    )

    assert tuple(result.metrics["keyword"].metrics_by_cutoff) == (1, 3)
    assert result.metrics["keyword"].recall_at(1) == 0.5
    assert result.metrics["keyword"].recall_at(3) == 0.5


class _CountingRetriever(BaseRetriever):
    def __init__(self) -> None:
        self.search_cutoffs: list[int] = []
        self.index_calls = 0
        self._chunks: tuple[Chunk, ...] = ()

    @property
    def name(self) -> str:
        return "counting"

    def index(self, chunks: Sequence[Chunk]) -> None:
        self.index_calls += 1
        self._chunks = tuple(chunks)

    def search(self, query: str, top_k: int) -> list[SearchResult]:
        self.search_cutoffs.append(top_k)
        return [
            SearchResult(
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                text=chunk.text,
                score=float(len(self._chunks) - index),
                rank=index + 1,
                metadata=chunk.metadata,
            )
            for index, chunk in enumerate(self._chunks[:top_k])
        ]


class _FailingRetriever(_CountingRetriever):
    @property
    def name(self) -> str:
        return "failing"

    def search(self, query: str, top_k: int) -> list[SearchResult]:
        raise RuntimeError("provider secret must remain chained, not serialized")


class _BadSettingsRetriever(_CountingRetriever):
    @property
    def name(self) -> str:
        return "bad-settings"

    @property
    def settings(self) -> dict[object, object]:
        return {"nested": {1: "not a JSON object key"}}


class _SecondCountingRetriever(_CountingRetriever):
    @property
    def name(self) -> str:
        return "second"


class _DuplicateDocumentRetriever(_CountingRetriever):
    @property
    def name(self) -> str:
        return "duplicate-documents"

    def search(self, query: str, top_k: int) -> list[SearchResult]:
        self.search_cutoffs.append(top_k)
        return [
            SearchResult("a-1", "doc-a", "a1", 3.0, 1),
            SearchResult("a-2", "doc-a", "a2", 2.0, 2),
            SearchResult("b-1", "doc-b", "b1", 1.0, 3),
        ][:top_k]


class _NoSizeProbeRetriever(_CountingRetriever):
    def __getattribute__(self, attribute: str) -> object:
        if attribute in {"index_size", "index_size_bytes"}:
            raise AssertionError("custom retriever size attributes must not be probed")
        return super().__getattribute__(attribute)


class _NoSizeKeywordRetriever(KeywordRetriever):
    @property
    def index_size_bytes(self) -> int:
        raise AssertionError("custom subclass size must not be probed")


def test_runner_searches_once_at_max_k_and_accepts_custom_retriever() -> None:
    retriever = _CountingRetriever()
    runner = EvaluationRunner(
        documents=[Document(id="doc", text="relevant")],
        queries=[
            EvaluationQuery(
                id="query",
                query="anything",
                relevant_document_ids={"doc"},
            )
        ],
        retrievers=[retriever],
        top_k=[1, 3],
    )

    result = runner.run()

    assert retriever.search_cutoffs == [3]
    assert result.metrics["counting"].recall_at(1) == 1.0


def test_runner_document_metrics_are_invariant_when_adding_a_cutoff() -> None:
    documents = [Document(id="doc-a", text="a"), Document(id="doc-b", text="b")]
    queries = [
        EvaluationQuery(
            id="query",
            query="anything",
            relevant_document_ids={"doc-b"},
        )
    ]
    narrow_retriever = _DuplicateDocumentRetriever()
    wide_retriever = _DuplicateDocumentRetriever()

    narrow = EvaluationRunner(
        documents=documents,
        queries=queries,
        retrievers=[narrow_retriever],
        top_k=[2],
    ).run()
    wide = EvaluationRunner(
        documents=documents,
        queries=queries,
        retrievers=[wide_retriever],
        top_k=[2, 3],
    ).run()

    assert narrow_retriever.search_cutoffs == [2]
    assert wide_retriever.search_cutoffs == [3]
    assert narrow.metrics["duplicate-documents"].recall_at(2) == 0.0
    assert wide.metrics["duplicate-documents"].recall_at(2) == 0.0
    assert wide.metrics["duplicate-documents"].recall_at(3) == 1.0
    evidence = wide.query_results["duplicate-documents"][0]
    assert evidence.retrieved_ids == ("doc-a", "doc-b")
    assert evidence.retrieved_ids_by_cutoff == {
        2: ("doc-a",),
        3: ("doc-a", "doc-b"),
    }


def test_runner_rejects_non_json_custom_settings_with_typed_error() -> None:
    with pytest.raises(RetrieverContractError, match="keys must be strings"):
        EvaluationRunner(
            documents=[Document(id="doc", text="relevant")],
            queries=[
                EvaluationQuery(
                    id="query",
                    query="anything",
                    relevant_document_ids={"doc"},
                )
            ],
            retrievers=[_BadSettingsRetriever()],
            top_k=[1],
        ).run()


def test_runner_indexes_shared_hybrid_source_once() -> None:
    shared = _CountingRetriever()
    second = _SecondCountingRetriever()
    hybrid = HybridRetriever([shared, second], candidate_k=1)

    result = EvaluationRunner(
        documents=[Document(id="doc", text="relevant")],
        queries=[
            EvaluationQuery(
                id="query",
                query="anything",
                relevant_document_ids={"doc"},
            )
        ],
        retrievers=[shared, hybrid],
        top_k=[1],
    ).run()

    assert set(result.metrics) == {"counting", "hybrid"}
    assert shared.index_calls == 1
    assert second.index_calls == 1


def test_runner_rejects_hybrid_candidate_k_below_r_precision_depth() -> None:
    hybrid = HybridRetriever([KeywordRetriever(), BM25Retriever()], candidate_k=1)

    with pytest.raises(ConfigurationError, match="candidate_k must be at least 2"):
        EvaluationRunner(
            documents=[
                Document(id="doc-a", text="alpha"),
                Document(id="doc-b", text="alpha"),
            ],
            queries=[
                EvaluationQuery(
                    id="query",
                    query="alpha",
                    relevant_document_ids={"doc-a", "doc-b"},
                )
            ],
            retrievers=[hybrid],
            top_k=[1],
        ).run()


def test_runner_does_not_probe_undeclared_custom_index_size_attributes() -> None:
    result = EvaluationRunner(
        documents=[Document(id="doc", text="relevant")],
        queries=[
            EvaluationQuery(
                id="query",
                query="relevant",
                relevant_document_ids={"doc"},
            )
        ],
        retrievers=[_NoSizeProbeRetriever()],
        top_k=[1],
    ).run()

    assert result.manifest["runtime"]["index_sizes_bytes"] == {}  # type: ignore[index]


def test_runner_does_not_probe_builtin_subclass_index_size_attributes() -> None:
    result = EvaluationRunner(
        documents=[Document(id="doc", text="relevant")],
        queries=[
            EvaluationQuery(
                id="query",
                query="relevant",
                relevant_document_ids={"doc"},
            )
        ],
        retrievers=[_NoSizeKeywordRetriever()],
        top_k=[1],
    ).run()

    assert result.manifest["runtime"]["index_sizes_bytes"] == {}  # type: ignore[index]


def test_runner_translates_builtin_index_size_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(_retriever: KeywordRetriever) -> int:
        raise RuntimeError("size probe failed")

    monkeypatch.setattr(KeywordRetriever, "index_size_bytes", property(fail))
    with pytest.raises(EvaluationError, match="measuring index size") as error:
        EvaluationRunner(
            documents=[Document(id="doc", text="relevant")],
            queries=[
                EvaluationQuery(
                    id="query",
                    query="relevant",
                    relevant_document_ids={"doc"},
                )
            ],
            strategies=["keyword"],
            top_k=[1],
        ).run()

    assert isinstance(error.value.__cause__, RuntimeError)


def test_runner_uses_injected_monotonic_clock_for_build_and_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = iter([0, 2_000_000, 10_000_000, 13_000_000])
    monkeypatch.setattr(runner_module, "perf_counter_ns", lambda: next(clock))

    result = EvaluationRunner(
        documents=[Document(id="doc", text="relevant")],
        queries=[
            EvaluationQuery(
                id="query",
                query="relevant",
                relevant_document_ids={"doc"},
            )
        ],
        retrievers=[_CountingRetriever()],
        top_k=[1],
    ).run()

    runtime = result.manifest["runtime"]
    assert runtime["build_ms"] == {"counting": 2.0}  # type: ignore[index]
    assert result.latency["counting"].mean_ms == 3.0
    assert result.latency["counting"].p50_ms == 3.0
    assert result.query_results["counting"][0].search_latency_ms == 3.0


def test_timing_changes_do_not_change_run_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def run_with_clock(values: list[int]) -> object:
        clock = iter(values)
        monkeypatch.setattr(runner_module, "perf_counter_ns", lambda: next(clock))
        return EvaluationRunner(
            documents=[Document(id="doc", text="relevant")],
            queries=[
                EvaluationQuery(
                    id="query",
                    query="relevant",
                    relevant_document_ids={"doc"},
                )
            ],
            retrievers=[_CountingRetriever()],
            top_k=[1],
        ).run()

    fast = run_with_clock([0, 1_000_000, 2_000_000, 3_000_000])
    slow = run_with_clock([0, 8_000_000, 9_000_000, 25_000_000])

    assert fast.run_id == slow.run_id  # type: ignore[union-attr]
    assert fast.to_json() != slow.to_json()  # type: ignore[union-attr]


def test_query_failure_fails_run_and_preserves_exception_chain() -> None:
    runner = EvaluationRunner(
        documents=[Document(id="doc", text="relevant")],
        queries=[
            EvaluationQuery(
                id="query",
                query="relevant",
                relevant_document_ids={"doc"},
            )
        ],
        retrievers=[_FailingRetriever()],
        top_k=[1],
    )

    with pytest.raises(EvaluationError, match="failed during evaluation") as error:
        runner.run()

    assert isinstance(error.value.__cause__, RuntimeError)


@pytest.mark.parametrize("top_k", [[], [0], [True], [1, 1]])
def test_runner_rejects_invalid_cutoffs(top_k: list[int]) -> None:
    with pytest.raises(ConfigurationError):
        EvaluationRunner(
            documents=[Document(id="doc", text="text")],
            queries=[
                EvaluationQuery(
                    id="query",
                    query="text",
                    relevant_document_ids={"doc"},
                )
            ],
            top_k=top_k,
        )


def test_runner_rejects_duplicate_documents_and_queries() -> None:
    document = Document(id="doc", text="text")
    query = EvaluationQuery(
        id="query",
        query="text",
        relevant_document_ids={"doc"},
    )
    with pytest.raises(CorpusValidationError, match="unique"):
        EvaluationRunner(documents=[document, document], queries=[query])
    with pytest.raises(DatasetValidationError, match="unique"):
        EvaluationRunner(documents=[document], queries=[query, query])


def test_runner_rejects_unsupported_strategy_and_chunk_only_relevance() -> None:
    document = Document(id="doc", text="text")
    with pytest.raises(ConfigurationError, match="unsupported strategy"):
        EvaluationRunner(
            documents=[document],
            queries=[
                EvaluationQuery(
                    id="query",
                    query="text",
                    relevant_document_ids={"doc"},
                )
            ],
            strategies=["dense"],
        )

    runner = EvaluationRunner(
        documents=[document],
        queries=[
            EvaluationQuery(
                id="query",
                query="text",
                relevant_chunk_ids={"chunk"},
            )
        ],
    )
    with pytest.raises(DatasetValidationError, match="no document relevance"):
        runner.run()


def test_identical_inputs_produce_identical_result_json() -> None:
    documents = [Document(id="doc", text="stable text")]
    queries = [
        EvaluationQuery(
            id="query",
            query="stable",
            relevant_document_ids={"doc"},
        )
    ]

    first = EvaluationRunner.quick_evaluate(documents=documents, queries=queries)
    second = EvaluationRunner.quick_evaluate(documents=documents, queries=queries)

    assert first.run_id == second.run_id
    assert first.manifest["seed"] == second.manifest["seed"] == 42
    assert first.manifest["runtime"] != {}
    assert first.query_results["keyword"][0].search_latency_ms is not None


class _RunnerEmbeddingBackend:
    cache_identity = "runner-fake-v1"
    metadata = EmbeddingModelMetadata(
        model_id="runner-fake",
        requested_revision="requested",
        resolved_revision="resolved",
    )

    def encode(
        self,
        texts: Sequence[str],
        *,
        batch_size: int,
    ) -> Sequence[Sequence[float]]:
        return [
            [1.0, 0.0]
            if "shared relevant" in text or text in {"query: relevant", "query: shared"}
            else [0.0, 1.0]
            for text in texts
        ]


class _AlternateRunnerEmbeddingBackend(_RunnerEmbeddingBackend):
    pass


def test_runner_evaluates_keyword_bm25_and_dense_on_shared_chunks() -> None:
    result = EvaluationRunner(
        documents=[
            Document(id="a", text="shared relevant"),
            Document(id="b", text="shared unrelated"),
        ],
        queries=[
            EvaluationQuery(
                id="query",
                query="shared",
                relevant_document_ids={"a"},
            )
        ],
        retrievers=[
            KeywordRetriever(),
            BM25Retriever(),
            DenseRetriever(backend=_RunnerEmbeddingBackend()),
        ],
        top_k=[1],
    ).run()

    assert set(result.metrics) == {"keyword", "bm25", "dense"}
    assert result.metrics["dense"].recall_at(1) == 1.0
    assert result.manifest["retrievers"] == ["keyword", "bm25", "dense"]
    dense_settings = result.manifest["retriever_settings"]["dense"]
    assert dense_settings["model_id"] == "runner-fake"
    assert dense_settings["resolved_revision"] == "resolved"


def test_runner_evaluates_keyword_bm25_dense_and_hybrid_on_shared_chunks() -> None:
    bm25 = BM25Retriever()
    dense = DenseRetriever(backend=_RunnerEmbeddingBackend())
    hybrid = HybridRetriever([bm25, dense], candidate_k=3)
    result = EvaluationRunner(
        documents=[
            Document(id="a", text="shared relevant"),
            Document(id="b", text="shared unrelated"),
        ],
        queries=[
            EvaluationQuery(
                id="query",
                query="shared",
                relevant_document_ids={"a"},
            )
        ],
        retrievers=[KeywordRetriever(), bm25, dense, hybrid],
        top_k=[1, 2],
    ).run()

    assert set(result.metrics) == {"keyword", "bm25", "dense", "hybrid"}
    assert result.metrics["hybrid"].recall_at(2) == 1.0
    assert result.manifest["retrievers"] == ["keyword", "bm25", "dense", "hybrid"]
    assert result.manifest["chunk_hash"]
    assert result.manifest["retriever_settings"]["hybrid"] == hybrid.settings
    sizes = result.manifest["runtime"]["index_sizes_bytes"]  # type: ignore[index]
    assert set(sizes) == {"bm25", "dense", "hybrid", "keyword"}
    assert all(isinstance(size, int) and size >= 0 for size in sizes.values())


def test_runtime_dependencies_only_include_default_dense_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_version = runner_module.importlib_metadata.version

    def fake_version(distribution: str) -> str:
        if distribution == "sentence-transformers":
            return "5.0.0"
        return original_version(distribution)

    monkeypatch.setattr(runner_module.importlib_metadata, "version", fake_version)
    custom_dense = DenseRetriever(backend=_RunnerEmbeddingBackend())
    hybrid = HybridRetriever([KeywordRetriever(), custom_dense])

    assert runner_module._optional_dependency_versions([custom_dense, hybrid]) == {}
    assert runner_module._optional_dependency_versions([DenseRetriever()]) == {
        "sentence-transformers": "5.0.0"
    }


def test_dense_settings_change_deterministic_run_id() -> None:
    documents = [Document(id="document", text="relevant")]
    queries = [
        EvaluationQuery(
            id="query",
            query="relevant",
            relevant_document_ids={"document"},
        )
    ]
    first = EvaluationRunner(
        documents=documents,
        queries=queries,
        retrievers=[DenseRetriever(backend=_RunnerEmbeddingBackend())],
        top_k=[1],
    ).run()
    second = EvaluationRunner(
        documents=documents,
        queries=queries,
        retrievers=[
            DenseRetriever(
                backend=_RunnerEmbeddingBackend(),
                normalize_embeddings=False,
            )
        ],
        top_k=[1],
    ).run()

    assert first.run_id != second.run_id
    assert first.manifest["retrievers"] == second.manifest["retrievers"] == ["dense"]


def test_bm25_settings_change_deterministic_run_id() -> None:
    documents = [Document(id="document", text="relevant")]
    queries = [
        EvaluationQuery(
            id="query",
            query="relevant",
            relevant_document_ids={"document"},
        )
    ]
    first = EvaluationRunner(
        documents=documents,
        queries=queries,
        retrievers=[BM25Retriever(k1=1.5, b=0.75)],
        top_k=[1],
    ).run()
    second = EvaluationRunner(
        documents=documents,
        queries=queries,
        retrievers=[BM25Retriever(k1=1.7, b=0.75)],
        top_k=[1],
    ).run()

    assert first.run_id != second.run_id
    assert first.manifest["retriever_settings"]["bm25"] == {
        "b": 0.75,
        "k1": 1.5,
        "name": "bm25",
        "tokenizer": "default",
        "type": "bm25",
    }


def test_bm25_tokenizer_closure_state_changes_deterministic_run_id() -> None:
    def tokenizer(separator: str):
        return lambda value: value.split(separator)

    documents = [Document(id="document", text="alpha|beta")]
    queries = [
        EvaluationQuery(
            id="query",
            query="alpha",
            relevant_document_ids={"document"},
        )
    ]
    first = EvaluationRunner(
        documents=documents,
        queries=queries,
        retrievers=[BM25Retriever(tokenizer=tokenizer("|"))],
        top_k=[1],
    ).run()
    second = EvaluationRunner(
        documents=documents,
        queries=queries,
        retrievers=[BM25Retriever(tokenizer=tokenizer("/"))],
        top_k=[1],
    ).run()

    assert first.run_id != second.run_id
    assert (
        first.manifest["retriever_settings"]["bm25"]["tokenizer"]
        != second.manifest["retriever_settings"]["bm25"]["tokenizer"]
    )


def test_dense_index_hashes_participate_in_run_id() -> None:
    documents = [Document(id="document", text="relevant")]
    queries = [
        EvaluationQuery(
            id="query",
            query="relevant",
            relevant_document_ids={"document"},
        )
    ]
    first = EvaluationRunner(
        documents=documents,
        queries=queries,
        retrievers=[DenseRetriever(backend=_RunnerEmbeddingBackend())],
        top_k=[1],
    ).run()
    second = EvaluationRunner(
        documents=documents,
        queries=queries,
        retrievers=[
            DenseRetriever(
                backend=_RunnerEmbeddingBackend(),
                query_prompt="question: ",
            )
        ],
        top_k=[1],
    ).run()

    assert first.manifest["index_hashes"]
    assert second.manifest["index_hashes"]
    assert first.run_id != second.run_id


def test_nested_dense_index_hashes_keep_distinct_strategy_paths() -> None:
    top_level = DenseRetriever(backend=_RunnerEmbeddingBackend())
    nested = DenseRetriever(backend=_AlternateRunnerEmbeddingBackend())
    hybrid = HybridRetriever([BM25Retriever(), nested], candidate_k=1)

    result = EvaluationRunner(
        documents=[Document(id="document", text="shared relevant")],
        queries=[
            EvaluationQuery(
                id="query",
                query="shared",
                relevant_document_ids={"document"},
            )
        ],
        retrievers=[top_level, hybrid],
        top_k=[1],
    ).run()

    assert set(result.manifest["index_hashes"]) == {
        "dense",
        "hybrid.sources.dense",
    }


class _BlankNameRetriever(_CountingRetriever):
    @property
    def name(self) -> str:
        return "  "


def _valid_documents() -> list[Document]:
    return [Document(id="doc-1", text="alpha beta")]


def _valid_queries() -> list[EvaluationQuery]:
    return [EvaluationQuery(id="q-1", query="alpha", relevant_document_ids={"doc-1"})]


def test_runner_rejects_non_dataset_dataset_argument() -> None:
    with pytest.raises(DatasetValidationError, match="must be an EvaluationDataset"):
        EvaluationRunner(
            documents=_valid_documents(),
            dataset=object(),  # type: ignore[arg-type]
        )


def test_runner_rejects_non_fixed_size_chunker() -> None:
    with pytest.raises(
        ConfigurationError,
        match="must be a FixedSizeChunker or SentenceBoundaryChunker",
    ):
        EvaluationRunner(
            documents=_valid_documents(),
            queries=_valid_queries(),
            chunker=object(),  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("cache_dir", ["", "   "])
def test_runner_rejects_blank_cache_dir(cache_dir: str) -> None:
    with pytest.raises(ConfigurationError, match="cache_dir must not be empty"):
        EvaluationRunner(
            documents=_valid_documents(),
            queries=_valid_queries(),
            cache_dir=cache_dir,
        )


def test_runner_rejects_invalid_cache_dir_type() -> None:
    with pytest.raises(ConfigurationError, match="cache_dir must be a valid path"):
        EvaluationRunner(
            documents=_valid_documents(),
            queries=_valid_queries(),
            cache_dir=123,  # type: ignore[arg-type]
        )


def test_runner_from_typed_config_rejects_non_config() -> None:
    with pytest.raises(ConfigurationError, match="config must be a RetrievalConfig"):
        EvaluationRunner._from_typed_config(object())


@pytest.mark.parametrize(
    "documents",
    [
        {"doc-1"},
        "doc-1",
        [Document(id="doc-1", text="alpha"), "doc-2"],
    ],
)
def test_runner_rejects_invalid_document_collections(
    documents: object,
) -> None:
    with pytest.raises(CorpusValidationError, match="documents"):
        EvaluationRunner(
            documents=documents,  # type: ignore[arg-type]
            queries=_valid_queries(),
        )


def test_runner_rejects_empty_documents() -> None:
    with pytest.raises(CorpusValidationError, match="documents must not be empty"):
        EvaluationRunner(documents=[], queries=_valid_queries())


@pytest.mark.parametrize("seed", [-1, True, "42", 1.5])
def test_runner_rejects_invalid_seed(seed: object) -> None:
    with pytest.raises(ConfigurationError, match="seed must be a non-negative integer"):
        EvaluationRunner(
            documents=_valid_documents(),
            queries=_valid_queries(),
            seed=seed,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("cache_max_bytes", [0, -1024, True, "1024"])
def test_runner_rejects_invalid_cache_max_bytes(cache_max_bytes: object) -> None:
    with pytest.raises(
        ConfigurationError, match="cache_max_bytes must be a positive integer"
    ):
        EvaluationRunner(
            documents=_valid_documents(),
            queries=_valid_queries(),
            cache_max_bytes=cache_max_bytes,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    ("queries", "expected"),
    [
        ({"q-1"}, "queries must be a sequence"),
        ([], "queries must not be empty"),
        (["q-1"], "queries must contain only EvaluationQuery"),
    ],
)
def test_runner_rejects_invalid_query_collections(
    queries: object, expected: str
) -> None:
    with pytest.raises(DatasetValidationError, match=expected):
        EvaluationRunner(
            documents=_valid_documents(),
            queries=queries,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    ("strategies", "expected"),
    [
        ("keyword", "strategies must be a sequence of names"),
        ([], "strategies must not be empty"),
    ],
)
def test_runner_rejects_invalid_strategies(strategies: object, expected: str) -> None:
    with pytest.raises(ConfigurationError, match=expected):
        EvaluationRunner(
            documents=_valid_documents(),
            queries=_valid_queries(),
            strategies=strategies,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    ("retrievers", "expected"),
    [
        ("keyword", "retrievers must be a sequence"),
        ([object()], "must contain only BaseRetriever"),
    ],
)
def test_runner_rejects_invalid_retriever_collections(
    retrievers: object, expected: str
) -> None:
    with pytest.raises(ConfigurationError, match=expected):
        EvaluationRunner(
            documents=_valid_documents(),
            queries=_valid_queries(),
            retrievers=retrievers,  # type: ignore[arg-type]
        )


def test_runner_rejects_blank_retriever_name() -> None:
    with pytest.raises(
        ConfigurationError, match="retriever names must be non-empty strings"
    ):
        EvaluationRunner(
            documents=_valid_documents(),
            queries=_valid_queries(),
            retrievers=[_BlankNameRetriever()],
        )


def test_runner_rejects_duplicate_retriever_names() -> None:
    with pytest.raises(ConfigurationError, match="retriever names must be unique"):
        EvaluationRunner(
            documents=_valid_documents(),
            queries=_valid_queries(),
            retrievers=[_CountingRetriever(), _CountingRetriever()],
        )


class _ContractFailingIndexRetriever(_CountingRetriever):
    @property
    def name(self) -> str:
        return "contract-failing-index"

    def index(self, chunks: Sequence[Chunk]) -> None:
        raise RetrieverContractError("index contract failure")


class _RuntimeFailingIndexRetriever(_CountingRetriever):
    @property
    def name(self) -> str:
        return "runtime-failing-index"

    def index(self, chunks: Sequence[Chunk]) -> None:
        raise RuntimeError("index exploded")


class _EmptyChunker(FixedSizeChunker):
    def chunk(self, documents: Sequence[Document]) -> list[Chunk]:
        return []


def test_runner_propagates_contract_error_from_indexing() -> None:
    runner = EvaluationRunner(
        documents=_valid_documents(),
        queries=_valid_queries(),
        retrievers=[_ContractFailingIndexRetriever()],
    )

    with pytest.raises(RetrieverContractError, match="index contract failure"):
        runner.run()


def test_runner_wraps_unexpected_indexing_error() -> None:
    runner = EvaluationRunner(
        documents=_valid_documents(),
        queries=_valid_queries(),
        retrievers=[_RuntimeFailingIndexRetriever()],
    )

    with pytest.raises(EvaluationError, match="failed during indexing") as captured:
        runner.run()

    assert isinstance(captured.value.__cause__, RuntimeError)


def test_runner_rejects_when_chunking_produces_no_chunks() -> None:
    runner = EvaluationRunner(
        documents=_valid_documents(),
        queries=_valid_queries(),
        chunker=_EmptyChunker(),
    )

    with pytest.raises(
        CorpusValidationError, match="chunking produced no evaluable chunks"
    ):
        runner.run()


def test_runner_propagates_contract_error_from_index_size_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def probe(retriever: BaseRetriever) -> int | None:
        raise RetrieverContractError("size contract failure")

    monkeypatch.setattr(runner_module, "_index_size_bytes", probe)
    runner = EvaluationRunner(
        documents=_valid_documents(),
        queries=_valid_queries(),
        retrievers=[KeywordRetriever()],
    )

    with pytest.raises(RetrieverContractError, match="size contract failure"):
        runner.run()


@pytest.mark.parametrize("size", [-1, True, 2.5])
def test_runner_rejects_invalid_index_size_from_probe(
    monkeypatch: pytest.MonkeyPatch, size: object
) -> None:
    monkeypatch.setattr(runner_module, "_index_size_bytes", lambda retriever: size)
    runner = EvaluationRunner(
        documents=_valid_documents(),
        queries=_valid_queries(),
        retrievers=[KeywordRetriever()],
    )

    with pytest.raises(EvaluationError, match="reported an invalid index size"):
        runner.run()


class _ContractFailingSettingsRetriever(_CountingRetriever):
    @property
    def name(self) -> str:
        return "contract-failing-settings"

    @property
    def settings(self) -> dict[str, object]:  # type: ignore[override]
        raise RetrieverContractError("settings contract failure")


class _RuntimeFailingSettingsRetriever(_CountingRetriever):
    @property
    def name(self) -> str:
        return "runtime-failing-settings"

    @property
    def settings(self) -> dict[str, object]:  # type: ignore[override]
        raise RuntimeError("settings exploded")


class _RecursiveSettingsRetriever(_CountingRetriever):
    @property
    def name(self) -> str:
        return "recursive-settings"

    @property
    def settings(self) -> dict[str, object]:  # type: ignore[override]
        value: dict[str, object] = {}
        value["self"] = value
        return value


class _NonMappingSettingsRetriever(_CountingRetriever):
    @property
    def name(self) -> str:
        return "non-mapping-settings"

    @property
    def settings(self) -> list[str]:  # type: ignore[override]
        return ["not", "a", "mapping"]


class _NonFiniteSettingsRetriever(_CountingRetriever):
    @property
    def name(self) -> str:
        return "non-finite-settings"

    @property
    def settings(self) -> dict[str, object]:  # type: ignore[override]
        return {"scores": [float("inf")]}


class _UnsupportedSettingsRetriever(_CountingRetriever):
    @property
    def name(self) -> str:
        return "unsupported-settings"

    @property
    def settings(self) -> dict[str, object]:  # type: ignore[override]
        return {"callback": object()}


@pytest.mark.parametrize(
    ("retriever", "expected"),
    [
        (_ContractFailingSettingsRetriever(), "settings contract failure"),
        (_RuntimeFailingSettingsRetriever(), "settings could not be read"),
        (_RecursiveSettingsRetriever(), "settings must be JSON-compatible"),
        (_NonMappingSettingsRetriever(), "settings must be a mapping"),
        (_NonFiniteSettingsRetriever(), "must not contain NaN or infinity"),
        (_UnsupportedSettingsRetriever(), "contains unsupported JSON value type"),
    ],
)
def test_runner_rejects_unusable_retriever_settings(
    retriever: BaseRetriever, expected: str
) -> None:
    runner = EvaluationRunner(
        documents=_valid_documents(),
        queries=_valid_queries(),
        retrievers=[retriever],
    )

    with pytest.raises(RetrieverContractError, match=expected):
        runner.run()


def test_runner_manifest_falls_back_when_package_metadata_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing(name: str) -> str:
        raise runner_module.importlib_metadata.PackageNotFoundError(name)

    monkeypatch.setattr(runner_module.importlib_metadata, "version", missing)
    result = EvaluationRunner(
        documents=_valid_documents(),
        queries=_valid_queries(),
        strategies=["keyword"],
    ).run()

    runtime = result.manifest["runtime"]
    assert isinstance(runtime, dict)
    assert runtime["retrieval_lab_version"] == "0.1.0rc1"


def test_optional_dependency_versions_tolerates_missing_dense_package(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing(name: str) -> str:
        raise runner_module.importlib_metadata.PackageNotFoundError(name)

    monkeypatch.setattr(runner_module.importlib_metadata, "version", missing)

    assert runner_module._optional_dependency_versions([DenseRetriever()]) == {}


def test_index_size_bytes_is_none_for_unindexed_dense_retriever() -> None:
    assert runner_module._index_size_bytes(DenseRetriever()) is None


def test_index_size_bytes_counts_a_shared_hybrid_source_once() -> None:
    """Pin the deduplication branch for a source listed twice in a hybrid.

    HybridRetriever validation rejects duplicate source names, so the
    repeated source is set past ``__init__`` to exercise the probe's own
    deduplication.
    """
    keyword = KeywordRetriever()
    keyword.index(
        FixedSizeChunker(size=8, overlap=0).chunk(
            [Document(id="doc-1", text="relevant content")]
        )
    )
    hybrid = HybridRetriever([keyword, BM25Retriever()])
    hybrid._sources = (keyword, keyword)

    size = keyword.index_size_bytes
    assert size is not None and size > 0
    assert runner_module._index_size_bytes(hybrid) == size


def _manifest_kwargs() -> dict[str, object]:
    documents = _valid_documents()
    chunker = FixedSizeChunker()
    return {
        "documents": documents,
        "queries": _valid_queries(),
        "chunks": chunker.chunk(documents),
        "retrievers": [KeywordRetriever()],
        "top_k": (1,),
        "chunker": chunker,
        "relevance_level": "document",
        "relevance_grades_by_query": {"q-1": {"doc-1": 1}},
    }


def test_build_manifest_rejects_mismatched_chunk_hash() -> None:
    kwargs = _manifest_kwargs()
    kwargs["chunk_hash"] = "0" * 64

    with pytest.raises(
        EvaluationError, match="chunk hash changed while building the manifest"
    ):
        runner_module._build_manifest(**kwargs)  # type: ignore[arg-type]


def test_build_manifest_without_runtime_has_no_runtime_section() -> None:
    manifest, run_id = runner_module._build_manifest(**_manifest_kwargs())  # type: ignore[arg-type]

    assert "runtime" not in manifest
    assert len(run_id) == 64


def test_runner_reports_chunk_cache_content_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_read(
        cache_dir: Path, chunk_hash: str, *, max_bytes: int
    ) -> runner_module.CacheRead:
        return runner_module.CacheRead(
            runner_module.CacheStatus.HIT,
            payload=(
                Chunk(
                    id="other",
                    document_id="doc-1",
                    text="different",
                    start_offset=0,
                    end_offset=9,
                    metadata={},
                ),
            ),
        )

    monkeypatch.setattr(runner_module, "read_chunk_artifact", fake_read)
    result = EvaluationRunner(
        documents=_valid_documents(),
        queries=_valid_queries(),
        retrievers=[KeywordRetriever()],
        cache_dir=tmp_path,
    ).run()

    runtime = result.manifest["runtime"]
    assert isinstance(runtime, dict)
    event = runtime["cache_events"][0]  # type: ignore[index]
    assert event["status"] == "corrupt"  # type: ignore[index]
    assert event["reason"] == "chunk content mismatch"  # type: ignore[index]


@pytest.mark.parametrize(
    "status", [runner_module.CacheStatus.MISS, runner_module.CacheStatus.CORRUPT]
)
def test_runner_omits_chunk_cache_reason_when_read_has_none(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    status: runner_module.CacheStatus,
) -> None:
    def fake_read(
        cache_dir: Path, chunk_hash: str, *, max_bytes: int
    ) -> runner_module.CacheRead:
        return runner_module.CacheRead(status)

    monkeypatch.setattr(runner_module, "read_chunk_artifact", fake_read)
    result = EvaluationRunner(
        documents=_valid_documents(),
        queries=_valid_queries(),
        retrievers=[KeywordRetriever()],
        cache_dir=tmp_path,
    ).run()

    runtime = result.manifest["runtime"]
    assert isinstance(runtime, dict)
    event = runtime["cache_events"][0]  # type: ignore[index]
    assert event["status"] == status.value  # type: ignore[index]
    assert "reason" not in event  # type: ignore[operator]
    assert list((tmp_path / "chunks").glob("*.json"))


def test_runner_propagates_chunk_cache_read_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_read(cache_dir: Path, chunk_hash: str, *, max_bytes: int) -> object:
        raise RuntimeError("cache disk gone")

    monkeypatch.setattr(runner_module, "read_chunk_artifact", fake_read)

    with pytest.raises(RuntimeError, match="cache disk gone"):
        EvaluationRunner(
            documents=_valid_documents(),
            queries=_valid_queries(),
            retrievers=[KeywordRetriever()],
            cache_dir=tmp_path,
        ).run()


_EXAMPLES_DIR = Path(__file__).parents[2] / "examples"

_BENCHMARK_CASES = [
    ("beir", "beir-mini", None),
    ("beir", "beir-mini", "test"),
    ("msmarco", "msmarco-mini", None),
    ("msmarco", "msmarco-mini", "train"),
    ("natural_questions", "nq-mini.jsonl", None),
]


def _benchmark_config_path(
    tmp_path: Path,
    *,
    dataset_format: str,
    dataset_path: Path,
    split: str | None = None,
    chunker_type: str = "recursive_characters",
) -> Path:
    lines = [
        "schema_version: 1",
        "corpus:",
        "  chunker:",
        f"    type: {chunker_type}",
        "    size: 512",
        "    overlap: 64",
        "dataset:",
        f"  path: {dataset_path}",
        f"  format: {dataset_format}",
    ]
    if split is not None:
        lines.append(f"  split: {split}")
    lines.extend(
        [
            "retrievers:",
            "  - name: keyword",
            "    type: keyword",
            "evaluation:",
            "  top_k: [1, 3]",
        ]
    )
    config = tmp_path / f"benchmark-{dataset_format}-{split}.yaml"
    config.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return config


def _load_benchmark(
    dataset_format: str, dataset_path: Path, split: str | None
) -> BenchmarkDataset:
    if dataset_format == "beir":
        return load_beir_dataset(dataset_path, split=split or BEIR_DEFAULT_SPLIT)
    if dataset_format == "msmarco":
        return load_msmarco_dataset(dataset_path, split=split or MSMARCO_DEFAULT_SPLIT)
    return load_natural_questions_dataset(dataset_path)


@pytest.mark.parametrize(("dataset_format", "relative_path", "split"), _BENCHMARK_CASES)
def test_config_benchmark_formats_match_direct_loader_runs(
    tmp_path: Path, dataset_format: str, relative_path: str, split: str | None
) -> None:
    dataset_path = _EXAMPLES_DIR / relative_path
    config_path = _benchmark_config_path(
        tmp_path,
        dataset_format=dataset_format,
        dataset_path=dataset_path,
        split=split,
    )
    benchmark = _load_benchmark(dataset_format, dataset_path, split)

    result = EvaluationRunner.from_config(config_path).run()
    direct = EvaluationRunner.from_dataset(
        documents=benchmark.documents,
        dataset=benchmark.dataset,
        retrievers=[KeywordRetriever()],
        top_k=[1, 3],
        excluded_query_ids=benchmark.excluded_query_ids,
    ).run()

    assert result.metrics == direct.metrics
    assert result.run_id == direct.run_id
    assert result.manifest["excluded_query_ids"] == list(benchmark.excluded_query_ids)
    assert direct.manifest["excluded_query_ids"] == list(benchmark.excluded_query_ids)
    assert result.manifest["config"]["dataset"]["format"] == dataset_format  # type: ignore[index]
    expected_split = split
    if expected_split is None:
        expected_split = DEFAULT_SPLIT_BY_FORMAT.get(dataset_format)
    assert result.manifest["config"]["dataset"].get("split") == expected_split  # type: ignore[index, union-attr]


@pytest.mark.parametrize("excluded", [(42,), ("",), ("q1", "q1"), "q1", {"q1"}, 42])
def test_runner_rejects_invalid_excluded_query_ids(
    excluded: object,
) -> None:
    with pytest.raises(ConfigurationError, match="excluded query IDs"):
        EvaluationRunner(
            documents=_valid_documents(),
            queries=_valid_queries(),
            retrievers=[KeywordRetriever()],
            excluded_query_ids=excluded,  # type: ignore[arg-type]
        )


def test_runner_rejects_unencodable_excluded_query_ids_at_construction() -> None:
    with pytest.raises(
        ConfigurationError,
        match=r"excluded_query_ids\[0\] contains text that cannot be encoded as UTF-8",
    ):
        EvaluationRunner(
            documents=_valid_documents(),
            queries=_valid_queries(),
            retrievers=[KeywordRetriever()],
            excluded_query_ids=("\ud800bad",),
        )


def test_runner_rejects_excluded_query_ids_overlapping_queries() -> None:
    with pytest.raises(ConfigurationError, match="must not overlap"):
        EvaluationRunner(
            documents=_valid_documents(),
            queries=_valid_queries(),
            retrievers=[KeywordRetriever()],
            excluded_query_ids=("q-1",),
        )


def test_runner_records_empty_excluded_query_ids() -> None:
    result = EvaluationRunner(
        documents=_valid_documents(),
        queries=_valid_queries(),
        retrievers=[KeywordRetriever()],
        excluded_query_ids=(),
    ).run()

    assert result.manifest["excluded_query_ids"] == []


def test_excluded_query_ids_do_not_change_run_id() -> None:
    without = EvaluationRunner(
        documents=_valid_documents(),
        queries=_valid_queries(),
        retrievers=[KeywordRetriever()],
    ).run()
    with_excluded = EvaluationRunner(
        documents=_valid_documents(),
        queries=_valid_queries(),
        retrievers=[KeywordRetriever()],
        excluded_query_ids=("q-9",),
    ).run()

    assert with_excluded.run_id == without.run_id
    assert with_excluded.manifest["excluded_query_ids"] == ["q-9"]
    assert "excluded_query_ids" not in without.manifest


def test_runner_accepts_large_non_overlapping_excluded_query_id_sets() -> None:
    documents = [
        Document(id=f"doc-{index}", text=f"alpha {index}") for index in range(300)
    ]
    queries = [
        EvaluationQuery(
            id=f"q-{index}",
            query="alpha",
            relevant_document_ids={f"doc-{index}"},
        )
        for index in range(300)
    ]
    excluded = tuple(f"x-{index}" for index in range(300))

    result = EvaluationRunner(
        documents=documents,
        queries=queries,
        retrievers=[KeywordRetriever()],
        excluded_query_ids=excluded,
    ).run()

    assert result.manifest["excluded_query_ids"] == list(excluded)


def test_runner_normalizes_excluded_query_id_list_to_manifest() -> None:
    result = EvaluationRunner(
        documents=_valid_documents(),
        queries=_valid_queries(),
        retrievers=[KeywordRetriever()],
        excluded_query_ids=["q-8", "q-9"],
    ).run()

    assert result.manifest["excluded_query_ids"] == ["q-8", "q-9"]


def test_from_config_typed_natural_questions_with_chunker() -> None:
    from retrieval_lab.config import (
        ChunkerConfig,
        CorpusConfig,
        DatasetConfig,
        EvaluationConfig,
        KeywordRetrieverConfig,
        RetrievalConfig,
    )

    benchmark = load_natural_questions_dataset(_EXAMPLES_DIR / "nq-mini.jsonl")
    config = RetrievalConfig(
        schema_version=1,
        dataset=DatasetConfig(
            path=_EXAMPLES_DIR / "nq-mini.jsonl",
            format="natural_questions",
        ),
        corpus=CorpusConfig(
            include=(), chunker=ChunkerConfig(type="sentence_boundary")
        ),
        retrievers=(KeywordRetrieverConfig(name="keyword"),),
        evaluation=EvaluationConfig(top_k=(1, 3)),
    )

    result = EvaluationRunner.from_config(config).run()

    assert result.manifest["excluded_query_ids"] == list(benchmark.excluded_query_ids)


def test_from_config_without_split_default_raises_configuration_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "retrieval_lab.config.models.default_split_for", lambda _format: None
    )
    config_path = _benchmark_config_path(
        tmp_path,
        dataset_format="beir",
        dataset_path=_EXAMPLES_DIR / "beir-mini",
        split=None,
    )

    with pytest.raises(ConfigurationError, match=r"dataset\.split has no default"):
        EvaluationRunner.from_config(config_path)


def test_from_dataset_rejects_excluded_ids_overlapping_queries() -> None:
    benchmark = load_beir_dataset(_EXAMPLES_DIR / "beir-mini")

    with pytest.raises(ConfigurationError, match="must not overlap"):
        EvaluationRunner.from_dataset(
            documents=benchmark.documents,
            dataset=benchmark.dataset,
            retrievers=[KeywordRetriever()],
            excluded_query_ids=("q1",),
        )


def test_from_config_missing_benchmark_path_raises_dataset_error(
    tmp_path: Path,
) -> None:
    from retrieval_lab import DatasetValidationError
    from retrieval_lab.config import load_config

    config_path = tmp_path / "missing-beir.yaml"
    config_path.write_text(
        "\n".join(
            [
                "schema_version: 1",
                "dataset:",
                f"  path: {tmp_path / 'missing-dir'}",
                "  format: beir",
                "retrievers:",
                "  - name: keyword",
                "    type: keyword",
                "evaluation:",
                "  top_k: [1, 3]",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(DatasetValidationError):
        EvaluationRunner.from_config(load_config(config_path))


def test_config_benchmark_with_quality_gate_and_cache_dir(tmp_path: Path) -> None:
    config_path = tmp_path / "beir-gated.yaml"
    config_path.write_text(
        "\n".join(
            [
                "schema_version: 1",
                "experiment:",
                f"  cache_dir: {tmp_path / 'cache'}",
                "dataset:",
                f"  path: {_EXAMPLES_DIR / 'beir-mini'}",
                "  format: beir",
                "retrievers:",
                "  - name: keyword",
                "    type: keyword",
                "evaluation:",
                "  top_k: [1, 3]",
                "quality_gates:",
                "  - retriever: keyword",
                "    metric: recall@1",
                "    min_value: 0.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    result = EvaluationRunner.from_config(config_path).run()

    assert result.manifest["excluded_query_ids"] == ["q3"]
    assert result.manifest["config"]["quality_gates"]  # type: ignore[index]


@pytest.mark.parametrize(
    ("dataset_format", "relative_path", "expected_queries"),
    [("beir", "beir-mini", 2), ("msmarco", "msmarco-mini", 2)],
)
def test_from_config_typed_default_split_matches_loader_default(
    dataset_format: str, relative_path: str, expected_queries: int
) -> None:
    from retrieval_lab.config import (
        CorpusConfig,
        DatasetConfig,
        EvaluationConfig,
        KeywordRetrieverConfig,
        RetrievalConfig,
    )

    config = RetrievalConfig(
        schema_version=1,
        dataset=DatasetConfig(
            path=_EXAMPLES_DIR / relative_path,
            format=dataset_format,  # type: ignore[arg-type]
        ),
        corpus=CorpusConfig(),
        retrievers=(KeywordRetrieverConfig(name="keyword"),),
        evaluation=EvaluationConfig(top_k=(1, 3)),
    )

    result = EvaluationRunner.from_config(config).run()

    assert len(result.query_results["keyword"]) == expected_queries


def test_config_msmarco_non_default_split_matches_direct_loader(
    tmp_path: Path,
) -> None:
    source = _EXAMPLES_DIR / "msmarco-mini"
    dataset_dir = tmp_path / "msmarco-dev"
    dataset_dir.mkdir()
    (dataset_dir / "collection.tsv").write_bytes(
        (source / "collection.tsv").read_bytes()
    )
    (dataset_dir / "queries.dev.tsv").write_bytes(
        (source / "queries.train.tsv").read_bytes()
    )
    (dataset_dir / "qrels.dev.tsv").write_bytes(
        (source / "qrels.train.tsv").read_bytes()
    )
    config_path = _benchmark_config_path(
        tmp_path,
        dataset_format="msmarco",
        dataset_path=dataset_dir,
        split="dev",
    )
    benchmark = load_msmarco_dataset(dataset_dir, split="dev")

    result = EvaluationRunner.from_config(config_path).run()
    direct = EvaluationRunner.from_dataset(
        documents=benchmark.documents,
        dataset=benchmark.dataset,
        retrievers=[KeywordRetriever()],
        top_k=[1, 3],
        excluded_query_ids=benchmark.excluded_query_ids,
    ).run()

    assert result.metrics == direct.metrics
    assert result.run_id == direct.run_id
    assert result.manifest["config"]["dataset"]["split"] == "dev"  # type: ignore[index]
    assert result.manifest["excluded_query_ids"] == list(benchmark.excluded_query_ids)


def test_config_benchmark_run_applies_configured_chunker(tmp_path: Path) -> None:
    dataset_path = _EXAMPLES_DIR / "beir-mini"
    config_path = _benchmark_config_path(
        tmp_path,
        dataset_format="beir",
        dataset_path=dataset_path,
        chunker_type="sentence_boundary",
    )
    benchmark = _load_benchmark("beir", dataset_path, None)

    result = EvaluationRunner.from_config(config_path).run()
    direct = EvaluationRunner.from_dataset(
        documents=benchmark.documents,
        dataset=benchmark.dataset,
        retrievers=[KeywordRetriever()],
        top_k=[1, 3],
        chunker=SentenceBoundaryChunker(size=512, overlap=64),
    ).run()

    assert result.metrics == direct.metrics
    assert result.run_id == direct.run_id
    assert result.manifest["chunking"]["type"] == "sentence_boundary"  # type: ignore[index]
