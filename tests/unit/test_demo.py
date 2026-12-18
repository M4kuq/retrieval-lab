import math
import re
from collections.abc import Sequence

import pytest

from retrieval_lab import (
    BaseRetriever,
    Chunk,
    DemoComparison,
    SearchResult,
    compare_retrievers_for_query,
    retrieval_metric_explanations,
)
from retrieval_lab.demo import DemoRetrieverView, DemoSearchHit
from retrieval_lab.evaluation.engine import METRIC_NAMES
from retrieval_lab.exceptions import EvaluationError, RetrieverContractError


class StubRetriever(BaseRetriever):
    def __init__(
        self,
        name: str,
        results: list[SearchResult] | None = None,
        error: Exception | None = None,
    ) -> None:
        self._name = name
        self._results = [] if results is None else results
        self._error = error

    @property
    def name(self) -> str:
        return self._name

    def index(self, chunks: Sequence[Chunk]) -> None:
        return None

    def search(self, query: str, top_k: int) -> list[SearchResult]:
        if self._error is not None:
            raise self._error
        return self._results


class SequenceClock:
    def __init__(self, *values: float) -> None:
        self._values = iter(values)

    def __call__(self) -> float:
        return next(self._values)


def _result(
    chunk_id: str = "chunk-1",
    *,
    rank: int = 1,
    document_id: str = "doc-1",
    score: float = 1.0,
) -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        document_id=document_id,
        text=f"text for {chunk_id}",
        score=score,
        rank=rank,
        metadata={"category": "demo"},
    )


def test_compare_retrievers_for_query_preserves_order_and_latency() -> None:
    comparison = compare_retrievers_for_query(
        [StubRetriever("first", [_result()]), StubRetriever("second", [])],
        "query",
        top_k=3,
        clock=SequenceClock(10.0, 10.002, 20.0, 20.005),
    )

    assert isinstance(comparison, DemoComparison)
    assert comparison.query == "query"
    assert comparison.top_k == 3
    assert [view.retriever for view in comparison.views] == ["first", "second"]
    assert comparison.views[0].latency_ms == pytest.approx(2.0)
    assert comparison.views[1].latency_ms == pytest.approx(5.0)
    assert comparison.views[0].results[0].metadata == {"category": "demo"}
    payload = comparison.to_dict()
    assert payload["query"] == "query"
    assert payload["views"][0]["results"][0]["chunk_id"] == "chunk-1"


def test_demo_hit_metadata_is_defensively_copied() -> None:
    metadata = {"category": "before"}
    source = SearchResult("chunk-1", "doc-1", "text", 1.0, 1, metadata)
    comparison = compare_retrievers_for_query(
        [StubRetriever("stub", [source])],
        "query",
        clock=SequenceClock(1.0, 1.0),
    )
    metadata["category"] = "after"

    assert comparison.views[0].results[0].metadata["category"] == "before"
    with pytest.raises(TypeError):
        comparison.views[0].results[0].metadata["category"] = "mutated"  # type: ignore[index]


@pytest.mark.parametrize("query", ["", "   ", None, 1])
def test_compare_rejects_invalid_query(query: object) -> None:
    with pytest.raises(EvaluationError, match="query"):
        compare_retrievers_for_query(
            [StubRetriever("stub")],
            query,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("top_k", [0, -1, True, 1.5])
def test_compare_rejects_invalid_top_k(top_k: object) -> None:
    with pytest.raises(EvaluationError, match="top_k"):
        compare_retrievers_for_query(
            [StubRetriever("stub")],
            "query",
            top_k=top_k,  # type: ignore[arg-type]
        )


def test_compare_requires_nonempty_retriever_sequence() -> None:
    with pytest.raises(EvaluationError, match="must not be empty"):
        compare_retrievers_for_query([], "query")


@pytest.mark.parametrize("retrievers", ["stub", 42])
def test_compare_rejects_non_sequence_retrievers(retrievers: object) -> None:
    with pytest.raises(EvaluationError, match="must be a sequence"):
        compare_retrievers_for_query(
            retrievers,  # type: ignore[arg-type]
            "query",
        )


def test_demo_search_hit_rejects_non_search_result() -> None:
    with pytest.raises(RetrieverContractError, match="SearchResult"):
        DemoSearchHit.from_result(object())  # type: ignore[arg-type]


def test_compare_rejects_non_retriever_item() -> None:
    with pytest.raises(EvaluationError, match="BaseRetriever"):
        compare_retrievers_for_query([object()], "query")  # type: ignore[list-item]


def test_compare_rejects_duplicate_retriever_names() -> None:
    with pytest.raises(EvaluationError, match="unique"):
        compare_retrievers_for_query(
            [StubRetriever("same"), StubRetriever("same")], "query"
        )


def test_compare_rejects_empty_retriever_name() -> None:
    with pytest.raises(RetrieverContractError, match="name"):
        compare_retrievers_for_query([StubRetriever("")], "query")


def test_compare_rejects_non_callable_clock() -> None:
    with pytest.raises(EvaluationError, match="clock"):
        compare_retrievers_for_query(
            [StubRetriever("stub")],
            "query",
            clock=1,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("value", [math.inf, math.nan, "bad"])
def test_compare_rejects_invalid_clock_value(value: object) -> None:
    with pytest.raises(EvaluationError, match="finite"):
        compare_retrievers_for_query(
            [StubRetriever("stub")],
            "query",
            clock=lambda: value,  # type: ignore[return-value]
        )


def test_compare_rejects_clock_moving_backwards() -> None:
    with pytest.raises(EvaluationError, match="backwards"):
        compare_retrievers_for_query(
            [StubRetriever("stub")],
            "query",
            clock=SequenceClock(2.0, 1.0),
        )


def test_compare_wraps_unexpected_retriever_error() -> None:
    with pytest.raises(RetrieverContractError, match="boom") as captured:
        compare_retrievers_for_query(
            [StubRetriever("stub", error=RuntimeError("boom"))],
            "query",
            clock=SequenceClock(1.0),
        )

    assert isinstance(captured.value.__cause__, RuntimeError)


def test_compare_preserves_retrieval_lab_contract_error() -> None:
    error = RetrieverContractError("not indexed")
    with pytest.raises(RetrieverContractError, match="not indexed") as captured:
        compare_retrievers_for_query(
            [StubRetriever("stub", error=error)],
            "query",
            clock=SequenceClock(1.0),
        )

    assert captured.value is error


def test_compare_requires_list_results() -> None:
    retriever = StubRetriever("stub")
    retriever._results = ()  # type: ignore[assignment]

    with pytest.raises(RetrieverContractError, match="list"):
        compare_retrievers_for_query(
            [retriever], "query", clock=SequenceClock(1.0, 1.0)
        )


def test_compare_rejects_more_than_top_k_results() -> None:
    with pytest.raises(RetrieverContractError, match="more than top_k"):
        compare_retrievers_for_query(
            [StubRetriever("stub", [_result("a", rank=1), _result("b", rank=2)])],
            "query",
            top_k=1,
            clock=SequenceClock(1.0, 1.0),
        )


def test_compare_rejects_non_search_result() -> None:
    retriever = StubRetriever("stub")
    retriever._results = [object()]  # type: ignore[list-item]

    with pytest.raises(RetrieverContractError, match="SearchResult"):
        compare_retrievers_for_query(
            [retriever], "query", clock=SequenceClock(1.0, 1.0)
        )


def test_compare_rejects_noncontiguous_rank() -> None:
    with pytest.raises(RetrieverContractError, match="contiguous"):
        compare_retrievers_for_query(
            [StubRetriever("stub", [_result(rank=2)])],
            "query",
            clock=SequenceClock(1.0, 1.0),
        )


def test_compare_rejects_duplicate_chunk_ids() -> None:
    with pytest.raises(RetrieverContractError, match="duplicate chunk ID"):
        compare_retrievers_for_query(
            [
                StubRetriever(
                    "stub",
                    [_result("same", rank=1), _result("same", rank=2)],
                )
            ],
            "query",
            top_k=2,
            clock=SequenceClock(1.0, 1.0),
        )


def _hit(**overrides: object) -> DemoSearchHit:
    values: dict[str, object] = {
        "document_id": "doc-1",
        "chunk_id": "chunk-1",
        "text": "text",
        "score": 1.0,
        "rank": 1,
        "metadata": {"category": "demo"},
    }
    values.update(overrides)
    return DemoSearchHit(**values)  # type: ignore[arg-type]


@pytest.mark.parametrize("field", ["document_id", "chunk_id", "text"])
def test_demo_search_hit_rejects_unencodable_string_fields(field: str) -> None:
    message = f"DemoSearchHit.{field} contains text that cannot be encoded as UTF-8"
    with pytest.raises(EvaluationError, match=rf"^{re.escape(message)}$"):
        _hit(**{field: "\ud800bad"})


@pytest.mark.parametrize("field", ["document_id", "chunk_id", "text"])
@pytest.mark.parametrize("value", ["", "   ", None, 1])
def test_demo_search_hit_rejects_empty_or_non_string_fields(
    field: str, value: object
) -> None:
    message = f"DemoSearchHit.{field} must be a non-empty string"
    with pytest.raises(EvaluationError, match=rf"^{re.escape(message)}$"):
        _hit(**{field: value})


def test_demo_search_hit_accepts_non_ascii_text() -> None:
    hit = _hit(document_id="文書-1", chunk_id="断片-1", text="日本語のテキスト")

    assert hit.document_id == "文書-1"
    assert hit.text == "日本語のテキスト"


@pytest.mark.parametrize("score", [math.nan, math.inf, -math.inf, "1.0", True, None])
def test_demo_search_hit_rejects_non_finite_score(score: object) -> None:
    with pytest.raises(EvaluationError, match="score must be a finite number"):
        _hit(score=score)


@pytest.mark.parametrize("rank", [0, -1, True, 1.5, "1"])
def test_demo_search_hit_rejects_non_positive_rank(rank: object) -> None:
    with pytest.raises(EvaluationError, match="rank must be a positive integer"):
        _hit(rank=rank)


def test_demo_search_hit_rejects_unencodable_metadata_value() -> None:
    with pytest.raises(EvaluationError, match="cannot be encoded as UTF-8"):
        _hit(metadata={"category": "\ud800bad"})


def test_demo_search_hit_rejects_unencodable_metadata_key() -> None:
    with pytest.raises(EvaluationError, match="cannot be encoded as UTF-8"):
        _hit(metadata={"\ud800bad": "demo"})


@pytest.mark.parametrize(
    "metadata",
    [{"score": math.nan}, {"score": math.inf}, {"nested": ["\ud800bad"]}],
)
def test_demo_search_hit_rejects_invalid_metadata_values(
    metadata: dict[str, object],
) -> None:
    with pytest.raises(EvaluationError, match="metadata"):
        _hit(metadata=metadata)


def test_demo_search_hit_rejects_non_mapping_metadata() -> None:
    with pytest.raises(EvaluationError, match="metadata must be a mapping"):
        _hit(metadata=[("category", "demo")])


def test_demo_search_hit_metadata_is_defensively_copied() -> None:
    metadata = {"category": "before", "tags": ["a"]}
    hit = _hit(metadata=metadata)
    metadata["category"] = "after"
    metadata["tags"].append("b")  # type: ignore[attr-defined]

    assert hit.metadata == {"category": "before", "tags": ["a"]}
    with pytest.raises(TypeError):
        hit.metadata["category"] = "mutated"  # type: ignore[index]


def test_demo_search_hit_from_result_normalizes_validated_result() -> None:
    hit = DemoSearchHit.from_result(_result())

    assert hit.document_id == "doc-1"
    assert hit.chunk_id == "chunk-1"
    assert hit.text == "text for chunk-1"
    assert hit.score == 1.0
    assert hit.rank == 1
    assert hit.metadata == {"category": "demo"}


def test_demo_retriever_view_rejects_unencodable_retriever() -> None:
    message = (
        "DemoRetrieverView.retriever contains text that cannot be encoded as UTF-8"
    )
    with pytest.raises(EvaluationError, match=rf"^{re.escape(message)}$"):
        DemoRetrieverView(retriever="\ud800bad", latency_ms=1.0, results=())


@pytest.mark.parametrize("retriever", ["", "   ", None, 1])
def test_demo_retriever_view_rejects_empty_retriever(retriever: object) -> None:
    with pytest.raises(EvaluationError, match="retriever must be a non-empty string"):
        DemoRetrieverView(
            retriever=retriever,  # type: ignore[arg-type]
            latency_ms=1.0,
            results=(),
        )


@pytest.mark.parametrize(
    "latency_ms", [math.nan, math.inf, -math.inf, -1.0, "1.0", True, False]
)
def test_demo_retriever_view_rejects_invalid_latency(latency_ms: object) -> None:
    with pytest.raises(EvaluationError, match="latency_ms must be finite and >= 0"):
        DemoRetrieverView(
            retriever="stub",
            latency_ms=latency_ms,  # type: ignore[arg-type]
            results=(),
        )


def test_demo_retriever_view_normalizes_results_sequence() -> None:
    view = DemoRetrieverView(retriever="stub", latency_ms=1, results=[_hit()])  # type: ignore[arg-type]

    assert view.latency_ms == 1.0
    assert isinstance(view.results, tuple)
    assert view.results[0].chunk_id == "chunk-1"


def test_demo_retriever_view_accepts_zero_latency() -> None:
    view = DemoRetrieverView(retriever="stub", latency_ms=0.0, results=())

    assert view.latency_ms == 0.0


@pytest.mark.parametrize("results", ["hit", "", b"", 42, None])
def test_demo_retriever_view_rejects_non_sequence_results(results: object) -> None:
    with pytest.raises(EvaluationError, match="results must be a sequence"):
        DemoRetrieverView(
            retriever="stub",
            latency_ms=1.0,
            results=results,  # type: ignore[arg-type]
        )


def test_demo_retriever_view_rejects_non_hit_results() -> None:
    with pytest.raises(EvaluationError, match=r"results\[0\] must be a DemoSearchHit"):
        DemoRetrieverView(
            retriever="stub",
            latency_ms=1.0,
            results=(object(),),  # type: ignore[arg-type]
        )


def test_demo_comparison_rejects_unencodable_query() -> None:
    message = "query contains text that cannot be encoded as UTF-8"
    with pytest.raises(EvaluationError, match=rf"^{re.escape(message)}$"):
        DemoComparison(query="\ud800bad", top_k=5, views=())


@pytest.mark.parametrize("query", ["", "   ", None, 1])
def test_demo_comparison_rejects_empty_query(query: object) -> None:
    with pytest.raises(EvaluationError, match=r"^query must be a non-empty string$"):
        DemoComparison(query=query, top_k=5, views=())  # type: ignore[arg-type]


@pytest.mark.parametrize("top_k", [0, -1, True, 1.5, "5"])
def test_demo_comparison_rejects_non_positive_top_k(top_k: object) -> None:
    with pytest.raises(EvaluationError, match="top_k must be a positive integer"):
        DemoComparison(query="query", top_k=top_k, views=())  # type: ignore[arg-type]


def test_demo_comparison_normalizes_views_sequence() -> None:
    view = DemoRetrieverView(retriever="stub", latency_ms=1.0, results=())
    comparison = DemoComparison(query="query", top_k=5, views=[view])  # type: ignore[arg-type]

    assert isinstance(comparison.views, tuple)
    assert comparison.views[0].retriever == "stub"


@pytest.mark.parametrize("views", ["view", "", b"", 42, None])
def test_demo_comparison_rejects_non_sequence_views(views: object) -> None:
    with pytest.raises(EvaluationError, match="views must be a sequence"):
        DemoComparison(query="query", top_k=5, views=views)  # type: ignore[arg-type]


def test_demo_comparison_rejects_non_view_items() -> None:
    message = r"views\[0\] must be a DemoRetrieverView"
    with pytest.raises(EvaluationError, match=message):
        DemoComparison(query="query", top_k=5, views=(object(),))  # type: ignore[arg-type]


def test_demo_comparison_accepts_non_ascii_query() -> None:
    comparison = DemoComparison(query="日本語の質問", top_k=5, views=())

    assert comparison.query == "日本語の質問"


def test_metric_explanations_cover_public_retrieval_metrics() -> None:
    explanations = retrieval_metric_explanations()

    assert set(explanations) == set(METRIC_NAMES)
    assert set(explanations) == {
        "ap",
        "dcg",
        "err",
        "f1",
        "hit_rate",
        "mrr",
        "ndcg",
        "precision",
        "r_precision",
        "rbp",
        "recall",
    }
    assert "MAP" in explanations["ap"]
    assert all(explanations.values())
    with pytest.raises(TypeError):
        explanations["new"] = "value"  # type: ignore[index]
