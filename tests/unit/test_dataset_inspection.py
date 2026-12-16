import pytest

from retrieval_lab import (
    DatasetInspectionIssue,
    DatasetInspectionReport,
    Document,
    EvaluationDataset,
    EvaluationQuery,
    inspect_dataset,
)
from retrieval_lab.domain import Chunk
from retrieval_lab.exceptions import DatasetValidationError


def _dataset(*queries: EvaluationQuery) -> EvaluationDataset:
    return EvaluationDataset(list(queries))


def test_inspect_dataset_detects_normalized_duplicate_queries() -> None:
    dataset = _dataset(
        EvaluationQuery(
            "q-1",
            "\uff21\uff37\uff33  Secrets",
            relevant_document_ids={"doc-1"},
        ),
        EvaluationQuery(
            "q-2",
            "aws secrets",
            relevant_document_ids={"doc-2"},
        ),
    )

    report = inspect_dataset(dataset)

    assert isinstance(report, DatasetInspectionReport)
    assert report.has_issues
    duplicate = report.issues[0]
    assert duplicate.code == "duplicate_query_text"
    assert duplicate.query_ids == ("q-1", "q-2")


def test_inspect_dataset_detects_relevance_concentration() -> None:
    dataset = _dataset(
        *[
            EvaluationQuery(
                f"q-{index}",
                f"query {index}",
                relevant_document_ids={"shared" if index < 4 else "other"},
            )
            for index in range(5)
        ]
    )

    report = inspect_dataset(dataset, relevance_concentration_threshold=0.5)

    concentration = next(
        issue for issue in report.issues if issue.code == "relevance_concentration"
    )
    assert concentration.relevance_ids == ("shared",)
    assert report.max_relevance_share == pytest.approx(0.8)


def test_inspect_dataset_detects_verbatim_query_in_positive_document() -> None:
    query = EvaluationQuery(
        "q-1",
        "AWS Secrets Manager の設定方法",
        relevant_document_ids={"doc-1"},
    )
    dataset = _dataset(query)
    documents = [
        Document(
            "doc-1",
            "ここでは AWS Secrets Manager の設定方法 を説明します。",
        )
    ]

    report = inspect_dataset(dataset, documents=documents)

    issue = next(
        item for item in report.issues if item.code == "verbatim_query_in_relevant_text"
    )
    assert issue.query_ids == ("q-1",)
    assert issue.relevance_ids == ("doc-1",)


def test_inspect_dataset_skips_verbatim_check_without_corpus() -> None:
    dataset = _dataset(
        EvaluationQuery(
            "q-1",
            "this is a sufficiently long query",
            relevant_document_ids={"doc-1"},
        )
    )

    report = inspect_dataset(dataset)

    assert all(
        issue.code != "verbatim_query_in_relevant_text" for issue in report.issues
    )


def test_inspect_dataset_supports_chunk_level_corpus() -> None:
    query = EvaluationQuery(
        "q-1",
        "sufficiently long chunk query",
        relevant_chunk_ids={"chunk-1"},
    )
    dataset = EvaluationDataset([query], relevance_level="chunk")
    chunks = [
        Chunk(
            "chunk-1",
            "doc-1",
            "sufficiently long chunk query",
            0,
            29,
        )
    ]

    report = inspect_dataset(dataset, chunks=chunks)

    assert any(
        issue.code == "verbatim_query_in_relevant_text" for issue in report.issues
    )


def test_inspection_report_to_dict_is_json_compatible() -> None:
    dataset = _dataset(EvaluationQuery("q-1", "query", relevant_document_ids={"doc-1"}))

    payload = inspect_dataset(dataset).to_dict()

    assert payload["query_count"] == 1
    assert payload["unique_relevance_id_count"] == 1
    assert isinstance(payload["issues"], list)


@pytest.mark.parametrize("value", [0, -0.1, 1.1, float("inf"), True, "0.5", 10**400])
def test_inspect_dataset_rejects_invalid_concentration_threshold(
    value: object,
) -> None:
    dataset = _dataset(EvaluationQuery("q-1", "query", relevant_document_ids={"doc-1"}))

    with pytest.raises(DatasetValidationError, match="threshold"):
        inspect_dataset(
            dataset,
            relevance_concentration_threshold=value,  # type: ignore[arg-type]
        )


def test_inspect_dataset_rejects_non_dataset() -> None:
    with pytest.raises(DatasetValidationError, match="must be an EvaluationDataset"):
        inspect_dataset(object())  # type: ignore[arg-type]


def test_inspect_dataset_skips_concentration_below_min_queries() -> None:
    dataset = _dataset(
        *[
            EvaluationQuery(
                f"q-{index}",
                f"query {index}",
                relevant_document_ids={"shared"},
            )
            for index in range(3)
        ]
    )

    report = inspect_dataset(dataset)

    assert report.max_relevance_share == pytest.approx(1.0)
    assert all(issue.code != "relevance_concentration" for issue in report.issues)


def test_inspect_dataset_reports_no_concentration_when_shares_are_low() -> None:
    dataset = _dataset(
        *[
            EvaluationQuery(
                f"q-{index}",
                f"query {index}",
                relevant_document_ids={f"doc-{index}"},
            )
            for index in range(5)
        ]
    )

    report = inspect_dataset(dataset)

    assert report.max_relevance_share == pytest.approx(0.2)
    assert all(issue.code != "relevance_concentration" for issue in report.issues)


def test_inspect_dataset_verbatim_check_continues_past_non_matching_query() -> None:
    dataset = _dataset(
        EvaluationQuery(
            "q-1",
            "a long query that appears nowhere",
            relevant_document_ids={"doc-1"},
        ),
        EvaluationQuery(
            "q-2",
            "a long query that does appear here",
            relevant_document_ids={"doc-2"},
        ),
    )
    documents = [
        Document("doc-1", "completely unrelated content"),
        Document("doc-2", "prefix a long query that does appear here suffix"),
    ]

    report = inspect_dataset(dataset, documents=documents)

    verbatim = [
        issue
        for issue in report.issues
        if issue.code == "verbatim_query_in_relevant_text"
    ]
    assert len(verbatim) == 1
    assert verbatim[0].query_ids == ("q-2",)


def test_inspect_dataset_skips_verbatim_check_for_chunk_dataset_without_chunks() -> (
    None
):
    dataset = EvaluationDataset(
        [
            EvaluationQuery(
                "q-1",
                "sufficiently long chunk query",
                relevant_chunk_ids={"chunk-1"},
            )
        ],
        relevance_level="chunk",
    )

    report = inspect_dataset(dataset)

    assert all(
        issue.code != "verbatim_query_in_relevant_text" for issue in report.issues
    )


def test_inspect_dataset_skips_verbatim_check_for_short_queries() -> None:
    dataset = _dataset(EvaluationQuery("q-1", "short", relevant_document_ids={"doc-1"}))
    documents = [Document("doc-1", "a short text")]

    report = inspect_dataset(dataset, documents=documents)

    assert all(
        issue.code != "verbatim_query_in_relevant_text" for issue in report.issues
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_queries_for_concentration": 1},
        {"min_queries_for_concentration": True},
        {"min_queries_for_concentration": 2.5},
        {"min_verbatim_query_characters": 0},
        {"min_verbatim_query_characters": False},
        {"min_verbatim_query_characters": True},
        {"min_verbatim_query_characters": 2.5},
    ],
)
def test_inspect_dataset_rejects_invalid_integer_limits(
    kwargs: dict[str, object],
) -> None:
    dataset = _dataset(EvaluationQuery("q-1", "query", relevant_document_ids={"doc-1"}))

    with pytest.raises(DatasetValidationError, match="inspection limit"):
        inspect_dataset(dataset, **kwargs)  # type: ignore[arg-type]


def test_inspect_dataset_validates_supplied_corpus_ids() -> None:
    dataset = _dataset(
        EvaluationQuery(
            "q-1",
            "this query is long enough",
            relevant_document_ids={"missing"},
        )
    )

    with pytest.raises(DatasetValidationError, match="missing"):
        inspect_dataset(dataset, documents=[Document("doc-1", "text")])


def test_inspection_issue_direct_construction_round_trips_to_dict() -> None:
    issue = DatasetInspectionIssue(
        code="duplicate_query_text",
        message="duplicates found",
        query_ids=["q-1", "q-2"],  # type: ignore[arg-type]
        relevance_ids=["doc-1"],  # type: ignore[arg-type]
    )
    report = DatasetInspectionReport(
        query_count=2,
        unique_relevance_id_count=3,
        max_relevance_share=1,
        issues=[issue],  # type: ignore[arg-type]
    )

    assert issue.query_ids == ("q-1", "q-2")
    assert issue.relevance_ids == ("doc-1",)
    assert report.issues == (issue,)
    assert report.max_relevance_share == 1.0
    assert report.to_dict() == {
        "query_count": 2,
        "unique_relevance_id_count": 3,
        "max_relevance_share": 1.0,
        "issues": [
            {
                "code": "duplicate_query_text",
                "message": "duplicates found",
                "query_ids": ["q-1", "q-2"],
                "relevance_ids": ["doc-1"],
            }
        ],
    }


def test_inspection_issue_rejects_bogus_code() -> None:
    with pytest.raises(DatasetValidationError, match="code"):
        DatasetInspectionIssue(code="bogus", message="m")  # type: ignore[arg-type]


@pytest.mark.parametrize("code", [[], {}, 123, None])
def test_inspection_issue_rejects_non_string_code(code: object) -> None:
    with pytest.raises(DatasetValidationError, match="code"):
        DatasetInspectionIssue(code=code, message="m")  # type: ignore[arg-type]


@pytest.mark.parametrize("message", ["", "   ", "\ud800bad", 123, None])
def test_inspection_issue_rejects_invalid_message(message: object) -> None:
    with pytest.raises(DatasetValidationError):
        DatasetInspectionIssue(
            code="duplicate_query_text",
            message=message,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"query_ids": "q1"},
        {"query_ids": ("\ud800bad",)},
        {"query_ids": ("",)},
        {"query_ids": (123,)},
        {"query_ids": 123},
        {"relevance_ids": "doc-1"},
        {"relevance_ids": ("\ud800bad",)},
        {"relevance_ids": ("  ",)},
    ],
)
def test_inspection_issue_rejects_invalid_id_sequences(
    kwargs: dict[str, object],
) -> None:
    with pytest.raises(DatasetValidationError):
        DatasetInspectionIssue(
            code="duplicate_query_text",
            message="m",
            **kwargs,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"query_count": -1},
        {"query_count": True},
        {"query_count": 1.5},
        {"unique_relevance_id_count": -2},
        {"unique_relevance_id_count": False},
        {"max_relevance_share": float("nan")},
        {"max_relevance_share": float("inf")},
        {"max_relevance_share": -0.1},
        {"max_relevance_share": 99.0},
        {"max_relevance_share": True},
        {"max_relevance_share": "0.5"},
    ],
)
def test_inspection_report_rejects_invalid_fields(
    kwargs: dict[str, object],
) -> None:
    base: dict[str, object] = {
        "query_count": 1,
        "unique_relevance_id_count": 1,
        "max_relevance_share": 0.5,
        "issues": (),
    }
    base.update(kwargs)

    with pytest.raises(DatasetValidationError):
        DatasetInspectionReport(**base)  # type: ignore[arg-type]


class _UnhashableStr(str):
    __hash__ = None  # type: ignore[assignment]


class _ListSubclass(list):
    pass


class _CaseInsensitiveStr(str):
    __hash__ = str.__hash__

    def __eq__(self, other: object) -> bool:
        return str(self).lower() == str(other).lower()


class _RaisingEqStr(str):
    __hash__ = str.__hash__

    def __eq__(self, other: object) -> bool:
        raise RuntimeError("boom")


def test_inspection_issue_rejects_case_insensitive_code_subclass() -> None:
    with pytest.raises(DatasetValidationError, match="code"):
        DatasetInspectionIssue(
            code=_CaseInsensitiveStr("DUPLICATE_QUERY_TEXT"),  # type: ignore[arg-type]
            message="m",
        )


class _SelfStrSubclass(str):
    __hash__ = str.__hash__

    def __str__(self) -> str:
        return self

    def __eq__(self, other: object) -> bool:
        return True


def test_inspection_issue_rejects_self_str_code_subclass() -> None:
    with pytest.raises(DatasetValidationError, match="code"):
        DatasetInspectionIssue(
            code=_SelfStrSubclass("bogus"),  # type: ignore[arg-type]
            message="m",
        )


def test_inspection_issue_normalizes_raising_eq_code_subclass() -> None:
    issue = DatasetInspectionIssue(
        code=_RaisingEqStr("duplicate_query_text"),  # type: ignore[arg-type]
        message="m",
    )

    assert issue.code == "duplicate_query_text"
    assert type(issue.code) is str


def test_inspection_issue_rejects_unhashable_code_subclass() -> None:
    with pytest.raises(DatasetValidationError, match="code"):
        DatasetInspectionIssue(
            code=_UnhashableStr("bogus"),  # type: ignore[arg-type]
            message="m",
        )


def test_inspection_report_rejects_huge_range_issues_without_materializing() -> None:
    with pytest.raises(DatasetValidationError, match="issues"):
        DatasetInspectionReport(
            query_count=1,
            unique_relevance_id_count=1,
            max_relevance_share=0.5,
            issues=range(10**30),  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("issues", ["x", ("x",), (None,), 123])
def test_inspection_report_rejects_non_issue_elements(issues: object) -> None:
    with pytest.raises(DatasetValidationError, match="issues"):
        DatasetInspectionReport(
            query_count=1,
            unique_relevance_id_count=1,
            max_relevance_share=0.5,
            issues=issues,  # type: ignore[arg-type]
        )


def test_inspection_issue_rejects_multidimensional_memoryview_ids() -> None:
    view = memoryview(b"abcd").cast("B", (2, 2))

    with pytest.raises(DatasetValidationError):
        DatasetInspectionIssue(
            code="duplicate_query_text",
            message="m",
            query_ids=view,  # type: ignore[arg-type]
        )


def test_inspection_report_rejects_multidimensional_memoryview_issues() -> None:
    view = memoryview(b"abcd").cast("B", (2, 2))

    with pytest.raises(DatasetValidationError, match="issues"):
        DatasetInspectionReport(
            query_count=1,
            unique_relevance_id_count=1,
            max_relevance_share=0.5,
            issues=view,  # type: ignore[arg-type]
        )


def _malformed_unicode_array() -> object:
    import array

    values = array.array("u")
    if values.itemsize == 2:
        import sys

        values.frombytes((0xD800).to_bytes(2, sys.byteorder))
    else:
        values.frombytes(b"\xff" * 4)
    return values


def test_inspection_issue_rejects_malformed_unicode_array_ids() -> None:
    with pytest.raises(DatasetValidationError):
        DatasetInspectionIssue(
            code="duplicate_query_text",
            message="m",
            query_ids=_malformed_unicode_array(),  # type: ignore[arg-type]
        )


def test_inspection_report_rejects_malformed_unicode_array_issues() -> None:
    with pytest.raises(DatasetValidationError, match="issues"):
        DatasetInspectionReport(
            query_count=1,
            unique_relevance_id_count=1,
            max_relevance_share=0.5,
            issues=_malformed_unicode_array(),  # type: ignore[arg-type]
        )


def test_inspection_report_rejects_weakref_proxy_issues() -> None:
    import weakref

    issue = DatasetInspectionIssue(code="duplicate_query_text", message="m")

    with pytest.raises(DatasetValidationError, match="issues"):
        DatasetInspectionReport(
            query_count=1,
            unique_relevance_id_count=1,
            max_relevance_share=0.5,
            issues=(weakref.proxy(issue),),
        )


def test_inspection_report_rejects_class_spoofing_issue() -> None:
    from unittest.mock import Mock

    spoofed = Mock(spec=DatasetInspectionIssue)

    with pytest.raises(DatasetValidationError, match="issues"):
        DatasetInspectionReport(
            query_count=1,
            unique_relevance_id_count=1,
            max_relevance_share=0.5,
            issues=(spoofed,),
        )


def test_inspection_constructors_reject_expired_weakref_proxies() -> None:
    import weakref

    code_holder = _CaseInsensitiveStr("duplicate_query_text")
    ids_holder = _ListSubclass(["q-1"])
    issues_holder = _ListSubclass(
        [DatasetInspectionIssue(code="duplicate_query_text", message="m")]
    )
    code_proxy = weakref.proxy(code_holder)
    ids_proxy = weakref.proxy(ids_holder)
    issues_proxy = weakref.proxy(issues_holder)
    del code_holder, ids_holder, issues_holder

    with pytest.raises(DatasetValidationError):
        DatasetInspectionIssue(code=code_proxy, message="m")  # type: ignore[arg-type]
    with pytest.raises(DatasetValidationError):
        DatasetInspectionIssue(
            code="duplicate_query_text",
            message="m",
            query_ids=ids_proxy,  # type: ignore[arg-type]
        )
    with pytest.raises(DatasetValidationError, match="issues"):
        DatasetInspectionReport(
            query_count=1,
            unique_relevance_id_count=1,
            max_relevance_share=0.5,
            issues=issues_proxy,  # type: ignore[arg-type]
        )


class _SpoofedClassSet(set):
    @property
    def __class__(self) -> type:  # type: ignore[override]
        return list


def test_inspection_issue_rejects_class_spoofed_unordered_ids() -> None:
    with pytest.raises(DatasetValidationError):
        DatasetInspectionIssue(
            code="duplicate_query_text",
            message="m",
            query_ids=_SpoofedClassSet({"q-1"}),  # type: ignore[arg-type]
        )


def test_inspection_report_rejects_class_spoofed_unordered_issues() -> None:
    issue = DatasetInspectionIssue(code="duplicate_query_text", message="m")

    with pytest.raises(DatasetValidationError, match="issues"):
        DatasetInspectionReport(
            query_count=1,
            unique_relevance_id_count=1,
            max_relevance_share=0.5,
            issues=_SpoofedClassSet({issue}),  # type: ignore[arg-type]
        )


def test_inspection_report_allows_more_relevance_ids_than_queries() -> None:
    report = DatasetInspectionReport(
        query_count=1,
        unique_relevance_id_count=5,
        max_relevance_share=0.0,
        issues=(),
    )

    assert report.unique_relevance_id_count == 5
    assert not report.has_issues
