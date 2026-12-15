from collections import UserString
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from retrieval_lab.datasets import EvaluationDataset, validate_dataset
from retrieval_lab.domain import Chunk, Document, EvaluationQuery
from retrieval_lab.exceptions import CorpusValidationError, DatasetValidationError


def _write(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8")
    return path


def test_from_jsonl_preserves_grades_answer_metadata_and_is_immutable(
    tmp_path: Path,
) -> None:
    source = _write(
        tmp_path / "evaluation.jsonl",
        '{"query_id":"q-1","query":"再設定方法は?",'
        '"relevant":[{"id":"doc-2","relevance":1},'
        '{"id":"doc-1","relevance":3}],'
        '"reference_answer":"設定画面から行う。",'
        '"metadata":{"category":"how-to"}}\n',
    )

    dataset = EvaluationDataset.from_jsonl(source)

    assert isinstance(dataset.queries, tuple)
    assert dataset.relevance_level == "document"
    assert dataset.queries[0].relevant_document_ids == frozenset({"doc-1", "doc-2"})
    assert dataset.queries[0].metadata == {"category": "how-to"}
    assert dataset.relevance_for("q-1") == {"doc-1": 3, "doc-2": 1}
    assert dataset.reference_answer_for("q-1") == "設定画面から行う。"
    with pytest.raises(TypeError):
        dataset.relevance_grades_by_query["q-1"]["doc-1"] = 9  # type: ignore[index]
    with pytest.raises(FrozenInstanceError):
        dataset.relevance_level = "chunk"  # type: ignore[misc]


def test_to_jsonl_is_deterministic_and_round_trips(tmp_path: Path) -> None:
    dataset = EvaluationDataset(
        [
            EvaluationQuery(
                "q-2",
                "別の質問",
                relevant_document_ids={"doc-1"},
                metadata={"tags": ["b", "a"], "score": 1.5},
            ),
            EvaluationQuery(
                "q-1",
                "再設定方法は?",
                relevant_document_ids={"doc-2", "doc-1"},
            ),
        ],
        relevance_grades_by_query={
            "q-2": {"doc-1": 1},
            "q-1": {"doc-2": 1, "doc-1": 3},
        },
        reference_answers_by_query={"q-1": "設定画面から行う。"},
    )

    content = dataset.to_jsonl()

    assert content == (
        '{"metadata":{"score":1.5,"tags":["b","a"]},"query":"別の質問",'
        '"query_id":"q-2","relevant":[{"id":"doc-1","relevance":1}]}\n'
        '{"query":"再設定方法は?","query_id":"q-1",'
        '"reference_answer":"設定画面から行う。",'
        '"relevant":[{"id":"doc-1","relevance":3},'
        '{"id":"doc-2","relevance":1}]}\n'
    )
    assert content == dataset.to_jsonl()

    loaded = EvaluationDataset.from_jsonl(_write(tmp_path / "round.jsonl", content))

    assert loaded.queries == dataset.queries
    assert loaded.relevance_level == dataset.relevance_level
    assert loaded.relevance_grades_by_query == dataset.relevance_grades_by_query
    assert loaded.reference_answers_by_query == dataset.reference_answers_by_query
    assert loaded.to_jsonl() == content


def test_to_jsonl_round_trips_chunk_relevance(tmp_path: Path) -> None:
    dataset = EvaluationDataset(
        [EvaluationQuery("q-1", "query", relevant_chunk_ids={"chunk-2", "chunk-1"})],
        relevance_level="chunk",
        relevance_grades_by_query={"q-1": {"chunk-2": 2, "chunk-1": 1}},
    )

    loaded = EvaluationDataset.from_jsonl(
        _write(tmp_path / "chunks.jsonl", dataset.to_jsonl()),
        relevance_level="chunk",
    )

    assert loaded.queries == dataset.queries
    assert loaded.relevance_grades_by_query == dataset.relevance_grades_by_query
    assert loaded.to_jsonl() == dataset.to_jsonl()


def test_to_jsonl_matches_finalized_draft_serialization() -> None:
    from retrieval_lab.dataset_authoring import DatasetDraft, DraftQuery

    draft = DatasetDraft(
        [
            DraftQuery(
                id="q-1",
                query="query",
                relevance={"doc-2": 1, "doc-1": 3},
                reference_answer="answer",
                metadata={"category": "how-to"},
            )
        ]
    )

    assert draft.finalize().to_jsonl() == draft.to_jsonl()


def test_draft_serialization_escapes_unicode_line_boundaries(
    tmp_path: Path,
) -> None:
    from retrieval_lab.dataset_authoring import DatasetDraft, DraftQuery

    draft = DatasetDraft(
        [DraftQuery(id="q-1", query="first\u2028second", relevance={"doc-1": 1})]
    )

    assert draft.finalize().to_jsonl() == draft.to_jsonl()
    loaded = EvaluationDataset.from_jsonl(
        _write(tmp_path / "draft.jsonl", draft.to_jsonl())
    )
    assert loaded.queries[0].query == "first\u2028second"


def test_draft_to_jsonl_rejects_unencodable_mutated_metadata() -> None:
    from retrieval_lab.dataset_authoring import DatasetDraft, DraftQuery

    draft_query = DraftQuery(
        id="q-1", query="query", relevance={"doc-1": 1}, metadata={"tags": ["a"]}
    )
    draft = DatasetDraft([draft_query])
    draft_query.metadata["tags"].append("\ud800")  # type: ignore[attr-defined]

    with pytest.raises(DatasetValidationError, match="cannot be encoded as UTF-8"):
        draft.to_jsonl()


def test_draft_to_jsonl_rejects_cyclic_metadata() -> None:
    from retrieval_lab.dataset_authoring import DatasetDraft, DraftQuery

    draft_query = DraftQuery(
        id="q-1", query="query", relevance={"doc-1": 1}, metadata={"tags": ["a"]}
    )
    draft = DatasetDraft([draft_query])
    tags = draft_query.metadata["tags"]
    tags.append(tags)  # type: ignore[attr-defined]

    with pytest.raises(DatasetValidationError, match="cyclic"):
        draft.to_jsonl()


def test_save_jsonl_creates_parents_and_round_trips(tmp_path: Path) -> None:
    dataset = EvaluationDataset(
        [EvaluationQuery("q-1", "query", relevant_document_ids={"doc-1"})]
    )
    target = tmp_path / "nested" / "evaluation.jsonl"

    saved = dataset.save_jsonl(target)

    assert saved == target
    assert target.read_text(encoding="utf-8") == dataset.to_jsonl()
    assert EvaluationDataset.from_jsonl(target).to_jsonl() == dataset.to_jsonl()


def test_to_jsonl_escapes_unicode_line_boundaries_and_round_trips(
    tmp_path: Path,
) -> None:
    dataset = EvaluationDataset(
        [
            EvaluationQuery(
                "q-1",
                "first\u2028second\u2029third\u0085fourth",
                relevant_document_ids={"doc-1"},
            )
        ]
    )

    content = dataset.to_jsonl()

    assert len(content.splitlines()) == 1
    loaded = EvaluationDataset.from_jsonl(_write(tmp_path / "esc.jsonl", content))
    assert loaded.queries == dataset.queries
    assert loaded.to_jsonl() == content


def test_to_jsonl_normalizes_decomposed_text_like_the_loader(
    tmp_path: Path,
) -> None:
    dataset = EvaluationDataset(
        [
            EvaluationQuery(
                "q-e\u0301",
                "cafe\u0301",
                relevant_document_ids={"doc-e\u0301"},
            )
        ]
    )

    loaded = EvaluationDataset.from_jsonl(
        _write(tmp_path / "nfc.jsonl", dataset.to_jsonl())
    )

    assert loaded.queries[0].id == "q-é"
    assert loaded.queries[0].query == "café"
    assert loaded.to_jsonl() == dataset.to_jsonl()


def test_to_jsonl_rejects_query_ids_colliding_after_nfc_normalization() -> None:
    dataset = EvaluationDataset(
        [
            EvaluationQuery("q-é", "one", relevant_document_ids={"doc-1"}),
            EvaluationQuery("q-e\u0301", "two", relevant_document_ids={"doc-1"}),
        ]
    )

    with pytest.raises(DatasetValidationError, match="NFC"):
        dataset.to_jsonl()


def test_to_jsonl_rejects_relevance_ids_colliding_after_nfc_normalization() -> None:
    dataset = EvaluationDataset(
        [
            EvaluationQuery(
                "q-1",
                "query",
                relevant_document_ids={"doc-é", "doc-e\u0301"},
            )
        ],
        relevance_grades_by_query={"q-1": {"doc-é": 1, "doc-e\u0301": 2}},
    )

    with pytest.raises(DatasetValidationError, match="NFC"):
        dataset.to_jsonl()


def test_to_jsonl_rejects_ids_outside_the_selected_relevance_level() -> None:
    dataset = EvaluationDataset(
        [
            EvaluationQuery(
                "q-1",
                "query",
                relevant_document_ids={"doc-1"},
                relevant_chunk_ids={"chunk-1"},
            )
        ]
    )

    with pytest.raises(DatasetValidationError, match="cannot represent"):
        dataset.to_jsonl()


def test_to_jsonl_keeps_json_escaped_control_characters_on_one_line(
    tmp_path: Path,
) -> None:
    dataset = EvaluationDataset(
        [
            EvaluationQuery(
                "q-1",
                "first\x0bsecond\x1cthird",
                relevant_document_ids={"doc-1"},
            )
        ]
    )

    content = dataset.to_jsonl()

    assert len(content.splitlines()) == 1
    loaded = EvaluationDataset.from_jsonl(_write(tmp_path / "ctl.jsonl", content))
    assert loaded.queries == dataset.queries


def test_to_jsonl_sorts_nested_metadata_keys(tmp_path: Path) -> None:
    dataset = EvaluationDataset(
        [
            EvaluationQuery(
                "q-1",
                "query",
                relevant_document_ids={"doc-1"},
                metadata={"z": {"b": 1, "a": 2}, "カテゴリ": "how-to"},
            )
        ]
    )

    content = dataset.to_jsonl()

    assert '"metadata":{"z":{"a":2,"b":1},"カテゴリ":"how-to"}' in content
    loaded = EvaluationDataset.from_jsonl(_write(tmp_path / "meta.jsonl", content))
    assert loaded.queries == dataset.queries


def test_save_jsonl_overwrites_existing_file(tmp_path: Path) -> None:
    dataset = EvaluationDataset([_query()])
    target = _write(tmp_path / "evaluation.jsonl", "stale\n")

    dataset.save_jsonl(target)

    assert target.read_text(encoding="utf-8") == dataset.to_jsonl()


def test_save_jsonl_validates_before_creating_directories(tmp_path: Path) -> None:
    dataset = EvaluationDataset(
        [
            EvaluationQuery(
                "q-1",
                "query",
                relevant_document_ids={"doc-1"},
                relevant_chunk_ids={"chunk-1"},
            )
        ]
    )
    target = tmp_path / "nested" / "evaluation.jsonl"

    with pytest.raises(DatasetValidationError, match="cannot represent"):
        dataset.save_jsonl(target)
    assert not (tmp_path / "nested").exists()


def test_save_jsonl_rejects_directory_path(tmp_path: Path) -> None:
    dataset = EvaluationDataset([_query()])

    with pytest.raises(DatasetValidationError):
        dataset.save_jsonl(tmp_path)


def test_save_jsonl_preserves_unrelated_temporary_file(tmp_path: Path) -> None:
    dataset = EvaluationDataset([_query()])
    unrelated = tmp_path / ".evaluation.jsonl.tmp"
    unrelated.write_text("keep me", encoding="utf-8")

    dataset.save_jsonl(tmp_path / "evaluation.jsonl")

    assert unrelated.read_text(encoding="utf-8") == "keep me"


def test_to_jsonl_rejects_non_finite_metadata_introduced_by_mutation() -> None:
    query = EvaluationQuery(
        "q-1",
        "query",
        relevant_document_ids={"doc-1"},
        metadata={"tags": ["a"]},
    )
    dataset = EvaluationDataset([query])
    query.metadata["tags"].append(float("nan"))  # type: ignore[attr-defined]

    with pytest.raises(DatasetValidationError, match="NaN or infinity"):
        dataset.to_jsonl()


def test_to_jsonl_wraps_unserializable_grade_as_dataset_error() -> None:
    import sys

    dataset = EvaluationDataset(
        [EvaluationQuery("q-1", "query", relevant_document_ids={"doc-1"})],
        relevance_grades_by_query={"q-1": {"doc-1": 10**5000}},
    )

    limit = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(1000)
    try:
        with pytest.raises(DatasetValidationError, match="strict JSON"):
            dataset.to_jsonl()
    finally:
        sys.set_int_max_str_digits(limit)


@pytest.mark.parametrize("mutated", [{1: "v"}, {"a", "b"}, float("inf")])
def test_to_jsonl_revalidates_metadata_mutated_after_construction(
    mutated: object,
) -> None:
    query = EvaluationQuery(
        "q-1",
        "query",
        relevant_document_ids={"doc-1"},
        metadata={"tags": ["a"]},
    )
    dataset = EvaluationDataset([query])
    query.metadata["tags"].append(mutated)  # type: ignore[attr-defined]

    with pytest.raises(DatasetValidationError):
        dataset.to_jsonl()


def test_to_jsonl_rejects_cyclic_metadata_introduced_by_mutation() -> None:
    query = EvaluationQuery(
        "q-1",
        "query",
        relevant_document_ids={"doc-1"},
        metadata={"tags": ["a"]},
    )
    dataset = EvaluationDataset([query])
    tags = query.metadata["tags"]
    tags.append(tags)  # type: ignore[attr-defined]

    with pytest.raises(DatasetValidationError, match="cyclic"):
        dataset.to_jsonl()


def test_to_jsonl_rejects_text_that_is_not_utf8_encodable() -> None:
    query = EvaluationQuery("q-1", "text", relevant_document_ids={"doc-1"})
    object.__setattr__(query, "query", "bad\ud800text")
    dataset = EvaluationDataset([query])

    with pytest.raises(DatasetValidationError, match="cannot be encoded as UTF-8"):
        dataset.to_jsonl()


def test_from_jsonl_rejects_lone_surrogate_query_text_with_location(
    tmp_path: Path,
) -> None:
    source = _write(
        tmp_path / "evaluation.jsonl",
        '{"query_id":"q-1","query":"bad\\ud800text",'
        '"relevant":[{"id":"doc-1","relevance":1}]}\n',
    )

    with pytest.raises(DatasetValidationError) as excinfo:
        EvaluationDataset.from_jsonl(source)

    message = str(excinfo.value)
    assert "cannot be encoded as UTF-8" in message
    assert f"{source}:1:" in message


def test_from_jsonl_rejects_lone_surrogate_reference_answer(
    tmp_path: Path,
) -> None:
    source = _write(
        tmp_path / "evaluation.jsonl",
        '{"query_id":"q-1","query":"question",'
        '"relevant":[{"id":"doc-1","relevance":1}],'
        '"reference_answer":"bad\\ud800answer"}\n',
    )

    with pytest.raises(DatasetValidationError) as excinfo:
        EvaluationDataset.from_jsonl(source)

    message = str(excinfo.value)
    assert "cannot be encoded as UTF-8" in message
    assert f"{source}:1:" in message


def test_dataset_rejects_lone_surrogate_reference_answer() -> None:
    query = EvaluationQuery("q-1", "question", relevant_document_ids={"doc-1"})

    with pytest.raises(DatasetValidationError, match="cannot be encoded as UTF-8"):
        EvaluationDataset(
            [query],
            reference_answers_by_query={"q-1": "bad\ud800answer"},
        )


def test_save_jsonl_rejects_unencodable_dataset_before_creating_directories(
    tmp_path: Path,
) -> None:
    query = EvaluationQuery("q-1", "text", relevant_document_ids={"doc-1"})
    object.__setattr__(query, "query", "bad\ud800text")
    dataset = EvaluationDataset([query])
    target = tmp_path / "nested" / "evaluation.jsonl"

    with pytest.raises(DatasetValidationError, match="cannot be encoded as UTF-8"):
        dataset.save_jsonl(target)
    assert not (tmp_path / "nested").exists()


def test_to_jsonl_rejects_relevance_ids_colliding_across_queries() -> None:
    dataset = EvaluationDataset(
        [
            EvaluationQuery("q-1", "one", relevant_document_ids={"doc-é"}),
            EvaluationQuery("q-2", "two", relevant_document_ids={"doc-e\u0301"}),
        ]
    )

    with pytest.raises(DatasetValidationError, match="NFC"):
        dataset.to_jsonl()


def test_save_jsonl_supports_near_limit_file_names(tmp_path: Path) -> None:
    dataset = EvaluationDataset([_query()])
    target = tmp_path / ("a" * 249 + ".jsonl")

    dataset.save_jsonl(target)

    assert target.read_text(encoding="utf-8") == dataset.to_jsonl()


def test_save_jsonl_rejects_non_path_argument() -> None:
    dataset = EvaluationDataset([_query()])

    with pytest.raises(DatasetValidationError, match="cannot prepare dataset path"):
        dataset.save_jsonl(123)  # type: ignore[arg-type]


def test_save_jsonl_wraps_write_failure(tmp_path: Path) -> None:
    dataset = EvaluationDataset([_query()])
    target = tmp_path / "evaluation.jsonl"
    target.mkdir()

    with pytest.raises(DatasetValidationError, match="cannot write dataset"):
        dataset.save_jsonl(target)
    assert list(tmp_path.glob("*.tmp")) == []


def test_from_jsonl_supports_chunk_relevance_and_optional_answer(
    tmp_path: Path,
) -> None:
    source = _write(
        tmp_path / "evaluation.jsonl",
        '{"query_id":"q-1","query":"query",'
        '"relevant":[{"id":"chunk-1","relevance":2}]}\n',
    )

    dataset = EvaluationDataset.from_jsonl(source, relevance_level="chunk")

    assert dataset.queries[0].relevant_chunk_ids == frozenset({"chunk-1"})
    assert dataset.queries[0].relevant_document_ids == frozenset()
    assert dataset.reference_answer_for("q-1") is None


def test_constructor_adds_default_binary_grades() -> None:
    query = EvaluationQuery("q-1", "query", relevant_document_ids={"doc-1"})

    dataset = EvaluationDataset([query])

    assert dataset.relevance_grades_by_query == {"q-1": {"doc-1": 1}}


def test_constructor_rejects_duplicate_query_ids() -> None:
    query = EvaluationQuery("q-1", "query", relevant_document_ids={"doc-1"})

    with pytest.raises(DatasetValidationError, match="unique"):
        EvaluationDataset([query, query])


def test_constructor_requires_relevance_at_selected_level() -> None:
    query = EvaluationQuery("q-1", "query", relevant_chunk_ids={"chunk-1"})

    with pytest.raises(DatasetValidationError, match="document relevance"):
        EvaluationDataset([query], relevance_level="document")

    document_only = EvaluationQuery("q-2", "query", relevant_document_ids={"doc-1"})

    with pytest.raises(DatasetValidationError, match="chunk relevance"):
        EvaluationDataset([document_only], relevance_level="chunk")


@pytest.mark.parametrize("level", ["documents", "", 1, None])
def test_constructor_rejects_invalid_relevance_level(level: object) -> None:
    query = EvaluationQuery("q-1", "query", relevant_document_ids={"doc-1"})

    with pytest.raises(DatasetValidationError, match="relevance_level"):
        EvaluationDataset([query], relevance_level=level)  # type: ignore[arg-type]


def test_constructor_requires_grade_mapping_to_match_positive_ids() -> None:
    query = EvaluationQuery("q-1", "query", relevant_document_ids={"doc-1"})

    with pytest.raises(DatasetValidationError, match="exactly match"):
        EvaluationDataset(
            [query],
            relevance_grades_by_query={"q-1": {"other": 1}},
        )


@pytest.mark.parametrize("identifier", ["", "  ", 1])
def test_constructor_rejects_non_positive_grade_ids_as_mismatch(
    identifier: object,
) -> None:
    query = EvaluationQuery("q-1", "query", relevant_document_ids={"doc-1"})

    with pytest.raises(DatasetValidationError, match="exactly match"):
        EvaluationDataset(
            [query],
            relevance_grades_by_query={"q-1": {identifier: 1}},  # type: ignore[dict-item]
        )


def test_constructor_rejects_string_equal_non_string_grade_id() -> None:
    query = EvaluationQuery("q-1", "query", relevant_document_ids={"doc-1"})

    with pytest.raises(DatasetValidationError, match="must be non-empty"):
        EvaluationDataset(
            [query],
            relevance_grades_by_query={"q-1": {UserString("doc-1"): 1}},  # type: ignore[dict-item]
        )


@pytest.mark.parametrize("grade", [True, False, 0, -1, 1.5, "2"])
def test_constructor_rejects_invalid_relevance_grade(grade: object) -> None:
    query = EvaluationQuery("q-1", "query", relevant_document_ids={"doc-1"})

    with pytest.raises(DatasetValidationError, match="integer >= 1"):
        EvaluationDataset(
            [query],
            relevance_grades_by_query={"q-1": {"doc-1": grade}},  # type: ignore[dict-item]
        )


def test_document_level_validation_accepts_complete_corpus() -> None:
    query = EvaluationQuery("q-1", "query", relevant_document_ids={"doc-1"})
    dataset = EvaluationDataset([query])

    assert dataset.validate(documents=[Document("doc-1", "text")]) is None


def test_document_level_validation_reports_all_missing_gold_ids() -> None:
    query = EvaluationQuery(
        "q-1",
        "query",
        relevant_document_ids={"missing-1", "missing-2"},
    )
    dataset = EvaluationDataset([query])

    with pytest.raises(DatasetValidationError, match="missing-1, missing-2"):
        validate_dataset(dataset, documents=[Document("doc-1", "text")])


def test_chunk_level_validation_uses_chunk_ids() -> None:
    query = EvaluationQuery("q-1", "query", relevant_chunk_ids={"chunk-1"})
    dataset = EvaluationDataset([query], relevance_level="chunk")
    chunk = Chunk("chunk-1", "doc-1", "text", 0, 4)

    assert dataset.validate(chunks=[chunk]) is None


def test_validation_rejects_empty_and_duplicate_corpus_records() -> None:
    query = EvaluationQuery("q-1", "query", relevant_document_ids={"doc-1"})
    dataset = EvaluationDataset([query])
    document = Document("doc-1", "text")

    with pytest.raises(CorpusValidationError, match="must not be empty"):
        dataset.validate(documents=[])
    with pytest.raises(CorpusValidationError, match="duplicate document ID"):
        dataset.validate(documents=[document, document])


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("", "must not be empty"),
        ("{broken}\n", "invalid JSON"),
        ("[]\n", "must be a JSON object"),
        (
            '{"query_id":"q","query":"x","relevant":[],"extra":1}\n',
            "unknown=['extra']",
        ),
        (
            '{"query_id":"q","query":"x","relevant":[]}\n',
            "non-empty array",
        ),
        (
            '{"query_id":"q","query":"x","relevant":[{"id":"doc","relevance":true}]}\n',
            "booleans",
        ),
        (
            '{"query_id":"q","query":"x","relevant":'
            '[{"id":"doc","relevance":1},{"id":"doc","relevance":2}]}\n',
            "duplicate relevant ID",
        ),
    ],
)
def test_from_jsonl_wraps_schema_errors_with_path_and_line(
    tmp_path: Path,
    content: str,
    message: str,
) -> None:
    source = _write(tmp_path / "bad.jsonl", content)

    with pytest.raises(DatasetValidationError) as captured:
        EvaluationDataset.from_jsonl(source)

    assert f"{source}:1:" in str(captured.value)
    assert message in str(captured.value)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (
            '{"query_id":"q-1","query":" ",'
            '"relevant":[{"id":"doc-1","relevance":1}]}\n',
            "query must be a non-empty string",
        ),
        (
            '{"query_id":"q-1","query":"x","relevant":[{"id":" ","relevance":1}]}\n',
            "relevant[0].id must be a non-empty string",
        ),
        (
            '{"query_id":"q-1","query":"x","relevant":['
            '{"id":"é","relevance":1},{"id":"é","relevance":2}]}\n',
            "duplicate relevant ID",
        ),
    ],
)
def test_from_jsonl_rejects_records_the_query_constructor_would_reject(
    tmp_path: Path, content: str, message: str
) -> None:
    source = _write(tmp_path / "bad.jsonl", content)

    with pytest.raises(DatasetValidationError) as captured:
        EvaluationDataset.from_jsonl(source)

    assert f"{source}:1:" in str(captured.value)
    assert message in str(captured.value)


def test_from_jsonl_normalizes_str_subclass_relevance_level(tmp_path: Path) -> None:
    class FirstComparisonOnlyStr(str):
        def __init__(self, *_args: object) -> None:
            self.comparisons = 0

        def __eq__(self, other: object) -> bool:
            self.comparisons += 1
            return self.comparisons == 1

        __hash__ = str.__hash__

    source = _write(
        tmp_path / "evaluation.jsonl",
        '{"query_id":"q-1","query":"x","relevant":[{"id":"doc-1","relevance":1}]}\n',
    )

    dataset = EvaluationDataset.from_jsonl(
        source,
        relevance_level=FirstComparisonOnlyStr("document"),  # type: ignore[arg-type]
    )

    assert type(dataset.relevance_level) is str
    assert dataset.relevance_level == "document"
    assert dataset.queries[0].relevant_document_ids == frozenset({"doc-1"})


def test_from_jsonl_rejects_duplicate_query_id_on_later_line(tmp_path: Path) -> None:
    record = (
        '{"query_id":"q-1","query":"query","relevant":[{"id":"doc-1","relevance":1}]}\n'
    )
    source = _write(tmp_path / "duplicate.jsonl", record + record)

    with pytest.raises(DatasetValidationError, match=r":2: duplicate query_id"):
        EvaluationDataset.from_jsonl(source)


def test_from_jsonl_rejects_non_utf8_with_source_line(tmp_path: Path) -> None:
    source = tmp_path / "bad.jsonl"
    source.write_bytes(b'{"query_id":"q"}\n\xff')

    with pytest.raises(DatasetValidationError, match=r":2:.*UTF-8"):
        EvaluationDataset.from_jsonl(source)


def test_from_jsonl_normalizes_identifiers_and_text_to_nfc(tmp_path: Path) -> None:
    source = _write(
        tmp_path / "evaluation.jsonl",
        '{"query_id":"q-e\u0301","query":"cafe\u0301",'
        '"relevant":[{"id":"doc-e\u0301","relevance":1}]}\n',
    )

    dataset = EvaluationDataset.from_jsonl(source)

    assert dataset.queries[0].id == "q-é"
    assert dataset.queries[0].query == "café"
    assert dataset.queries[0].relevant_document_ids == {"doc-é"}


def test_unknown_query_lookup_uses_package_exception() -> None:
    query = EvaluationQuery("q-1", "query", relevant_document_ids={"doc-1"})
    dataset = EvaluationDataset([query])

    with pytest.raises(DatasetValidationError, match="unknown query_id"):
        dataset.relevance_for("missing")
    with pytest.raises(DatasetValidationError, match="unknown query_id"):
        dataset.reference_answer_for("missing")


def _query() -> EvaluationQuery:
    return EvaluationQuery("q-1", "query", relevant_document_ids={"doc-1"})


@pytest.mark.parametrize(
    ("queries", "expected"),
    [
        ("q-1", "queries must be a sequence"),
        ([], "queries must not be empty"),
        ([object()], "must be an EvaluationQuery"),
    ],
)
def test_constructor_rejects_invalid_query_collections(
    queries: object, expected: str
) -> None:
    with pytest.raises(DatasetValidationError, match=expected):
        EvaluationDataset(queries)  # type: ignore[arg-type]


def test_validate_dataset_rejects_non_dataset() -> None:
    with pytest.raises(DatasetValidationError, match="must be an EvaluationDataset"):
        validate_dataset(object())  # type: ignore[arg-type]


def test_constructor_rejects_non_mapping_grades() -> None:
    with pytest.raises(DatasetValidationError, match="must be a mapping"):
        EvaluationDataset(
            [_query()],
            relevance_grades_by_query=[("q-1", {"doc-1": 1})],  # type: ignore[arg-type]
        )


def test_constructor_rejects_grade_keys_that_do_not_match_queries() -> None:
    with pytest.raises(DatasetValidationError, match="must exactly match query IDs"):
        EvaluationDataset(
            [_query()],
            relevance_grades_by_query={"q-2": {"doc-1": 1}},
        )


def test_constructor_rejects_non_mapping_per_query_grades() -> None:
    with pytest.raises(DatasetValidationError, match="must be a mapping"):
        EvaluationDataset(
            [_query()],
            relevance_grades_by_query={"q-1": "doc-1"},  # type: ignore[dict-item]
        )


@pytest.mark.parametrize(
    ("answers", "expected"),
    [
        ("answer", "must be a mapping"),
        ({"q-2": "answer"}, "unknown query IDs"),
        ({"q-1": "   "}, "must be non-empty"),
    ],
)
def test_constructor_rejects_invalid_reference_answers(
    answers: object, expected: str
) -> None:
    with pytest.raises(DatasetValidationError, match=expected):
        EvaluationDataset(
            [_query()],
            reference_answers_by_query=answers,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, "documents are required"),
        ({"documents": "doc-1"}, "documents must be a sequence"),
        ({"documents": [object()]}, r"documents\[0\] must be a Document"),
    ],
)
def test_validation_rejects_invalid_corpus_arguments(
    kwargs: dict[str, object], expected: str
) -> None:
    dataset = EvaluationDataset([_query()])

    with pytest.raises(CorpusValidationError, match=expected):
        dataset.validate(**kwargs)  # type: ignore[arg-type]


def test_from_jsonl_rejects_non_path_argument() -> None:
    with pytest.raises(DatasetValidationError, match="must be a string or Path"):
        EvaluationDataset.from_jsonl(123)  # type: ignore[arg-type]


def test_from_jsonl_rejects_directory_path(tmp_path: Path) -> None:
    with pytest.raises(DatasetValidationError, match="dataset path is not a file"):
        EvaluationDataset.from_jsonl(tmp_path)


def test_from_jsonl_wraps_path_inspection_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _write(tmp_path / "evaluation.jsonl", "{}\n")

    def failing_is_file(self: Path) -> bool:
        raise OSError("inspection denied")

    monkeypatch.setattr(Path, "is_file", failing_is_file)

    with pytest.raises(DatasetValidationError, match="cannot inspect dataset path"):
        EvaluationDataset.from_jsonl(source)


def test_from_jsonl_wraps_read_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _write(tmp_path / "evaluation.jsonl", "{}\n")

    def failing_read_bytes(self: Path) -> bytes:
        raise OSError("read denied")

    monkeypatch.setattr(Path, "read_bytes", failing_read_bytes)

    with pytest.raises(DatasetValidationError, match="cannot read dataset"):
        EvaluationDataset.from_jsonl(source)


def test_from_jsonl_rejects_blank_line_between_records(tmp_path: Path) -> None:
    source = _write(
        tmp_path / "evaluation.jsonl",
        '{"query_id":"q-1","query":"one","relevant":[{"id":"d","relevance":1}]}\n'
        "\n"
        '{"query_id":"q-2","query":"two","relevant":[{"id":"d","relevance":1}]}\n',
    )

    with pytest.raises(
        DatasetValidationError, match="blank lines are not valid JSONL records"
    ):
        EvaluationDataset.from_jsonl(source)


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        (
            '{"query_id":"q-1","query_id":"q-1","query":"x",'
            '"relevant":[{"id":"d","relevance":1}]}',
            "duplicate JSON key 'query_id'",
        ),
        (
            '{"query_id":"q-1","query":"x","relevant":[{"id":"d","relevance":1}],'
            '"metadata":{"score":NaN}}',
            "non-standard JSON constant 'NaN'",
        ),
        (
            '{"query_id":5,"query":"x","relevant":[{"id":"d","relevance":1}]}',
            "query_id must be a non-empty string",
        ),
        (
            '{"query_id":"q-1","query":"x","relevant":["doc-1"]}',
            r"relevant\[0\] must be an object",
        ),
        (
            '{"query_id":"q-1","query":"x","relevant":[{"id":"d"}]}',
            r"relevant\[0\] fields are invalid",
        ),
        (
            '{"query_id":"q-1","query":"x","relevant":[{"id":"d","relevance":1}],'
            '"metadata":"text"}',
            "metadata",
        ),
    ],
)
def test_from_jsonl_rejects_invalid_records(
    tmp_path: Path, line: str, expected: str
) -> None:
    source = _write(tmp_path / "evaluation.jsonl", line + "\n")

    with pytest.raises(DatasetValidationError, match=expected):
        EvaluationDataset.from_jsonl(source)


@pytest.mark.parametrize("score", ["1e400", "-1e400"])
def test_from_jsonl_rejects_overflowing_numbers(tmp_path: Path, score: str) -> None:
    source = _write(
        tmp_path / "evaluation.jsonl",
        '{"query_id":"q-1","query":"x","relevant":[{"id":"d","relevance":1}],'
        f'"metadata":{{"score":{score}}}}}\n',
    )

    with pytest.raises(DatasetValidationError, match="non-finite JSON number"):
        EvaluationDataset.from_jsonl(source)


def test_from_jsonl_rejects_excessively_nested_record(tmp_path: Path) -> None:
    depth = 5000
    nested = "[" * depth + "]" * depth
    source = _write(
        tmp_path / "deep.jsonl",
        '{"query_id":"q-1","query":"x","relevant":[{"id":"d","relevance":1}],'
        f'"metadata":{{"nested":{nested}}}}}\n',
    )

    with pytest.raises(DatasetValidationError, match="nested too deeply"):
        EvaluationDataset.from_jsonl(source)


def test_from_jsonl_preserves_finite_float_metadata(tmp_path: Path) -> None:
    source = _write(
        tmp_path / "evaluation.jsonl",
        '{"query_id":"q-1","query":"x","relevant":[{"id":"d","relevance":1}],'
        '"metadata":{"score":1.5}}\n',
    )

    dataset = EvaluationDataset.from_jsonl(source)

    assert dataset.queries[0].metadata == {"score": 1.5}
