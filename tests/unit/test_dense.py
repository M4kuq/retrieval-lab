"""Unit tests for exact dense retrieval without downloading a real model."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from types import SimpleNamespace
from typing import cast

import pytest

from retrieval_lab import (
    DenseRetriever,
    EmbeddingModelMetadata,
    OptionalDependencyError,
)
from retrieval_lab.exceptions import RetrieverContractError
from retrieval_lab.models import Chunk
from retrieval_lab.retrievers import dense


def _chunk(chunk_id: str, text: str, *, document_id: str | None = None) -> Chunk:
    return Chunk(
        id=chunk_id,
        document_id=document_id or f"document-{chunk_id}",
        text=text,
        start_offset=0,
        end_offset=len(text),
        metadata={"chunk": chunk_id},
    )


class FakeEmbeddingBackend:
    """Map complete encode requests to fixed vectors and keep call evidence."""

    def __init__(
        self,
        responses: dict[tuple[str, ...], object],
        *,
        model_id: str = "fake/embedding-model",
        requested_revision: str | None = "requested-revision",
        resolved_revision: str | None = "resolved-revision",
    ) -> None:
        self.responses = responses
        self.cache_identity = {
            "model_id": model_id,
            "requested_revision": requested_revision,
        }
        self.metadata = EmbeddingModelMetadata(
            model_id=model_id,
            requested_revision=requested_revision,
            resolved_revision=resolved_revision,
        )
        self.calls: list[tuple[tuple[str, ...], int]] = []

    def encode(
        self,
        texts: Sequence[str],
        *,
        batch_size: int,
    ) -> Sequence[Sequence[float]]:
        requested = tuple(texts)
        self.calls.append((requested, batch_size))
        response = self.responses[requested]
        return cast(Sequence[Sequence[float]], response)


def test_exact_inner_product_ranking_prefixes_and_full_result_fields() -> None:
    backend = FakeEmbeddingBackend(
        {
            ("passage: first", "passage: second"): [[3.0, 4.0], [1.0, 0.0]],
            ("query: find",): [[0.6, 0.8]],
        }
    )
    retriever = DenseRetriever(
        backend=backend, normalize_embeddings=False, batch_size=7
    )
    retriever.index([_chunk("a", "first"), _chunk("b", "second")])

    results = retriever.search("find", top_k=2)

    assert backend.calls == [
        (("passage: first", "passage: second"), 7),
        (("query: find",), 7),
    ]
    assert [(item.chunk_id, item.score, item.rank) for item in results] == [
        ("a", pytest.approx(5.0), 1),
        ("b", pytest.approx(0.6), 2),
    ]
    assert [item.document_id for item in results] == ["document-a", "document-b"]
    assert [item.text for item in results] == ["first", "second"]
    assert [item.metadata for item in results] == [
        {"chunk": "a"},
        {"chunk": "b"},
    ]


def test_normalization_changes_scoring_and_can_be_disabled() -> None:
    responses = {
        ("passage: first", "passage: second"): [[2.0, 0.0], [1.0, 0.0]],
        ("query: find",): [[3.0, 0.0]],
    }
    normalized = DenseRetriever(backend=FakeEmbeddingBackend(responses))
    raw = DenseRetriever(
        backend=FakeEmbeddingBackend(responses),
        normalize_embeddings=False,
    )
    chunks = [_chunk("z", "first"), _chunk("a", "second")]
    normalized.index(chunks)
    raw.index(chunks)

    normalized_results = normalized.search("find", top_k=2)
    raw_results = raw.search("find", top_k=2)

    assert [(item.chunk_id, item.score) for item in normalized_results] == [
        ("a", pytest.approx(1.0)),
        ("z", pytest.approx(1.0)),
    ]
    assert [(item.chunk_id, item.score) for item in raw_results] == [
        ("z", pytest.approx(6.0)),
        ("a", pytest.approx(3.0)),
    ]


def test_zero_and_negative_scores_are_ranked_and_returned() -> None:
    backend = FakeEmbeddingBackend(
        {
            ("passage: negative-one", "passage: negative-two", "passage: zero"): [
                [1.0, 0.0],
                [2.0, 0.0],
                [0.0, 1.0],
            ],
            ("query: find",): [[-1.0, 0.0]],
        }
    )
    retriever = DenseRetriever(backend=backend, normalize_embeddings=False)
    retriever.index(
        [
            _chunk("b", "negative-one"),
            _chunk("c", "negative-two"),
            _chunk("a", "zero"),
        ]
    )

    results = retriever.search("find", top_k=3)

    assert [(item.chunk_id, item.score, item.rank) for item in results] == [
        ("a", 0.0, 1),
        ("b", -1.0, 2),
        ("c", -2.0, 3),
    ]


def test_search_respects_top_k_and_tie_breaks_by_chunk_id() -> None:
    backend = FakeEmbeddingBackend(
        {
            ("passage: first", "passage: second", "passage: third"): [
                [1.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
            ],
            ("query: find",): [[1.0, 0.0]],
        }
    )
    retriever = DenseRetriever(backend=backend, normalize_embeddings=False)
    retriever.index([_chunk("z", "first"), _chunk("a", "second"), _chunk("b", "third")])

    results = retriever.search("find", top_k=2)

    assert [(item.chunk_id, item.rank) for item in results] == [("a", 1), ("z", 2)]


@pytest.mark.parametrize(
    ("argument", "value", "message"),
    [
        ("model_id", "", "model_id"),
        ("revision", "", "revision"),
        ("normalize_embeddings", 1, "normalize_embeddings"),
        ("batch_size", 0, "batch_size"),
        ("batch_size", True, "batch_size"),
        ("query_prompt", cast(str, object()), "query_prompt"),
        ("document_prompt", cast(str, object()), "document_prompt"),
    ],
)
def test_constructor_rejects_invalid_arguments(
    argument: str,
    value: object,
    message: str,
) -> None:
    kwargs: dict[str, object] = {argument: value}

    with pytest.raises(RetrieverContractError, match=message):
        DenseRetriever(**kwargs)  # type: ignore[arg-type]


def test_constructor_rejects_backend_without_typed_metadata() -> None:
    class MissingMetadataBackend:
        def encode(
            self,
            texts: Sequence[str],
            *,
            batch_size: int,
        ) -> Sequence[Sequence[float]]:
            return [[1.0] for _ in texts]

    with pytest.raises(RetrieverContractError, match="metadata"):
        DenseRetriever(backend=cast("object", MissingMetadataBackend()))


def test_search_requires_index_and_valid_arguments() -> None:
    backend = FakeEmbeddingBackend({})
    retriever = DenseRetriever(backend=backend)

    with pytest.raises(RetrieverContractError, match="not indexed"):
        retriever.search("find", top_k=1)

    retriever.index([])
    for invalid_top_k in (0, -1, True):
        with pytest.raises(RetrieverContractError, match="top_k"):
            retriever.search("find", top_k=invalid_top_k)
    with pytest.raises(RetrieverContractError, match="query"):
        retriever.search(cast(str, object()), top_k=1)
    assert retriever.search("find", top_k=1) == []
    assert backend.calls == []


def test_index_rejects_invalid_chunks_and_duplicate_ids_without_encoding() -> None:
    backend = FakeEmbeddingBackend({})
    retriever = DenseRetriever(backend=backend)

    with pytest.raises(RetrieverContractError, match="sequence"):
        retriever.index(cast(Sequence[Chunk], "not chunks"))
    with pytest.raises(RetrieverContractError, match=r"chunks\[0\]"):
        retriever.index(cast(Sequence[Chunk], [object()]))
    with pytest.raises(RetrieverContractError, match="duplicate"):
        retriever.index([_chunk("same", "first"), _chunk("same", "second")])
    assert backend.calls == []


@pytest.mark.parametrize(
    ("matrix", "message"),
    [
        ([[1.0]], "expected 2"),
        ([[1.0], [1.0, 2.0]], "consistent dimensions"),
        ([[0.0, 0.0], [1.0, 0.0]], "zero vectors"),
        ([[float("nan"), 1.0], [1.0, 0.0]], "finite real"),
        ([[float("inf"), 1.0], [1.0, 0.0]], "finite real"),
        ([[True, 1.0], [1.0, 0.0]], "finite real"),
        ([["1.0", 1.0], [1.0, 0.0]], "finite real"),
        ([[], [1.0, 0.0]], "must not be empty"),
    ],
)
def test_index_rejects_invalid_embedding_matrices_atomically(
    matrix: object,
    message: str,
) -> None:
    backend = FakeEmbeddingBackend(
        {
            ("passage: original",): [[1.0, 0.0]],
            ("query: old",): [[1.0, 0.0]],
            ("passage: first", "passage: second"): matrix,
        }
    )
    retriever = DenseRetriever(backend=backend, normalize_embeddings=False)
    retriever.index([_chunk("original", "original")])

    with pytest.raises(RetrieverContractError, match=message):
        retriever.index([_chunk("first", "first"), _chunk("second", "second")])

    assert [item.chunk_id for item in retriever.search("old", top_k=1)] == ["original"]


def test_query_vector_contract_and_dimension_errors_are_rejected() -> None:
    backend = FakeEmbeddingBackend(
        {
            ("passage: document",): [[1.0, 0.0]],
            ("query: wrong-count",): [],
            ("query: wrong-dimension",): [[1.0, 0.0, 0.0]],
            ("query: zero",): [[0.0, 0.0]],
        }
    )
    retriever = DenseRetriever(backend=backend)
    retriever.index([_chunk("document", "document")])

    with pytest.raises(RetrieverContractError, match="expected 1"):
        retriever.search("wrong-count", top_k=1)
    with pytest.raises(RetrieverContractError, match="dimension"):
        retriever.search("wrong-dimension", top_k=1)
    with pytest.raises(RetrieverContractError, match="zero vectors"):
        retriever.search("zero", top_k=1)


def test_search_rejects_indexed_state_without_a_recorded_dimension() -> None:
    backend = FakeEmbeddingBackend(
        {
            ("passage: document",): [[1.0, 0.0]],
            ("query: find",): [[1.0, 0.0]],
        }
    )
    retriever = DenseRetriever(backend=backend)
    retriever.index([_chunk("document", "document")])
    retriever._dimension = None

    with pytest.raises(RetrieverContractError, match="no dimension is recorded"):
        retriever.search("find", top_k=1)


def test_backend_failures_are_wrapped_but_library_errors_propagate() -> None:
    class FailingBackend:
        metadata = EmbeddingModelMetadata(model_id="failing")

        def encode(
            self,
            texts: Sequence[str],
            *,
            batch_size: int,
        ) -> Sequence[Sequence[float]]:
            raise RuntimeError("service unavailable")

    retriever = DenseRetriever(backend=FailingBackend())
    with pytest.raises(RetrieverContractError, match="backend failed") as raised:
        retriever.index([_chunk("document", "document")])
    assert isinstance(raised.value.__cause__, RuntimeError)

    class DependencyFailureBackend:
        metadata = EmbeddingModelMetadata(model_id="missing")

        def encode(
            self,
            texts: Sequence[str],
            *,
            batch_size: int,
        ) -> Sequence[Sequence[float]]:
            raise OptionalDependencyError("install the extra")

    with pytest.raises(OptionalDependencyError, match="install the extra"):
        DenseRetriever(backend=DependencyFailureBackend()).index(
            [_chunk("document", "document")]
        )


def test_default_adapter_is_lazy_and_missing_extra_has_an_actionable_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing_dependency(module_name: str) -> object:
        assert module_name == "sentence_transformers"
        raise ModuleNotFoundError(
            "not installed",
            name="sentence_transformers",
        )

    monkeypatch.setattr(dense, "import_module", missing_dependency)
    retriever = DenseRetriever()

    with pytest.raises(
        OptionalDependencyError, match=r"pip install 'retrieval-lab-sdk\[dense\]'"
    ):
        retriever.index([_chunk("document", "document")])


def test_transitive_default_adapter_import_failure_keeps_typed_cause(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def transitive_failure(module_name: str) -> object:
        assert module_name == "sentence_transformers"
        raise ImportError("missing torch", name="torch")

    monkeypatch.setattr(dense, "import_module", transitive_failure)
    retriever = DenseRetriever()

    with pytest.raises(
        RetrieverContractError, match="importing sentence-transformers"
    ) as raised:
        retriever.index([_chunk("document", "document")])

    assert isinstance(raised.value.__cause__, ImportError)


def test_plain_default_adapter_import_failure_keeps_typed_cause(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cause = ImportError("binary extension is incompatible")

    def import_failure(module_name: str) -> object:
        assert module_name == "sentence_transformers"
        raise cause

    monkeypatch.setattr(dense, "import_module", import_failure)

    with pytest.raises(RetrieverContractError) as raised:
        DenseRetriever().index([_chunk("document", "document")])

    assert raised.value.__cause__ is cause


def test_cached_revision_is_revalidated_after_query_initialization() -> None:
    class MutableRevisionBackend:
        def __init__(self) -> None:
            self.metadata = EmbeddingModelMetadata(model_id="mutable")

        def encode(
            self,
            texts: Sequence[str],
            *,
            batch_size: int,
        ) -> Sequence[Sequence[float]]:
            self.metadata = EmbeddingModelMetadata(
                model_id="mutable",
                resolved_revision="new-revision",
            )
            return [[1.0, 0.0] for _ in texts]

    retriever = DenseRetriever(backend=MutableRevisionBackend())
    retriever._cache_restore(
        [_chunk("document", "document")],
        [[1.0, 0.0]],
        resolved_revision="old-revision",
    )

    with pytest.raises(RetrieverContractError, match="revision changed"):
        retriever.search("query", 1)


@pytest.mark.parametrize("drift", ["revision", "cache_identity"])
def test_query_encoding_rejects_backend_identity_drift(drift: str) -> None:
    class DriftingBackend:
        def __init__(self) -> None:
            self.revision = "r1"
            self.identity = "identity-1"

        @property
        def metadata(self) -> EmbeddingModelMetadata:
            return EmbeddingModelMetadata(
                model_id="drifting",
                resolved_revision=self.revision,
            )

        @property
        def cache_identity(self) -> str:
            return self.identity

        def encode(
            self,
            texts: Sequence[str],
            *,
            batch_size: int,
        ) -> Sequence[Sequence[float]]:
            if texts and texts[0].startswith("query: "):
                if drift == "revision":
                    self.revision = "r2"
                else:
                    self.identity = "identity-2"
            return [[1.0, 0.0] for _ in texts]

    retriever = DenseRetriever(backend=DriftingBackend())
    retriever.index([_chunk("document", "document")])

    with pytest.raises(RetrieverContractError, match="identity or revision changed"):
        retriever.search("query", 1)


def test_huge_integer_embedding_is_a_typed_contract_error() -> None:
    class HugeBackend:
        metadata = EmbeddingModelMetadata(model_id="huge")

        def encode(
            self,
            texts: Sequence[str],
            *,
            batch_size: int,
        ) -> Sequence[Sequence[float]]:
            return [[10**10000, 1.0] for _ in texts]

    with pytest.raises(RetrieverContractError, match="finite real number"):
        DenseRetriever(backend=HugeBackend()).index([_chunk("document", "document")])


def test_default_adapter_passes_sentence_transformers_options_and_revision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: dict[str, object] = {}

    class FakeSentenceTransformer:
        resolved_revision = "d" * 40

        def encode(
            self,
            sentences: Sequence[str],
            *,
            batch_size: int,
            normalize_embeddings: bool,
            convert_to_numpy: bool,
            show_progress_bar: bool,
            prompt: str,
        ) -> object:
            calls["encode"] = {
                "batch_size": batch_size,
                "convert_to_numpy": convert_to_numpy,
                "normalize_embeddings": normalize_embeddings,
                "prompt": prompt,
                "sentences": tuple(sentences),
                "show_progress_bar": show_progress_bar,
            }
            return [[1.0, 0.0] for _ in sentences]

    model = FakeSentenceTransformer()

    def factory(
        model_id: str, *, revision: str | None = None
    ) -> FakeSentenceTransformer:
        calls["factory"] = {"model_id": model_id, "revision": revision}
        return model

    monkeypatch.setattr(
        dense,
        "import_module",
        lambda module_name: SimpleNamespace(SentenceTransformer=factory),
    )
    retriever = DenseRetriever(model_id="model/id", revision="requested", batch_size=5)
    assert "factory" not in calls

    retriever.index([_chunk("document", "document")])

    assert calls["factory"] == {"model_id": "model/id", "revision": "requested"}
    assert calls["encode"] == {
        "batch_size": 5,
        "convert_to_numpy": True,
        "normalize_embeddings": False,
        "prompt": "",
        "sentences": ("passage: document",),
        "show_progress_bar": False,
    }
    assert retriever.settings["resolved_revision"] == "d" * 40


def test_resolved_revision_reads_nested_commit_metadata() -> None:
    commit = "a" * 40
    tokenizer_commit = "b" * 64
    model = SimpleNamespace(
        revision="main",
        config={"revision": "release", "_commit_hash": commit},
        tokenizer=SimpleNamespace(init_kwargs={"_commit_hash": tokenizer_commit}),
    )

    assert (
        dense._read_resolved_revision(
            model, model_id="model/id", requested_revision=None
        )
        == commit
    )

    attr_model = SimpleNamespace(config=SimpleNamespace(commit_hash=tokenizer_commit))
    assert (
        dense._read_resolved_revision(
            attr_model, model_id="model/id", requested_revision=None
        )
        == tokenizer_commit
    )


def test_resolved_revision_ignores_invalid_values_and_uses_requested_commit() -> None:
    requested_commit = "c" * 40
    model = SimpleNamespace(
        resolved_revision="main",
        config=SimpleNamespace(_commit_hash=123, revision="tag"),
        tokenizer=SimpleNamespace(
            init_kwargs={"_commit_hash": object(), "revision": "v1"}
        ),
    )

    assert (
        dense._read_resolved_revision(
            model, model_id="model/id", requested_revision=requested_commit
        )
        == requested_commit
    )
    assert (
        dense._read_resolved_revision(
            model, model_id="model/id", requested_revision="main"
        )
        is None
    )


def test_resolved_revision_reads_model_card_data_for_the_same_base_model() -> None:
    commit = "e" * 40
    model = SimpleNamespace(
        model_card_data=SimpleNamespace(
            base_model="model/id",
            base_model_revision=commit,
        ),
    )

    assert (
        dense._read_resolved_revision(
            model, model_id="model/id", requested_revision=None
        )
        == commit
    )


def test_resolved_revision_reads_model_card_data_without_a_base_model() -> None:
    commit = "e" * 64
    model = SimpleNamespace(
        model_card_data=SimpleNamespace(base_model_revision=commit),
    )

    assert (
        dense._read_resolved_revision(
            model, model_id="model/id", requested_revision=None
        )
        == commit
    )


def test_resolved_revision_ignores_model_card_data_for_another_base_model() -> None:
    model = SimpleNamespace(
        model_card_data=SimpleNamespace(
            base_model="other/base-model",
            base_model_revision="e" * 40,
        ),
    )

    assert (
        dense._read_resolved_revision(
            model, model_id="model/id", requested_revision=None
        )
        is None
    )


def test_resolved_revision_ignores_an_invalid_model_card_revision() -> None:
    model = SimpleNamespace(
        model_card_data=SimpleNamespace(
            base_model="model/id",
            base_model_revision="main",
        ),
    )

    assert (
        dense._read_resolved_revision(
            model, model_id="model/id", requested_revision=None
        )
        is None
    )


def test_resolved_revision_ignores_card_data_with_an_unreadable_base_model() -> None:
    class GuardedCard:
        base_model_revision = "e" * 40

        @property
        def base_model(self) -> object:
            raise RuntimeError("card unavailable")

    model = SimpleNamespace(model_card_data=GuardedCard())

    assert (
        dense._read_resolved_revision(
            model, model_id="model/id", requested_revision=None
        )
        is None
    )


def test_resolved_revision_ignores_card_data_with_a_failing_base_model() -> None:
    class AttributeErrorCard:
        base_model_revision = "e" * 40

        @property
        def base_model(self) -> object:
            raise AttributeError("base model unavailable")

    model = SimpleNamespace(model_card_data=AttributeErrorCard())

    assert (
        dense._read_resolved_revision(
            model, model_id="model/id", requested_revision=None
        )
        is None
    )


def test_resolved_revision_reads_model_card_data_with_no_base_model_named() -> None:
    commit = "e" * 40
    model = SimpleNamespace(
        model_card_data=SimpleNamespace(
            base_model=None,
            base_model_revision=commit,
        ),
    )

    assert (
        dense._read_resolved_revision(
            model, model_id="model/id", requested_revision=None
        )
        == commit
    )


def test_resolved_revision_ignores_a_shadowed_unreadable_base_model() -> None:
    class ShadowedCard:
        base_model_revision = "e" * 40

        @property
        def base_model(self) -> object:
            raise AttributeError("base model unavailable")

    card = ShadowedCard()
    card.__dict__["base_model"] = "model/id"
    model = SimpleNamespace(model_card_data=card)

    assert (
        dense._read_resolved_revision(
            model, model_id="model/id", requested_revision=None
        )
        is None
    )


def test_resolved_revision_ignores_card_data_with_an_unreadable_dict() -> None:
    class ExplodingDictCard:
        base_model_revision = "e" * 40

        @property
        def __dict__(self) -> dict[str, object]:
            raise RuntimeError("dict unavailable")

    model = SimpleNamespace(model_card_data=ExplodingDictCard())

    assert (
        dense._read_resolved_revision(
            model, model_id="model/id", requested_revision=None
        )
        is None
    )


def test_resolved_revision_ignores_card_data_with_a_failing_dict() -> None:
    class AttributeErrorDictCard:
        base_model_revision = "e" * 40

        @property
        def __dict__(self) -> dict[str, object]:
            raise AttributeError("dict unavailable")

    model = SimpleNamespace(model_card_data=AttributeErrorDictCard())

    assert (
        dense._read_resolved_revision(
            model, model_id="model/id", requested_revision=None
        )
        is None
    )


def test_resolved_revision_ignores_card_data_with_an_unreadable_class() -> None:
    class ExplodingMeta(type):
        @property
        def __dict__(self) -> dict[str, object]:
            raise RuntimeError("class dict unavailable")

    class WeirdCard(metaclass=ExplodingMeta):
        base_model_revision = "e" * 40

    model = SimpleNamespace(model_card_data=WeirdCard())

    assert (
        dense._read_resolved_revision(
            model, model_id="model/id", requested_revision=None
        )
        is None
    )


def test_resolved_revision_ignores_a_base_model_with_raising_equality() -> None:
    class RaisingEqualityString(str):
        def __eq__(self, other: object) -> bool:
            raise RuntimeError("comparison unavailable")

        def __hash__(self) -> int:
            return str.__hash__(self)

    model = SimpleNamespace(
        model_card_data=SimpleNamespace(
            base_model=RaisingEqualityString("model/id"),
            base_model_revision="e" * 40,
        ),
    )

    assert (
        dense._read_resolved_revision(
            model, model_id="model/id", requested_revision=None
        )
        is None
    )


def test_resolved_revision_ignores_card_data_with_a_raising_dict_lookup() -> None:
    class RaisingContainsDict(dict):
        def __contains__(self, key: object) -> bool:
            raise RuntimeError("contains unavailable")

    class ContainsCard:
        base_model_revision = "e" * 40

        @property
        def __dict__(self) -> dict[str, object]:
            return RaisingContainsDict()

    model = SimpleNamespace(model_card_data=ContainsCard())

    assert (
        dense._read_resolved_revision(
            model, model_id="model/id", requested_revision=None
        )
        is None
    )


def test_resolved_revision_ignores_card_data_with_a_non_dict_namespace() -> None:
    class NonDictCard:
        base_model_revision = "e" * 40

        @property
        def __dict__(self) -> object:
            return "not-a-dict"

    model = SimpleNamespace(model_card_data=NonDictCard())

    assert (
        dense._read_resolved_revision(
            model, model_id="model/id", requested_revision=None
        )
        is None
    )


def test_resolved_revision_ignores_a_base_model_with_a_raising_class() -> None:
    class ClassSpoof:
        @property
        def __class__(self) -> object:
            raise RuntimeError("class unavailable")

    model = SimpleNamespace(
        model_card_data=SimpleNamespace(
            base_model=ClassSpoof(),
            base_model_revision="e" * 40,
        ),
    )

    assert (
        dense._read_resolved_revision(
            model, model_id="model/id", requested_revision=None
        )
        is None
    )


def test_resolved_revision_ignores_a_non_string_base_model() -> None:
    class RaisingEquality:
        def __eq__(self, other: object) -> bool:
            raise RuntimeError("comparison unavailable")

        def __hash__(self) -> int:
            return 1

    model = SimpleNamespace(
        model_card_data=SimpleNamespace(
            base_model=RaisingEquality(),
            base_model_revision="e" * 40,
        ),
    )

    assert (
        dense._read_resolved_revision(
            model, model_id="model/id", requested_revision=None
        )
        is None
    )


def test_default_adapter_reads_resolved_revision_from_model_card_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    commit = "f" * 40

    class FakeSentenceTransformer:
        model_card_data = SimpleNamespace(
            base_model="model/id",
            base_model_revision=commit,
        )

        def encode(
            self,
            sentences: Sequence[str],
            *,
            batch_size: int,
            normalize_embeddings: bool,
            convert_to_numpy: bool,
            show_progress_bar: bool,
            prompt: str,
        ) -> object:
            return [[1.0, 0.0] for _ in sentences]

    monkeypatch.setattr(
        dense,
        "import_module",
        lambda module_name: SimpleNamespace(
            SentenceTransformer=lambda model_id, *, revision=None: (
                FakeSentenceTransformer()
            )
        ),
    )
    retriever = DenseRetriever(model_id="model/id")
    retriever.index([_chunk("document", "document")])

    assert retriever.settings["resolved_revision"] == commit


def test_settings_have_all_dense_reproducibility_values() -> None:
    backend = FakeEmbeddingBackend({}, requested_revision=None, resolved_revision=None)
    retriever = DenseRetriever(
        backend=backend,
        normalize_embeddings=False,
        batch_size=9,
        query_prompt="question: ",
        document_prompt="document: ",
    )

    assert retriever.settings == {
        "backend": {
            "backend_type": (
                f"{FakeEmbeddingBackend.__module__}.{FakeEmbeddingBackend.__qualname__}"
            ),
            "cache_identity_sha256": retriever.settings["backend"][
                "cache_identity_sha256"
            ],
        },
        "batch_size": 9,
        "document_prompt": "document: ",
        "model_id": "fake/embedding-model",
        "name": "dense",
        "normalize_embeddings": False,
        "query_prompt": "question: ",
        "requested_revision": None,
        "resolved_revision": None,
        "similarity": "inner_product",
        "type": "dense",
    }


def test_custom_backend_settings_require_stable_cache_identity() -> None:
    class BackendWithoutIdentity:
        metadata = EmbeddingModelMetadata(model_id="custom")

        def encode(
            self,
            texts: Sequence[str],
            *,
            batch_size: int,
        ) -> Sequence[Sequence[float]]:
            return [[1.0] for _ in texts]

    retriever = DenseRetriever(backend=BackendWithoutIdentity())

    with pytest.raises(RetrieverContractError, match="cache_identity"):
        _ = retriever.settings


def test_custom_backend_identity_rejects_unencodable_text() -> None:
    backend = FakeEmbeddingBackend({})
    backend.cache_identity = {"configuration": "bad\ud800identity"}
    retriever = DenseRetriever(backend=backend)

    with pytest.raises(RetrieverContractError, match="cannot be encoded as UTF-8"):
        _ = retriever.settings


def test_custom_backend_identity_is_hashed_and_changes_settings() -> None:
    first_backend = FakeEmbeddingBackend({})
    second_backend = FakeEmbeddingBackend({})
    first_backend.cache_identity = {"configuration": "first", "token": "secret"}
    second_backend.cache_identity = {"configuration": "second", "token": "secret"}

    first_settings = DenseRetriever(backend=first_backend).settings
    second_settings = DenseRetriever(backend=second_backend).settings

    assert first_settings != second_settings
    serialized = repr(first_settings)
    assert "configuration" not in serialized
    assert "secret" not in serialized


def test_default_backend_cache_identity_is_the_provider_name() -> None:
    backend = dense._SentenceTransformersEmbeddingBackend(
        model_id="model/id",
        revision=None,
    )

    assert backend.cache_identity == "sentence-transformers"


def test_default_adapter_loads_the_model_once_and_reuses_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory_calls: list[tuple[str, str | None]] = []

    class FakeSentenceTransformer:
        def encode(
            self,
            sentences: Sequence[str],
            *,
            batch_size: int,
            normalize_embeddings: bool,
            convert_to_numpy: bool,
            show_progress_bar: bool,
            prompt: str,
        ) -> object:
            return [[1.0, 0.0] for _ in sentences]

    def factory(
        model_id: str, *, revision: str | None = None
    ) -> FakeSentenceTransformer:
        factory_calls.append((model_id, revision))
        return FakeSentenceTransformer()

    monkeypatch.setattr(
        dense,
        "import_module",
        lambda module_name: SimpleNamespace(SentenceTransformer=factory),
    )
    retriever = DenseRetriever(model_id="model/id")

    retriever.index([_chunk("document", "document")])
    results = retriever.search("find", top_k=1)

    assert factory_calls == [("model/id", None)]
    assert [item.chunk_id for item in results] == ["document"]
    assert retriever.settings["resolved_revision"] is None


def test_reindexing_identical_chunks_is_a_no_op() -> None:
    backend = FakeEmbeddingBackend({("passage: document",): [[1.0, 0.0]]})
    retriever = DenseRetriever(backend=backend)
    chunks = [_chunk("document", "document")]

    retriever.index(chunks)
    retriever.index(chunks)

    assert backend.calls == [(("passage: document",), 32)]


def test_cache_identity_read_failure_is_wrapped() -> None:
    class ExplodingIdentityBackend:
        metadata = EmbeddingModelMetadata(model_id="exploding")

        @property
        def cache_identity(self) -> object:
            raise RuntimeError("identity unavailable")

        def encode(
            self,
            texts: Sequence[str],
            *,
            batch_size: int,
        ) -> Sequence[Sequence[float]]:
            return [[1.0] for _ in texts]

    retriever = DenseRetriever(backend=ExplodingIdentityBackend())

    with pytest.raises(
        RetrieverContractError, match="cache identity could not be read"
    ) as raised:
        _ = retriever.settings
    assert isinstance(raised.value.__cause__, RuntimeError)


def test_cyclic_cache_identity_is_rejected() -> None:
    backend = FakeEmbeddingBackend({})
    cyclic: dict[str, object] = {}
    cyclic["self"] = cyclic
    backend.cache_identity = cyclic
    retriever = DenseRetriever(backend=backend)

    with pytest.raises(RetrieverContractError, match="cyclic or too deeply nested"):
        _ = retriever.settings


def test_cache_export_requires_an_index() -> None:
    retriever = DenseRetriever(backend=FakeEmbeddingBackend({}))

    with pytest.raises(RetrieverContractError, match="no cacheable index"):
        retriever._cache_export()

    retriever.index([])
    with pytest.raises(RetrieverContractError, match="no cacheable index"):
        retriever._cache_export()


def test_cache_restore_rejects_empty_chunks() -> None:
    retriever = DenseRetriever(backend=FakeEmbeddingBackend({}))

    with pytest.raises(RetrieverContractError, match="cannot restore an empty index"):
        retriever._cache_restore([], [], resolved_revision=None)


def test_cache_restore_rejects_a_stale_resolved_revision() -> None:
    retriever = DenseRetriever(backend=FakeEmbeddingBackend({}))

    with pytest.raises(RetrieverContractError, match="resolved revision is stale"):
        retriever._cache_restore(
            [_chunk("document", "document")],
            [[1.0, 0.0]],
            resolved_revision="some-other-revision",
        )


def test_inner_product_overflow_is_a_typed_error() -> None:
    backend = FakeEmbeddingBackend(
        {
            ("passage: document",): [[1e308, 1e308]],
            ("query: find",): [[1e308, 1e308]],
        }
    )
    retriever = DenseRetriever(backend=backend, normalize_embeddings=False)
    retriever.index([_chunk("document", "document")])

    with pytest.raises(RetrieverContractError, match="score must be finite"):
        retriever.search("find", top_k=1)


def test_normalization_rejects_non_finite_norms() -> None:
    largest = sys.float_info.max
    backend = FakeEmbeddingBackend({("passage: document",): [[largest, largest]]})
    retriever = DenseRetriever(backend=backend)

    with pytest.raises(RetrieverContractError, match="finite, non-zero L2 norm"):
        retriever.index([_chunk("document", "document")])


def test_metadata_property_library_errors_propagate() -> None:
    class UnavailableMetadataBackend:
        @property
        def metadata(self) -> EmbeddingModelMetadata:
            raise OptionalDependencyError("install the extra")

        def encode(
            self,
            texts: Sequence[str],
            *,
            batch_size: int,
        ) -> Sequence[Sequence[float]]:
            return [[1.0] for _ in texts]

    with pytest.raises(OptionalDependencyError, match="install the extra"):
        DenseRetriever(backend=UnavailableMetadataBackend())


def test_metadata_must_be_an_embedding_model_metadata_value() -> None:
    class WrongMetadataBackend:
        metadata = "not-metadata"

        def encode(
            self,
            texts: Sequence[str],
            *,
            batch_size: int,
        ) -> Sequence[Sequence[float]]:
            return [[1.0] for _ in texts]

    with pytest.raises(
        RetrieverContractError, match="must be an EmbeddingModelMetadata value"
    ):
        DenseRetriever(backend=cast("object", WrongMetadataBackend()))


@pytest.mark.parametrize(
    ("matrix", "message", "cause_type"),
    [
        ({"vectors": [[1.0]]}, "invalid documents matrix", None),
        (42, "invalid documents matrix", TypeError),
        (["abc"], "row 0 must be a numeric vector", None),
        ([42], "row 0 must be a numeric vector", TypeError),
    ],
)
def test_index_rejects_non_matrix_backend_responses(
    matrix: object,
    message: str,
    cause_type: type[TypeError] | None,
) -> None:
    backend = FakeEmbeddingBackend({("passage: document",): matrix})
    retriever = DenseRetriever(backend=backend, normalize_embeddings=False)

    with pytest.raises(RetrieverContractError, match=message) as raised:
        retriever.index([_chunk("document", "document")])
    if cause_type is None:
        assert raised.value.__cause__ is None
    else:
        assert isinstance(raised.value.__cause__, cause_type)


def test_resolved_revision_falls_back_to_tokenizer_metadata() -> None:
    tokenizer_commit = "b" * 64
    model = SimpleNamespace(
        config=SimpleNamespace(revision="tag"),
        tokenizer=SimpleNamespace(init_kwargs={"_commit_hash": tokenizer_commit}),
    )

    assert (
        dense._read_resolved_revision(
            model, model_id="model/id", requested_revision=None
        )
        == tokenizer_commit
    )


def test_resolved_revision_tolerates_raising_attribute_access() -> None:
    class GuardedModel:
        @property
        def config(self) -> object:
            raise RuntimeError("config unavailable")

    assert (
        dense._read_resolved_revision(
            GuardedModel(), model_id="model/id", requested_revision=None
        )
        is None
    )


def test_resolved_revision_tolerates_a_broken_mapping_get() -> None:
    class BrokenGetDict(dict[str, object]):
        def get(self, key: str, default: object = None) -> object:
            raise RuntimeError("broken mapping")

    model = SimpleNamespace(config=BrokenGetDict({"_commit_hash": "a" * 40}))

    assert (
        dense._read_resolved_revision(
            model, model_id="model/id", requested_revision=None
        )
        is None
    )


def test_cache_identity_float_values_must_be_finite() -> None:
    backend = FakeEmbeddingBackend({})
    retriever = DenseRetriever(backend=backend)

    backend.cache_identity = 1.5
    digest = retriever.settings["backend"]["cache_identity_sha256"]
    backend.cache_identity = 2.5
    assert retriever.settings["backend"]["cache_identity_sha256"] != digest

    for non_finite in (float("inf"), float("-inf"), float("nan")):
        backend.cache_identity = non_finite
        with pytest.raises(
            RetrieverContractError, match="cache identity must be finite"
        ):
            _ = retriever.settings


def test_cache_identity_rejects_non_string_keys() -> None:
    backend = FakeEmbeddingBackend({})
    backend.cache_identity = {1: "x"}
    retriever = DenseRetriever(backend=backend)

    with pytest.raises(RetrieverContractError, match="keys must be strings"):
        _ = retriever.settings


def test_cache_identity_supports_sequences_and_rejects_other_types() -> None:
    backend = FakeEmbeddingBackend({})
    retriever = DenseRetriever(backend=backend)

    backend.cache_identity = ["provider", 3]
    digest = retriever.settings["backend"]["cache_identity_sha256"]
    backend.cache_identity = ("provider", 3)
    assert retriever.settings["backend"]["cache_identity_sha256"] == digest
    backend.cache_identity = ["provider", 4]
    assert retriever.settings["backend"]["cache_identity_sha256"] != digest

    backend.cache_identity = {"provider", "extra"}
    with pytest.raises(RetrieverContractError, match="must contain JSON values"):
        _ = retriever.settings
