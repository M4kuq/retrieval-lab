import json
from pathlib import Path

import pytest

from retrieval_lab import (
    DatasetDraft,
    DatasetProvenance,
    DraftQuery,
)
from retrieval_lab.dataset_workflow import (
    DatasetDraftStatus,
    dataset_draft_status,
    finalize_dataset_bundle,
    load_dataset_draft,
    review_dataset_query,
)
from retrieval_lab.exceptions import DatasetValidationError


def _corpus(tmp_path: Path) -> Path:
    root = tmp_path / "corpus"
    root.mkdir()
    (root / "doc-1.md").write_text("first document", encoding="utf-8")
    (root / "doc-2.md").write_text("second document", encoding="utf-8")
    return root


def test_load_dataset_draft_rejects_an_oversized_manifest(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "dataset-manifest.json").write_bytes(b"x" * (1024 * 1024 + 1))

    with pytest.raises(DatasetValidationError, match=r"exceeds the .* safety limit"):
        load_dataset_draft(bundle)


def test_load_dataset_draft_round_trips_incomplete_bundle(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    original = DatasetDraft(
        [DraftQuery("q-1", "query")],
        provenance=DatasetProvenance(origin="synthetic", generator="generator"),
    )
    original.save_bundle(bundle)

    loaded = load_dataset_draft(bundle)

    assert loaded.queries == original.queries
    assert loaded.pending_query_ids == ("q-1",)
    assert loaded.provenance.origin == "synthetic"
    assert loaded.provenance.reliability == "experimental"


def test_dataset_draft_status_is_machine_readable(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    DatasetDraft(
        [
            DraftQuery("q-1", "first", relevance={"doc-1.md": 1}),
            DraftQuery("q-2", "second"),
        ]
    ).save_bundle(bundle)

    status = dataset_draft_status(bundle)
    payload = json.loads(status.to_json())

    assert status.query_count == 2
    assert status.complete_query_count == 1
    assert status.pending_query_ids == ("q-2",)
    assert payload["pending_query_ids"] == ["q-2"]


def test_review_dataset_query_validates_and_persists_relevance(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    corpus = _corpus(tmp_path)
    DatasetDraft([DraftQuery("q-1", "query")]).save_bundle(bundle)

    status = review_dataset_query(
        bundle,
        query_id="q-1",
        relevance={"doc-1.md": 3},
        corpus=corpus,
    )

    loaded = load_dataset_draft(bundle)
    assert status.pending_query_ids == ()
    assert loaded.queries[0].relevance == {"doc-1.md": 3}


def test_review_rejects_unknown_corpus_id(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    corpus = _corpus(tmp_path)
    DatasetDraft([DraftQuery("q-1", "query")]).save_bundle(bundle)

    with pytest.raises(DatasetValidationError, match="unknown documents"):
        review_dataset_query(
            bundle,
            query_id="q-1",
            relevance={"missing": 1},
            corpus=corpus,
        )


def test_complete_review_requires_all_queries_complete(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    corpus = _corpus(tmp_path)
    DatasetDraft([DraftQuery("q-1", "first"), DraftQuery("q-2", "second")]).save_bundle(
        bundle
    )

    with pytest.raises(DatasetValidationError, match="pending"):
        review_dataset_query(
            bundle,
            query_id="q-1",
            relevance={"doc-1.md": 1},
            corpus=corpus,
            complete_review=True,
        )


def test_complete_review_preserves_origin_and_updates_status(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    corpus = _corpus(tmp_path)
    DatasetDraft(
        [DraftQuery("q-1", "query")],
        provenance=DatasetProvenance(origin="synthetic", generator="generator"),
    ).save_bundle(bundle)

    status = review_dataset_query(
        bundle,
        query_id="q-1",
        relevance={"doc-2.md": 1},
        corpus=corpus,
        complete_review=True,
        notes="human checked",
    )

    loaded = load_dataset_draft(bundle)
    assert status.review_status == "reviewed"
    assert status.reliability == "reviewed"
    assert loaded.provenance.origin == "synthetic"
    assert loaded.provenance.notes == "human checked"


def test_finalize_dataset_bundle_rejects_pending_queries(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    DatasetDraft([DraftQuery("q-1", "query")]).save_bundle(bundle)

    with pytest.raises(DatasetValidationError, match="pending relevance"):
        finalize_dataset_bundle(bundle)


def test_load_dataset_draft_wraps_bundle_inspection_oserror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = tmp_path / "bundle"
    bundle.mkdir()

    def broken_is_dir(self: Path) -> bool:
        raise OSError("denied")

    monkeypatch.setattr(Path, "is_dir", broken_is_dir)

    with pytest.raises(
        DatasetValidationError, match="cannot inspect dataset bundle path"
    ):
        load_dataset_draft(bundle)


def test_load_dataset_draft_wraps_manifest_read_oserror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = tmp_path / "bundle"
    DatasetDraft([DraftQuery("q-1", "query")]).save_bundle(bundle)
    original_read_bytes = Path.read_bytes

    def flaky_read_bytes(self: Path) -> bytes:
        if self.name == "dataset-manifest.json":
            raise OSError("denied")
        return original_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", flaky_read_bytes)

    with pytest.raises(DatasetValidationError, match="cannot read dataset manifest"):
        load_dataset_draft(bundle)


def test_manifest_derived_fields_cannot_be_forged(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    DatasetDraft(
        [DraftQuery("q-1", "query")],
        provenance=DatasetProvenance(origin="synthetic", generator="generator"),
    ).save_bundle(bundle)
    manifest_path = bundle / "dataset-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["provenance"]["reliability"] = "reviewed"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(DatasetValidationError, match="reliability conflicts"):
        load_dataset_draft(bundle)


def _status_kwargs(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "query_count": 2,
        "complete_query_count": 1,
        "pending_query_ids": ("q-2",),
        "relevance_level": "document",
        "origin": "human",
        "review_status": "reviewed",
        "reliability": "reviewed",
    }
    base.update(overrides)
    return base


def test_draft_status_direct_construction_round_trips() -> None:
    status = DatasetDraftStatus(
        **_status_kwargs(pending_query_ids=["q-2"])  # type: ignore[arg-type]
    )

    assert status.pending_query_ids == ("q-2",)
    assert json.loads(status.to_json()) == {
        "complete_query_count": 1,
        "origin": "human",
        "pending_query_ids": ["q-2"],
        "query_count": 2,
        "relevance_level": "document",
        "reliability": "reviewed",
        "review_status": "reviewed",
    }
    status.to_json().encode("utf-8")


def test_draft_status_accepts_empty_draft() -> None:
    status = DatasetDraftStatus(
        **_status_kwargs(query_count=0, complete_query_count=0, pending_query_ids=())  # type: ignore[arg-type]
    )

    assert status.query_count == 0
    assert status.pending_query_ids == ()


def test_draft_status_reliability_checks_allowed_values_only() -> None:
    # reliability is restricted to its three allowed labels; it is not
    # required to match the value derived from origin/review_status.
    status = DatasetDraftStatus(
        **_status_kwargs(reliability="unverified")  # type: ignore[arg-type]
    )

    assert status.reliability == "unverified"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"complete_query_count": 99},
        {"complete_query_count": 0},
        {"complete_query_count": 2},
        {"query_count": 3},
        {"query_count": 1},
        {"pending_query_ids": ("q-2", "q-2")},
        {"pending_query_ids": ("\ud800bad",)},
        {"pending_query_ids": ("",)},
        {"pending_query_ids": ("  ",)},
        {"pending_query_ids": (123,)},
        {"pending_query_ids": "q-2"},
        {"pending_query_ids": b"q-2"},
        {"pending_query_ids": 123},
        {"pending_query_ids": None},
    ],
)
def test_draft_status_rejects_invalid_counts_and_pending(
    kwargs: dict[str, object],
) -> None:
    with pytest.raises(DatasetValidationError):
        DatasetDraftStatus(**_status_kwargs(**kwargs))  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"query_count": -1},
        {"query_count": True},
        {"query_count": 2.0},
        {"query_count": "2"},
        {"complete_query_count": -1},
        {"complete_query_count": False},
        {"complete_query_count": 1.5},
    ],
)
def test_draft_status_rejects_invalid_count_types(kwargs: dict[str, object]) -> None:
    with pytest.raises(DatasetValidationError):
        DatasetDraftStatus(**_status_kwargs(**kwargs))  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "field",
    ["relevance_level", "origin", "review_status", "reliability"],
)
@pytest.mark.parametrize("value", ["bogus", "", "DOCUMENT", [], {}, 123, None])
def test_draft_status_rejects_bogus_choice_fields(field: str, value: object) -> None:
    with pytest.raises(DatasetValidationError, match=field):
        DatasetDraftStatus(**_status_kwargs(**{field: value}))  # type: ignore[arg-type]


class _UnhashableStr(str):
    __hash__ = None  # type: ignore[assignment]


class _CaseInsensitiveStr(str):
    __hash__ = str.__hash__

    def __eq__(self, other: object) -> bool:
        return str(self).lower() == str(other).lower()


def test_draft_status_normalizes_unhashable_choice_value() -> None:
    status = DatasetDraftStatus(
        **_status_kwargs(origin=_UnhashableStr("human"))  # type: ignore[arg-type]
    )

    assert status.origin == "human"
    assert type(status.origin) is str


def test_draft_status_rejects_unhashable_bogus_choice_value() -> None:
    with pytest.raises(DatasetValidationError, match="origin"):
        DatasetDraftStatus(
            **_status_kwargs(origin=_UnhashableStr("bogus"))  # type: ignore[arg-type]
        )


def test_draft_status_rejects_case_insensitive_choice_subclass() -> None:
    with pytest.raises(DatasetValidationError, match="origin"):
        DatasetDraftStatus(
            **_status_kwargs(origin=_CaseInsensitiveStr("HUMAN"))  # type: ignore[arg-type]
        )


def test_draft_status_normalizes_str_subclass_pending_ids() -> None:
    class QueryId(str):
        pass

    status = DatasetDraftStatus(
        **_status_kwargs(pending_query_ids=(QueryId("q-2"),))  # type: ignore[arg-type]
    )

    assert status.pending_query_ids == ("q-2",)
    assert type(status.pending_query_ids[0]) is str


def test_draft_status_rejects_expired_weakref_proxy_choice() -> None:
    import weakref

    class _OriginStr(str):
        pass

    holder = _OriginStr("human")
    proxy = weakref.proxy(holder)
    del holder

    with pytest.raises(DatasetValidationError, match="origin"):
        DatasetDraftStatus(**_status_kwargs(origin=proxy))  # type: ignore[arg-type]


def test_draft_status_rejects_expired_weakref_proxy_pending() -> None:
    import weakref

    class _IdList(list):
        pass

    holder = _IdList(["q-2"])
    proxy = weakref.proxy(holder)
    del holder

    with pytest.raises(DatasetValidationError, match="pending_query_ids"):
        DatasetDraftStatus(**_status_kwargs(pending_query_ids=proxy))  # type: ignore[arg-type]


def test_draft_status_rejects_malformed_unicode_array_pending() -> None:
    import array
    import sys

    values = array.array("u")
    if values.itemsize == 2:
        values.frombytes((0xD800).to_bytes(2, sys.byteorder))
    else:
        values.frombytes(b"\xff" * 4)

    with pytest.raises(DatasetValidationError, match="pending_query_ids"):
        DatasetDraftStatus(**_status_kwargs(pending_query_ids=values))  # type: ignore[arg-type]


class _EvilInt(int):
    def __lt__(self, other: object) -> bool:
        return False

    def __add__(self, other: object) -> int:
        return 999

    def __int__(self) -> int:
        return 999


def test_draft_status_rejects_evil_int_subclass_counts() -> None:
    with pytest.raises(DatasetValidationError, match="complete_query_count"):
        DatasetDraftStatus(
            **_status_kwargs(complete_query_count=_EvilInt(-2))  # type: ignore[arg-type]
        )


def test_draft_status_normalizes_genuine_int_subclass_counts() -> None:
    class Count(int):
        pass

    status = DatasetDraftStatus(
        **_status_kwargs(query_count=Count(2), complete_query_count=Count(1))  # type: ignore[arg-type]
    )

    assert type(status.query_count) is int
    assert type(status.complete_query_count) is int


def test_draft_status_rejects_class_spoofing_count() -> None:
    from unittest.mock import Mock

    spoofed = Mock(spec=int)

    with pytest.raises(DatasetValidationError, match="query_count"):
        DatasetDraftStatus(**_status_kwargs(query_count=spoofed))  # type: ignore[arg-type]


class _EvilStr(str):
    def strip(self, *args: object) -> str:
        return "x"

    def encode(self, *args: object, **kwargs: object) -> bytes:
        return b"x"


def test_draft_status_rejects_evil_str_subclass_pending_ids() -> None:
    with pytest.raises(DatasetValidationError, match="pending_query_ids"):
        DatasetDraftStatus(
            **_status_kwargs(pending_query_ids=(_EvilStr("\ud800bad"),))  # type: ignore[arg-type]
        )
    with pytest.raises(DatasetValidationError, match="pending_query_ids"):
        DatasetDraftStatus(
            **_status_kwargs(pending_query_ids=(_EvilStr("   "),))  # type: ignore[arg-type]
        )
