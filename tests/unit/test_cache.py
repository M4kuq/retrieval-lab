"""Safety and reuse tests for the internal JSON artifact cache."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import cast

import pytest

import retrieval_lab.runner as runner_module
from retrieval_lab import (
    DenseRetriever,
    Document,
    EmbeddingModelMetadata,
    EvaluationQuery,
    EvaluationRunner,
    HybridRetriever,
    KeywordRetriever,
)
from retrieval_lab.artifacts import cache as cache_module
from retrieval_lab.artifacts.cache import (
    CacheCapacityError,
    CacheRead,
    CacheStatus,
    canonical_json_bytes,
    chunk_path,
    dense_index_hash,
    dense_index_path,
    read_chunk_artifact,
    read_dense_index_artifact,
    write_chunk_artifact,
    write_dense_index_artifact,
)
from retrieval_lab.domain import JSONValue
from retrieval_lab.exceptions import EvaluationError, RetrieverContractError
from retrieval_lab.models import Chunk


def _chunk(identifier: str = "chunk") -> Chunk:
    return Chunk(
        id=identifier,
        document_id="document",
        text="chunk text",
        start_offset=0,
        end_offset=10,
        metadata={"source": "fixture"},
    )


class _Backend:
    def __init__(self, *, model_id: str = "fake/model", revision: str = "rev") -> None:
        self.cache_identity = {"model_id": model_id, "revision": revision}
        self.metadata = EmbeddingModelMetadata(
            model_id=model_id,
            requested_revision=revision,
            resolved_revision="a" * 40,
        )
        self.calls: list[tuple[str, ...]] = []

    def encode(
        self,
        texts: Sequence[str],
        *,
        batch_size: int,
    ) -> Sequence[Sequence[float]]:
        self.calls.append(tuple(texts))
        return [[1.0, 0.0] for _ in texts]


class _IdentityBackend(_Backend):
    def __init__(self, identity: str) -> None:
        super().__init__()
        self.cache_identity = identity


class _LazyRevisionBackend:
    cache_identity = "lazy-revision-v1"

    def __init__(self) -> None:
        self.metadata = EmbeddingModelMetadata(
            model_id="fake/lazy",
            requested_revision="main",
        )
        self.calls: list[tuple[str, ...]] = []

    def encode(
        self,
        texts: Sequence[str],
        *,
        batch_size: int,
    ) -> Sequence[Sequence[float]]:
        requested = tuple(texts)
        self.calls.append(requested)
        self.metadata = EmbeddingModelMetadata(
            model_id="fake/lazy",
            requested_revision="main",
            resolved_revision="f" * 40,
        )
        return [[1.0, 0.0] for _ in texts]


class _MutableIdentityBackend:
    def __init__(self) -> None:
        self.revision = "r1"
        self.calls: list[tuple[str, ...]] = []

    @property
    def cache_identity(self) -> str:
        return self.revision

    @property
    def metadata(self) -> EmbeddingModelMetadata:
        return EmbeddingModelMetadata(
            model_id="fake/mutable",
            requested_revision="main",
            resolved_revision=self.revision,
        )

    def encode(
        self,
        texts: Sequence[str],
        *,
        batch_size: int,
    ) -> Sequence[Sequence[float]]:
        requested = tuple(texts)
        self.calls.append(requested)
        vectors: list[list[float]] = []
        for text in texts:
            if text.startswith("query: ") or ("first" in text) == (
                self.revision == "r1"
            ):
                vectors.append([1.0, 0.0])
            else:
                vectors.append([0.0, 1.0])
        return vectors


def _experiment(
    cache_dir: Path,
    backend: _Backend,
    *,
    retrievers: Sequence[DenseRetriever | HybridRetriever] | None = None,
    prompt: str = "query: ",
    document_text: str = "chunk text",
) -> object:
    dense = DenseRetriever(
        backend=backend,
        query_prompt=prompt,
    )
    selected = dense if retrievers is None else retrievers
    return EvaluationRunner(
        documents=[Document(id="document", text=document_text)],
        queries=[
            EvaluationQuery(
                id="query",
                query="find",
                relevant_document_ids={"document"},
            )
        ],
        retrievers=[selected] if isinstance(selected, DenseRetriever) else selected,
        top_k=[1],
        cache_dir=cache_dir,
    ).run()


def test_chunk_artifact_round_trip_and_generated_safe_path(tmp_path: Path) -> None:
    digest = "a" * 64
    path = write_chunk_artifact(tmp_path, digest, [_chunk()])

    assert path == chunk_path(tmp_path, digest)
    assert path.name == f"{digest}.json"
    result = read_chunk_artifact(tmp_path, digest)
    assert result.status is CacheStatus.HIT
    assert result.payload == (_chunk(),)
    assert "pickle" not in path.read_text(encoding="utf-8").lower()


@pytest.mark.parametrize(
    ("status", "payload", "reason"),
    [
        (CacheStatus.HIT, {"key": "value"}, None),
        (CacheStatus.HIT, (), None),
        (CacheStatus.MISS, None, None),
        (CacheStatus.MISS, None, "artifact does not exist"),
        (CacheStatus.CORRUPT, None, "invalid JSON"),
        (CacheStatus.VERSION_MISMATCH, None, "unknown schema"),
    ],
)
def test_cache_read_accepts_valid_outcomes(
    status: CacheStatus, payload: object, reason: str | None
) -> None:
    read = CacheRead(status, payload=payload, reason=reason)

    assert read.status is status
    assert read.payload == payload
    assert read.reason == reason


@pytest.mark.parametrize("status", ["bogus", "hit", None, 1, object()])
def test_cache_read_rejects_a_non_status_value(status: object) -> None:
    with pytest.raises(EvaluationError, match=r"CacheRead\.status"):
        CacheRead(status)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "status",
    [CacheStatus.MISS, CacheStatus.CORRUPT, CacheStatus.VERSION_MISMATCH],
)
def test_cache_read_rejects_a_payload_on_a_non_hit(status: CacheStatus) -> None:
    with pytest.raises(EvaluationError, match=r"CacheRead\.payload"):
        CacheRead(status, payload={"key": "value"})


def test_cache_read_rejects_a_hit_without_a_payload() -> None:
    with pytest.raises(EvaluationError, match=r"CacheRead\.payload"):
        CacheRead(CacheStatus.HIT)


def test_cache_read_rejects_a_reason_on_a_hit() -> None:
    with pytest.raises(EvaluationError, match=r"CacheRead\.reason"):
        CacheRead(CacheStatus.HIT, payload={"key": "value"}, reason="on a hit")


@pytest.mark.parametrize("status", [CacheStatus.HIT, CacheStatus.MISS])
@pytest.mark.parametrize("reason", [123, object(), b"bytes"])
def test_cache_read_rejects_a_non_string_reason(
    status: CacheStatus, reason: object
) -> None:
    payload = {"key": "value"} if status is CacheStatus.HIT else None
    with pytest.raises(EvaluationError, match=r"CacheRead\.reason"):
        CacheRead(status, payload=payload, reason=reason)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [float("nan"), object()])
def test_canonical_json_rejects_non_json_values(value: object) -> None:
    with pytest.raises(EvaluationError):
        canonical_json_bytes(cast(object, value))  # type: ignore[arg-type]


def test_cache_json_validation_checks_nested_key_types_before_sorting() -> None:
    with pytest.raises(EvaluationError, match="keys must be strings"):
        dense_index_hash(  # type: ignore[arg-type]
            "a" * 64,
            {"nested": {1: "bad", "good": {"also": "valid"}}},
        )


def test_cache_json_validation_wraps_cycles_and_deep_nesting() -> None:
    cyclic: dict[str, object] = {}
    cyclic["self"] = cyclic
    with pytest.raises(EvaluationError, match=r"deeply nested|canonical JSON"):
        dense_index_hash("a" * 64, cyclic)  # type: ignore[arg-type]

    deep: object = "leaf"
    for _ in range(2_000):
        deep = {"nested": deep}
    with pytest.raises(EvaluationError, match=r"deeply nested|canonical JSON"):
        dense_index_hash("a" * 64, {"deep": deep})  # type: ignore[arg-type]


def test_cache_reader_rejects_artifacts_over_its_byte_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    digest = "a" * 64
    path = chunk_path(tmp_path, digest)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"{}")
    monkeypatch.setattr(cache_module, "_MAX_CACHE_BYTES", 1)

    result = read_chunk_artifact(tmp_path, digest)

    assert result.status is CacheStatus.CORRUPT
    assert result.reason is not None and "max_bytes" in result.reason


def test_cache_writer_and_reader_share_the_same_byte_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    roundtrip_digest = "d" * 64
    write_chunk_artifact(
        tmp_path,
        roundtrip_digest,
        [_chunk()],
        max_bytes=1024 * 1024,
    )
    assert (
        read_chunk_artifact(
            tmp_path,
            roundtrip_digest,
            max_bytes=1024 * 1024,
        ).status
        is CacheStatus.HIT
    )

    digest = "c" * 64
    monkeypatch.setattr(cache_module, "_MAX_CACHE_BYTES", 1)

    with pytest.raises(EvaluationError, match="max_bytes"):
        write_chunk_artifact(tmp_path, digest, [_chunk()])
    assert not chunk_path(tmp_path, digest).exists()


def test_cache_reader_handles_short_reads_and_sysmax_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    digest = "e" * 64
    write_chunk_artifact(tmp_path, digest, [_chunk()])
    original_read = cache_module.os.read
    calls = 0

    def short_read(descriptor: int, size: int) -> bytes:
        nonlocal calls
        calls += 1
        return original_read(descriptor, min(size, 1))

    monkeypatch.setattr(cache_module.os, "read", short_read)
    result = read_chunk_artifact(tmp_path, digest, max_bytes=sys.maxsize)

    assert result.status is CacheStatus.HIT
    assert calls > 100


def test_cache_reader_detects_growth_after_fstat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    digest = "f" * 64
    write_chunk_artifact(tmp_path, digest, [_chunk()])
    original_fstat = cache_module.os.fstat

    def pretend_empty(descriptor: int) -> os.stat_result:
        result = original_fstat(descriptor)
        values = list(result)
        values[6] = 0
        return os.stat_result(values)

    monkeypatch.setattr(cache_module.os, "fstat", pretend_empty)
    result = read_chunk_artifact(tmp_path, digest, max_bytes=1)

    assert result.status is CacheStatus.CORRUPT
    assert result.reason is not None and "max_bytes" in result.reason


def test_cache_reader_rejects_fifo_without_blocking(tmp_path: Path) -> None:
    if not hasattr(os, "mkfifo"):
        pytest.skip("named pipes are unavailable")
    digest = "b" * 64
    path = chunk_path(tmp_path, digest)
    path.parent.mkdir(parents=True)
    try:
        os.mkfifo(path)
    except OSError:
        pytest.skip("named pipes are unavailable")

    result = read_chunk_artifact(tmp_path, digest)

    assert result.status is CacheStatus.CORRUPT


def test_runner_skips_oversize_cache_and_reuses_sufficient_cache(
    tmp_path: Path,
) -> None:
    documents = [Document(id="document", text="chunk text")]
    queries = [
        EvaluationQuery(
            id="query",
            query="chunk",
            relevant_document_ids={"document"},
        )
    ]
    skipped = EvaluationRunner(
        documents=documents,
        queries=queries,
        strategies=["keyword"],
        top_k=[1],
        cache_dir=tmp_path / "tiny",
        cache_max_bytes=1,
    ).run()
    skipped_events = skipped.manifest["runtime"]["cache_events"]  # type: ignore[index]
    skipped_event = skipped_events[0]  # type: ignore[index]
    assert skipped_event["status"] == "skipped"  # type: ignore[index]

    first = EvaluationRunner(
        documents=documents,
        queries=queries,
        strategies=["keyword"],
        top_k=[1],
        cache_dir=tmp_path / "sufficient",
        cache_max_bytes=1024 * 1024,
    ).run()
    second = EvaluationRunner(
        documents=documents,
        queries=queries,
        strategies=["keyword"],
        top_k=[1],
        cache_dir=tmp_path / "sufficient",
        cache_max_bytes=1024 * 1024,
    ).run()
    assert first.run_id == second.run_id
    warm_event = second.manifest["runtime"]["cache_events"][0]  # type: ignore[index]
    assert warm_event["status"] == "hit"  # type: ignore[index]


def test_cache_path_rejects_bytes_root(tmp_path: Path) -> None:
    with pytest.raises(EvaluationError, match="text path"):
        chunk_path(cast(str, bytes(tmp_path)), "a" * 64)


@pytest.mark.parametrize("bad_hash", ["../escape", "A" * 64, "0" * 63, "0" * 65])
def test_cache_paths_reject_non_lowercase_content_hashes(
    tmp_path: Path, bad_hash: str
) -> None:
    with pytest.raises(EvaluationError):
        chunk_path(tmp_path, bad_hash)
    with pytest.raises(EvaluationError):
        dense_index_path(tmp_path, index_hash=bad_hash)


def test_dense_identity_is_hashed_into_a_cross_platform_safe_path(
    tmp_path: Path,
) -> None:
    path = dense_index_path(
        tmp_path,
        index_hash="0" * 64,
        retriever_identity={"name": "../../CON", "model": "a:b\\c"},
    )

    assert "CON" not in path.parts
    assert ".." not in path.parts[len(tmp_path.parts) :]
    assert path.parent.name.isalnum()


def test_atomic_write_replaces_from_the_same_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[Path, Path]] = []
    original_replace = cache_module.os.replace

    def recording_replace(source: str | Path, destination: str | Path) -> None:
        source_path = Path(source)
        destination_path = Path(destination)
        calls.append((source_path, destination_path))
        original_replace(source_path, destination_path)

    monkeypatch.setattr(cache_module.os, "replace", recording_replace)
    target = write_chunk_artifact(tmp_path, "9" * 64, [_chunk()])

    assert calls == [(calls[0][0], target)]
    assert calls[0][0].parent == target.parent
    assert not calls[0][0].exists()


@pytest.mark.parametrize(
    "payload",
    [{"text": "\ud800"}, {"value": float("nan")}, {"value": float("inf")}],
)
def test_atomic_write_rejects_payloads_that_are_not_canonical_json(
    tmp_path: Path, payload: dict[str, JSONValue]
) -> None:
    target = tmp_path / "cache" / "artifact.json"

    with pytest.raises(EvaluationError, match="cache artifact is not canonical JSON"):
        cache_module._atomic_write(target, payload)

    assert not target.exists()
    assert list(target.parent.iterdir()) == []


def test_cache_parent_creation_failures_are_typed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_mkdir(*args: object, **kwargs: object) -> None:
        raise OSError("permission denied")

    monkeypatch.setattr(Path, "mkdir", fail_mkdir)
    with pytest.raises(EvaluationError, match="atomically write"):
        write_chunk_artifact(tmp_path / "cache", "a" * 64, [_chunk()])


def test_chunk_cache_distinguishes_missing_corrupt_and_unknown_schema(
    tmp_path: Path,
) -> None:
    digest = "b" * 64
    assert read_chunk_artifact(tmp_path, digest).status is CacheStatus.MISS
    path = chunk_path(tmp_path, digest)
    path.parent.mkdir(parents=True)
    path.write_text("not json", encoding="utf-8")
    assert read_chunk_artifact(tmp_path, digest).status is CacheStatus.CORRUPT
    path.write_text(
        json.dumps(
            {
                "artifact_type": "retrieval_lab.chunk",
                "chunk_hash": digest,
                "chunks": [],
                "count": 0,
                "schema_version": 999,
            }
        ),
        encoding="utf-8",
    )
    assert read_chunk_artifact(tmp_path, digest).status is CacheStatus.VERSION_MISMATCH


@pytest.mark.parametrize(
    "edited_text",
    [
        pytest.param(
            lambda text: text.replace(
                '"schema_version":1', '"schema_version":999,"schema_version":1'
            ),
            id="duplicate-key",
        ),
        pytest.param(
            lambda text: text.removesuffix("\n")[:-1] + ',"extra":NaN}',
            id="non-finite-constant",
        ),
        pytest.param(
            lambda text: text.removesuffix("\n")[:-1] + ',"extra":1e400}',
            id="non-finite-number",
        ),
    ],
)
def test_chunk_cache_rejects_duplicate_keys_and_non_finite_constants(
    tmp_path: Path, edited_text: Callable[[str], str]
) -> None:
    digest = "b" * 64
    path = write_chunk_artifact(tmp_path, digest, [_chunk()])
    text = path.read_text(encoding="utf-8")
    edited = edited_text(text)
    assert edited != text
    path.write_text(edited, encoding="utf-8")
    result = read_chunk_artifact(tmp_path, digest)
    assert result.status is CacheStatus.CORRUPT
    assert result.payload is None


def test_dense_artifact_round_trip_validates_shared_ids_and_model_identity(
    tmp_path: Path,
) -> None:
    chunks = [_chunk("a"), _chunk("b")]
    settings = {"name": "dense", "model_id": "fake/model", "revision": "r"}
    chunk_hash = "c" * 64
    index_hash = dense_index_hash(chunk_hash, settings)
    identity = {"name": "dense", "settings": settings}
    write_dense_index_artifact(
        tmp_path,
        index_hash=index_hash,
        chunk_hash=chunk_hash,
        retriever_identity=identity,
        chunks=chunks,
        vectors=((1.0, 0.0), (0.0, 1.0)),
        dimension=2,
        model_id="fake/model",
        requested_revision="r",
        resolved_revision="d" * 40,
    )
    result = read_dense_index_artifact(
        tmp_path,
        index_hash=index_hash,
        chunk_hash=chunk_hash,
        retriever_identity=identity,
        chunks=chunks,
        model_id="fake/model",
        requested_revision="r",
    )
    assert result.status is CacheStatus.HIT
    assert cast(dict[str, object], result.payload)["dimension"] == 2

    wrong = read_dense_index_artifact(
        tmp_path,
        index_hash=index_hash,
        chunk_hash=chunk_hash,
        retriever_identity=identity,
        chunks=[_chunk("a")],
        model_id="fake/model",
        requested_revision="r",
    )
    assert wrong.status is CacheStatus.CORRUPT
    revision_mismatch = read_dense_index_artifact(
        tmp_path,
        index_hash=index_hash,
        chunk_hash=chunk_hash,
        retriever_identity=identity,
        chunks=chunks,
        model_id="fake/model",
        requested_revision="r",
        expected_resolved_revision="e" * 40,
    )
    assert revision_mismatch.status is CacheStatus.CORRUPT


def test_dense_reader_rejects_bad_schema_fields_and_values(tmp_path: Path) -> None:
    chunks = [_chunk("a")]
    settings = {"name": "dense"}
    chunk_hash = "f" * 64
    index_hash = dense_index_hash(chunk_hash, settings)
    identity = {"name": "dense"}
    path = write_dense_index_artifact(
        tmp_path,
        index_hash=index_hash,
        chunk_hash=chunk_hash,
        retriever_identity=identity,
        chunks=chunks,
        vectors=((1.0, 0.0),),
        dimension=2,
        model_id="model",
        requested_revision=None,
        resolved_revision=None,
    )
    original = json.loads(path.read_text(encoding="utf-8"))
    mutations = [
        {"extra": 1},
        {"artifact_type": "other"},
        {"chunk_hash": "0" * 64},
        {"implementation_version": "old"},
        {"dtype": "float32"},
        {"retriever_identity": {"other": True}},
        {"model": []},
        {"model": {"model_id": "model"}},
        {
            "model": {
                "model_id": "other",
                "requested_revision": None,
                "resolved_revision": None,
            }
        },
        {
            "model": {
                "model_id": "model",
                "requested_revision": None,
                "resolved_revision": " ",
            }
        },
        {"shape": [2, 2]},
        {"vectors": [[0.5, 0.5]]},
        {"vectors": [[0.0, 0.0]]},
    ]
    for mutation in mutations:
        payload = dict(original)
        payload.update(mutation)
        path.write_text(json.dumps(payload), encoding="utf-8")
        read = read_dense_index_artifact(
            tmp_path,
            index_hash=index_hash,
            chunk_hash=chunk_hash,
            retriever_identity=identity,
            chunks=chunks,
            model_id="model",
            requested_revision=None,
        )
        assert read.status in {CacheStatus.CORRUPT, CacheStatus.VERSION_MISMATCH}


@pytest.mark.parametrize(
    ("vectors", "dimension"),
    [
        (((0.0, 0.0),), 2),
        (((1.0,),), 2),
        (((float("nan"), 1.0),), 2),
        (((10**400, 1.0),), 2),
    ],
)
def test_dense_artifact_writer_rejects_unsafe_vectors(
    tmp_path: Path,
    vectors: Sequence[Sequence[float]],
    dimension: int,
) -> None:
    with pytest.raises(EvaluationError):
        write_dense_index_artifact(
            tmp_path,
            index_hash="d" * 64,
            chunk_hash="e" * 64,
            retriever_identity={"name": "dense"},
            chunks=[_chunk()],
            vectors=vectors,
            dimension=dimension,
            model_id="model",
            requested_revision=None,
            resolved_revision=None,
        )


def test_runner_dense_cache_hit_skips_document_encode_and_keeps_run_id(
    tmp_path: Path,
) -> None:
    first_backend = _Backend()
    first = _experiment(tmp_path, first_backend)
    second_backend = _Backend()
    second = _experiment(tmp_path, second_backend)

    assert len(first_backend.calls) == 2
    assert len(second_backend.calls) == 1  # query encoding only
    assert first.run_id == second.run_id  # type: ignore[union-attr]
    assert second.manifest["runtime"]["cache_events"][1]["status"] == "hit"  # type: ignore[index,union-attr]
    assert str(tmp_path) not in second.to_json()  # type: ignore[union-attr]


def test_custom_backend_identity_prevents_dense_cache_reuse(tmp_path: Path) -> None:
    first_backend = _IdentityBackend("first")
    _experiment(tmp_path, first_backend)
    second_backend = _IdentityBackend("second")
    result = _experiment(tmp_path, second_backend)

    assert len(second_backend.calls) == 2
    event = result.manifest["runtime"]["cache_events"][1]  # type: ignore[index]
    assert event["status"] != "hit"  # type: ignore[index]


@pytest.mark.parametrize("change", ["corpus", "prompt", "revision"])
def test_dense_cache_key_changes_when_reproducibility_inputs_change(
    tmp_path: Path,
    change: str,
) -> None:
    _experiment(tmp_path, _Backend())
    backend = _Backend(revision="next" if change == "revision" else "rev")
    _experiment(
        tmp_path,
        backend,
        prompt="question: " if change == "prompt" else "query: ",
        document_text="chunk text changed" if change == "corpus" else "chunk text",
    )

    assert len(backend.calls) == 2


def test_chunk_cache_is_usable_without_dense_retrieval(tmp_path: Path) -> None:
    def run() -> object:
        return EvaluationRunner(
            documents=[Document(id="document", text="chunk text")],
            queries=[
                EvaluationQuery(
                    id="query",
                    query="chunk",
                    relevant_document_ids={"document"},
                )
            ],
            retrievers=[KeywordRetriever()],
            top_k=[1],
            cache_dir=tmp_path,
        ).run()

    first = run()
    second = run()

    assert first.run_id == second.run_id  # type: ignore[union-attr]
    events = second.manifest["runtime"]["cache_events"]  # type: ignore[index,union-attr]
    assert events[0]["artifact"] == "chunks"  # type: ignore[index]
    assert events[0]["status"] == "hit"  # type: ignore[index]
    assert events[0]["duration_ms"] >= 0.0  # type: ignore[index]


def test_runner_corrupt_dense_cache_rebuilds_with_explicit_status(
    tmp_path: Path,
) -> None:
    _experiment(tmp_path, _Backend())
    index_file = next((tmp_path / "indexes").glob("*/*.json"))
    index_file.write_text("{}", encoding="utf-8")

    backend = _Backend()
    result = _experiment(tmp_path, backend)
    assert len(backend.calls) == 2
    event = result.manifest["runtime"]["cache_events"][1]  # type: ignore[index]
    assert event["status"] == "version_mismatch"


def test_shared_dense_instance_inside_hybrid_is_encoded_once(tmp_path: Path) -> None:
    backend = _Backend()
    dense = DenseRetriever(backend=backend)
    hybrid = HybridRetriever([dense, KeywordRetriever()], candidate_k=2)
    # Both top-level and Hybrid use the same first Dense object.
    result = EvaluationRunner(
        documents=[Document(id="document", text="chunk text")],
        queries=[
            EvaluationQuery(
                id="query",
                query="find",
                relevant_document_ids={"document"},
            )
        ],
        retrievers=[dense, hybrid],
        top_k=[1],
        cache_dir=tmp_path,
    ).run()
    assert result.run_id
    assert backend.calls.count(("passage: chunk text",)) == 1


def test_lazy_resolved_revision_uses_stable_storage_key_and_logical_hash(
    tmp_path: Path,
) -> None:
    first_backend = _LazyRevisionBackend()
    first = _experiment(tmp_path, first_backend)
    first_event = first.manifest["runtime"]["cache_events"][1]  # type: ignore[index]

    second_backend = _LazyRevisionBackend()
    second = _experiment(tmp_path, second_backend)
    second_event = second.manifest["runtime"]["cache_events"][1]  # type: ignore[index]

    assert first_event["status"] == "miss"
    assert second_event["status"] == "hit"
    assert first_event["storage_index_hash"] == second_event["storage_index_hash"]
    assert first_event["index_hash"] == first.manifest["index_hashes"]["dense"]  # type: ignore[index]
    assert second_event["index_hash"] == second.manifest["index_hashes"]["dense"]  # type: ignore[index]
    assert first_event["storage_index_hash"] != first_event["index_hash"]
    assert first.run_id == second.run_id
    assert first_backend.calls == [
        ("passage: chunk text",),
        ("query: find",),
    ]
    assert second_backend.calls == [("query: find",)]


def test_same_dense_instance_reindexes_when_backend_identity_changes(
    tmp_path: Path,
) -> None:
    backend = _MutableIdentityBackend()
    dense = DenseRetriever(backend=backend)
    runner = EvaluationRunner(
        documents=[
            Document(id="first", text="first"),
            Document(id="second", text="second"),
        ],
        queries=[
            EvaluationQuery(
                id="query",
                query="find",
                relevant_document_ids={"second"},
            )
        ],
        retrievers=[dense],
        top_k=[1],
        cache_dir=tmp_path,
    )

    first = runner.run()
    backend.revision = "r2"
    second = runner.run()

    assert first.query_results["dense"][0].retrieved_ids == ("first",)
    assert second.query_results["dense"][0].retrieved_ids == ("second",)
    assert backend.calls.count(("passage: first", "passage: second")) == 2
    assert first.run_id != second.run_id


def test_hybrid_build_time_includes_cached_dense_preparation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = iter(
        [
            0,
            1_000_000,  # chunk cache
            2_000_000,
            7_000_000,  # Dense cache preparation
            8_000_000,
            10_000_000,  # Hybrid index call
            11_000_000,
            12_000_000,  # query search
        ]
    )
    monkeypatch.setattr("retrieval_lab.runner.perf_counter_ns", lambda: next(clock))
    dense = DenseRetriever(backend=_Backend())
    hybrid = HybridRetriever([dense, KeywordRetriever()], candidate_k=2)

    result = EvaluationRunner(
        documents=[Document(id="document", text="chunk text")],
        queries=[
            EvaluationQuery(
                id="query",
                query="find",
                relevant_document_ids={"document"},
            )
        ],
        retrievers=[hybrid],
        top_k=[1],
        cache_dir=tmp_path,
    ).run()

    runtime = result.manifest["runtime"]
    assert runtime["build_ms"] == {"hybrid": 8.0}  # type: ignore[index]


def test_runtime_manifest_never_serializes_cache_path_or_environment_secret(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "absolute-secret-cache-path"
    monkeypatch.setenv("RETRIEVAL_LAB_TEST_SECRET", "do-not-record-this-value")

    result = EvaluationRunner(
        documents=[Document(id="document", text="chunk text")],
        queries=[
            EvaluationQuery(
                id="query",
                query="find",
                relevant_document_ids={"document"},
            )
        ],
        retrievers=[KeywordRetriever()],
        top_k=[1],
        cache_dir=cache_dir,
    ).run()

    serialized = result.to_json()
    assert str(cache_dir) not in serialized
    assert "absolute-secret-cache-path" not in serialized
    assert "RETRIEVAL_LAB_TEST_SECRET" not in serialized
    assert "do-not-record-this-value" not in serialized


class _FailingBackend(_Backend):
    def __init__(self, error: Exception) -> None:
        super().__init__()
        self._error = error

    def encode(
        self,
        texts: Sequence[str],
        *,
        batch_size: int,
    ) -> Sequence[Sequence[float]]:
        raise self._error


def test_runner_dense_cache_rebuild_propagates_wrapped_backend_failure(
    tmp_path: Path,
) -> None:
    with pytest.raises(RetrieverContractError, match="dense embedding backend failed"):
        _experiment(tmp_path, _FailingBackend(RuntimeError("encode exploded")))


def test_runner_dense_cache_rebuild_wraps_unexpected_export_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken_export(self: DenseRetriever) -> object:
        raise RuntimeError("export exploded")

    monkeypatch.setattr(DenseRetriever, "_cache_export", broken_export)

    with pytest.raises(EvaluationError, match="cache rebuild failed"):
        _experiment(tmp_path, _Backend())


def test_runner_dense_cache_rebuild_propagates_contract_error(
    tmp_path: Path,
) -> None:
    with pytest.raises(RetrieverContractError, match="backend contract failure"):
        _experiment(
            tmp_path,
            _FailingBackend(RetrieverContractError("backend contract failure")),
        )


def test_runner_dense_cache_restore_failure_rebuilds_and_marks_event_corrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _experiment(tmp_path, _Backend())

    def broken_restore(
        self: DenseRetriever,
        chunks: Sequence[Chunk],
        vectors: object,
        *,
        resolved_revision: str | None,
    ) -> None:
        raise RuntimeError("restore exploded")

    monkeypatch.setattr(DenseRetriever, "_cache_restore", broken_restore)
    backend = _Backend()
    result = _experiment(tmp_path, backend)

    event = result.manifest["runtime"]["cache_events"][1]  # type: ignore[index,union-attr]
    assert event["status"] == "corrupt"  # type: ignore[index]
    assert event["reason"] == "restore exploded"  # type: ignore[index]
    assert len(backend.calls) == 2


def test_runner_dense_cache_write_over_capacity_is_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def over_capacity(*args: object, **kwargs: object) -> object:
        raise CacheCapacityError("dense artifact too large")

    monkeypatch.setattr(runner_module, "write_dense_index_artifact", over_capacity)
    result = _experiment(tmp_path, _Backend())

    event = result.manifest["runtime"]["cache_events"][1]  # type: ignore[index,union-attr]
    assert event["status"] == "skipped"  # type: ignore[index]
    assert event["reason"] == "cache artifact exceeds configured capacity"  # type: ignore[index]


def _tampered_chunk_read(
    tmp_path: Path, mutate: Callable[[dict[str, object]], None]
) -> object:
    path = write_chunk_artifact(tmp_path, "a" * 64, [_chunk()])
    payload = json.loads(path.read_text(encoding="utf-8"))
    mutate(payload)
    path.write_bytes(canonical_json_bytes(payload) + b"\n")
    return read_chunk_artifact(tmp_path, "a" * 64)


@pytest.mark.parametrize(
    ("key", "value", "reason"),
    [
        ("artifact_type", "other", "unexpected chunk artifact type"),
        ("chunk_hash", "b" * 64, "chunk hash mismatch"),
        ("count", 5, "chunk count mismatch"),
        ("chunks", {}, "chunks must be a list"),
        ("chunks", ["x"], "chunks[0] must be an object"),
    ],
)
def test_read_chunk_artifact_rejects_tampered_fields(
    tmp_path: Path, key: str, value: object, reason: str
) -> None:
    result = _tampered_chunk_read(
        tmp_path, lambda payload: payload.__setitem__(key, value)
    )

    assert result.status is CacheStatus.CORRUPT  # type: ignore[attr-defined]
    assert result.reason == reason  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ("mutate", "reason"),
    [
        (
            lambda payload: payload["chunks"][0].pop("text"),
            "chunks[0] has invalid fields",
        ),
        (
            lambda payload: payload["chunks"][0].__setitem__("start_offset", "zero"),
            "chunks[0] is invalid",
        ),
        (
            lambda payload: payload.__setitem__(
                "chunks", [payload["chunks"][0], payload["chunks"][0]]
            ),
            "duplicate chunk id 'chunk'",
        ),
        (
            lambda payload: payload["chunks"][0].__setitem__("text", "tampered text"),
            "chunk content hash mismatch",
        ),
    ],
)
def test_read_chunk_artifact_rejects_tampered_chunk_records(
    tmp_path: Path,
    mutate: Callable[[dict[str, object]], None],
    reason: str,
) -> None:
    result = _tampered_chunk_read(tmp_path, mutate)

    assert result.status is CacheStatus.CORRUPT  # type: ignore[attr-defined]
    assert result.reason == reason  # type: ignore[attr-defined]


def test_read_chunk_artifact_rejects_non_object_root(tmp_path: Path) -> None:
    path = chunk_path(tmp_path, "a" * 64)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"[1, 2]\n")

    result = read_chunk_artifact(tmp_path, "a" * 64)

    assert result.status is CacheStatus.CORRUPT
    assert result.reason == "artifact root must be an object"


def test_read_chunk_artifact_reports_oversized_artifact(tmp_path: Path) -> None:
    write_chunk_artifact(tmp_path, "a" * 64, [_chunk()])

    result = read_chunk_artifact(tmp_path, "a" * 64, max_bytes=8)

    assert result.status is CacheStatus.CORRUPT
    assert result.reason is not None
    assert "exceeds max_bytes" in result.reason


@pytest.mark.parametrize(
    ("cache_dir", "expected"),
    [
        ("", "cache_dir must not be empty"),
        ("   ", "cache_dir must not be empty"),
        (b"bytes", "cache_dir must be a text path"),
        (123, "cache_dir must be a valid path"),
    ],
)
def test_write_chunk_artifact_rejects_invalid_cache_dir(
    cache_dir: object, expected: str
) -> None:
    with pytest.raises(EvaluationError, match=expected):
        write_chunk_artifact(cache_dir, "a" * 64, [_chunk()])  # type: ignore[arg-type]


@pytest.mark.parametrize("max_bytes", [0, -1, True])
def test_cache_artifact_rejects_invalid_max_bytes(
    tmp_path: Path, max_bytes: object
) -> None:
    with pytest.raises(
        EvaluationError, match="cache max_bytes must be a positive integer"
    ):
        write_chunk_artifact(
            tmp_path,
            "a" * 64,
            [_chunk()],
            max_bytes=max_bytes,  # type: ignore[arg-type]
        )

    with pytest.raises(
        EvaluationError, match="cache max_bytes must be a positive integer"
    ):
        read_chunk_artifact(tmp_path, "a" * 64, max_bytes=max_bytes)  # type: ignore[arg-type]


def test_cache_artifact_normalizes_int_subclass_max_bytes(tmp_path: Path) -> None:
    class BrokenAddInt(int):
        def __add__(self, other: object) -> int:
            return 0

    class LyingIntInt(int):
        def __int__(self) -> int:
            return 0

    digest = "a" * 64
    for limit in (BrokenAddInt(1024 * 1024), LyingIntInt(1024 * 1024)):
        write_chunk_artifact(tmp_path, digest, [_chunk()], max_bytes=limit)

        result = read_chunk_artifact(tmp_path, digest, max_bytes=limit)

        assert result.status is CacheStatus.HIT


def test_cache_artifact_rejects_class_spoofing_max_bytes(tmp_path: Path) -> None:
    class Impostor:
        @property
        def __class__(self) -> type[int]:
            return int

    with pytest.raises(
        EvaluationError, match="cache max_bytes must be a positive integer"
    ):
        read_chunk_artifact(tmp_path, "a" * 64, max_bytes=Impostor())  # type: ignore[arg-type]


def test_cache_artifact_validates_the_stored_int_value(tmp_path: Path) -> None:
    class LyingIntInt(int):
        def __int__(self) -> int:
            return 5

    with pytest.raises(
        EvaluationError, match="cache max_bytes must be a positive integer"
    ):
        read_chunk_artifact(tmp_path, "a" * 64, max_bytes=LyingIntInt(0))


@pytest.mark.parametrize(
    ("chunks", "expected"),
    [
        (123, "chunks must be a sequence"),
        ([object()], "chunks must contain only Chunk records"),
    ],
)
def test_write_chunk_artifact_rejects_invalid_chunks(
    tmp_path: Path, chunks: object, expected: str
) -> None:
    with pytest.raises(EvaluationError, match=expected):
        write_chunk_artifact(tmp_path, "a" * 64, chunks)  # type: ignore[arg-type]


def test_write_chunk_artifact_revalidates_chunk_metadata(tmp_path: Path) -> None:
    chunk = _chunk()
    object.__setattr__(chunk, "metadata", {"score": float("nan")})

    with pytest.raises(EvaluationError, match="must not contain NaN or infinity"):
        write_chunk_artifact(tmp_path, "a" * 64, [chunk])


def test_write_chunk_artifact_rejects_unsupported_metadata_type(
    tmp_path: Path,
) -> None:
    chunk = _chunk()
    object.__setattr__(chunk, "metadata", {"callback": object()})

    with pytest.raises(
        EvaluationError, match="contains unsupported JSON value type object"
    ):
        write_chunk_artifact(tmp_path, "a" * 64, [chunk])


def test_write_chunk_artifact_normalizes_tuple_metadata(tmp_path: Path) -> None:
    chunk = _chunk()
    object.__setattr__(chunk, "metadata", {"tags": ("a", "b")})

    write_chunk_artifact(tmp_path, "a" * 64, [chunk])
    result = read_chunk_artifact(tmp_path, "a" * 64)

    assert result.status is CacheStatus.HIT
    assert isinstance(result.payload, tuple)
    assert result.payload[0].metadata == {"tags": ["a", "b"]}


def test_write_chunk_artifact_rejects_unencodable_text(tmp_path: Path) -> None:
    chunk = Chunk(
        id="c",
        document_id="d",
        text="x",
        start_offset=0,
        end_offset=1,
        metadata={},
    )
    object.__setattr__(chunk, "text", "\ud800")

    with pytest.raises(EvaluationError, match="cache artifact is not canonical JSON"):
        write_chunk_artifact(tmp_path, "a" * 64, [chunk])

    assert not chunk_path(tmp_path, "a" * 64).exists()


def test_write_chunk_artifact_normalizes_float_metadata(tmp_path: Path) -> None:
    chunk = _chunk()
    object.__setattr__(chunk, "metadata", {"score": 1.5})

    write_chunk_artifact(tmp_path, "a" * 64, [chunk])
    result = read_chunk_artifact(tmp_path, "a" * 64)

    assert result.status is CacheStatus.HIT
    assert isinstance(result.payload, tuple)
    assert result.payload[0].metadata == {"score": 1.5}


def test_write_chunk_artifact_reports_replace_failure_and_cleans_up(
    tmp_path: Path,
) -> None:
    destination = chunk_path(tmp_path, "a" * 64)
    destination.mkdir(parents=True)

    with pytest.raises(
        EvaluationError, match="could not atomically write cache artifact"
    ):
        write_chunk_artifact(tmp_path, "a" * 64, [_chunk()])

    assert list(tmp_path.rglob("*.tmp")) == []


@pytest.mark.parametrize("error", [OSError("denied"), FileNotFoundError("gone")])
def test_write_chunk_artifact_ignores_temporary_cleanup_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: OSError
) -> None:
    destination = chunk_path(tmp_path, "a" * 64)
    destination.mkdir(parents=True)

    def failing_unlink(self: Path, missing_ok: bool = False) -> None:
        raise error

    monkeypatch.setattr(Path, "unlink", failing_unlink)

    with pytest.raises(
        EvaluationError, match="could not atomically write cache artifact"
    ):
        write_chunk_artifact(tmp_path, "a" * 64, [_chunk()])


def _dense_write_kwargs(tmp_path: Path) -> dict[str, object]:
    return {
        "cache_dir": tmp_path,
        "index_hash": "a" * 64,
        "chunk_hash": "b" * 64,
        "retriever_identity": {"name": "dense"},
        "chunks": [_chunk()],
        "vectors": [[1.0, 0.0]],
        "dimension": 2,
        "model_id": "model",
        "requested_revision": None,
        "resolved_revision": None,
    }


@pytest.mark.parametrize(
    ("override", "expected"),
    [
        ({"model_id": ""}, "model_id must be a non-empty string"),
        ({"model_id": "   "}, "model_id must be a non-empty string"),
        ({"requested_revision": 5}, "requested_revision must be a string or None"),
        ({"resolved_revision": 5}, "resolved_revision must be a string or None"),
        ({"chunks": [object()]}, "chunks must contain only Chunk records"),
        ({"dimension": 0}, "dimension must be a positive integer"),
        ({"dimension": True}, "dimension must be a positive integer"),
        ({"vectors": []}, "vector count does not match chunk count"),
        ({"vectors": [["x", 0.0]]}, "vectors must contain numeric values"),
        ({"vectors": [[True, 0.0]]}, "vectors must contain numeric values"),
    ],
)
def test_write_dense_index_artifact_rejects_invalid_inputs(
    tmp_path: Path, override: dict[str, object], expected: str
) -> None:
    kwargs = _dense_write_kwargs(tmp_path)
    kwargs.update(override)

    with pytest.raises(EvaluationError, match=expected):
        write_dense_index_artifact(**kwargs)  # type: ignore[arg-type]


def test_write_dense_index_artifact_rejects_duplicate_chunk_ids(
    tmp_path: Path,
) -> None:
    kwargs = _dense_write_kwargs(tmp_path)
    kwargs["chunks"] = [_chunk(), _chunk()]
    kwargs["vectors"] = [[1.0, 0.0], [1.0, 0.0]]

    with pytest.raises(EvaluationError, match="chunks must have unique IDs"):
        write_dense_index_artifact(**kwargs)  # type: ignore[arg-type]
