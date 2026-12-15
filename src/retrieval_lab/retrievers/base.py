"""Base contract for synchronous retrievers."""

import json
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence

from retrieval_lab.domain._validation import require_positive_int
from retrieval_lab.exceptions import RetrieverContractError
from retrieval_lab.models import Chunk, JSONValue, SearchResult


def _validate_top_k(top_k: int) -> None:
    require_positive_int(
        top_k,
        field_name="top_k",
        error_type=RetrieverContractError,
        message="top_k must be a positive integer; for example, top_k=5",
    )


def _validate_query(query: str) -> None:
    if not isinstance(query, str):
        raise RetrieverContractError("query must be a string")


def validate_search_arguments(query: str, top_k: int) -> None:
    """Validate the ``top_k`` and ``query`` arguments shared by ``search``."""

    _validate_top_k(top_k)
    _validate_query(query)


def _ranked_results(
    scored: Sequence[tuple[float, Chunk]], top_k: int
) -> list[SearchResult]:
    """Build results sorted by descending score, then chunk ID, cut at ``top_k``."""

    ordered = sorted(scored, key=lambda item: (-item[0], item[1].id))
    return [
        SearchResult(
            chunk_id=chunk.id,
            document_id=chunk.document_id,
            text=chunk.text,
            score=float(score),
            rank=rank,
            metadata=dict(chunk.metadata),
        )
        for rank, (score, chunk) in enumerate(ordered[:top_k], start=1)
    ]


def _chunk_payload(chunk: Chunk) -> dict[str, object]:
    """Return the stable logical payload retained by built-in indexes."""

    return {
        "document_id": chunk.document_id,
        "end_offset": chunk.end_offset,
        "id": chunk.id,
        "metadata": dict(chunk.metadata),
        "start_offset": chunk.start_offset,
        "text": chunk.text,
    }


def _serialized_index_size_bytes(value: object) -> int:
    """Return the UTF-8 size of a deterministic logical index payload."""

    try:
        payload = json.dumps(
            value,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    except UnicodeEncodeError as exc:
        raise RetrieverContractError(
            "index payload contains text that cannot be encoded as UTF-8"
        ) from exc
    return len(payload)


class BaseRetriever(ABC):
    """Contract implemented by synchronous, index-backed retrievers."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the stable strategy name used in evaluation results."""

    @abstractmethod
    def index(self, chunks: Sequence[Chunk]) -> None:
        """Replace the retriever index with the supplied chunks."""

    @abstractmethod
    def search(self, query: str, top_k: int) -> list[SearchResult]:
        """Return at most ``top_k`` results in deterministic best-first order."""

    @property
    def settings(self) -> Mapping[str, JSONValue]:
        """Return deterministic settings recorded in an evaluation manifest.

        Subclasses may extend this mapping with their algorithm-specific options.
        The default keeps existing custom ``BaseRetriever`` implementations
        source-compatible while ensuring every built-in retriever has a stable
        manifest record.
        """

        return {"name": self.name, "type": self.name}
