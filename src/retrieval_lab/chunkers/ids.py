"""Stable identifier generation for chunks."""

import hashlib
import json

from retrieval_lab.exceptions import CorpusValidationError


def stable_chunk_id(
    document_id: str,
    start_offset: int,
    end_offset: int,
    text: str,
) -> str:
    """Return a deterministic content-derived identifier for a chunk."""
    try:
        payload = json.dumps(
            [document_id, start_offset, end_offset, text],
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    except UnicodeEncodeError as exc:
        raise CorpusValidationError(
            "chunk document ID or text contains text that cannot be encoded as UTF-8"
        ) from exc
    return hashlib.sha256(payload).hexdigest()[:24]
