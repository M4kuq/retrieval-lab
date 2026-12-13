"""Shared validation helpers for chunkers."""

from retrieval_lab.exceptions import CorpusValidationError


def _validate_overlap(overlap: object, size: int) -> int:
    if (
        isinstance(overlap, bool)
        or not isinstance(overlap, int)
        or overlap < 0
        or overlap >= size
    ):
        raise CorpusValidationError(
            "chunk overlap must be an integer satisfying "
            "0 <= overlap < size; for example, overlap=64 with size=512"
        )
    return overlap
