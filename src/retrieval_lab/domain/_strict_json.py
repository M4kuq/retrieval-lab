"""Strict JSON parsing helpers shared by loaders and persistence modules."""

from __future__ import annotations

import json
import math
from collections.abc import Callable


class DuplicateKeyError(ValueError):
    """A JSON object repeated a key."""


def unique_object_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Build an object from JSON pairs, rejecting duplicate keys."""

    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise DuplicateKeyError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def reject_constant(value: str) -> object:
    """Reject a non-finite JSON constant such as ``NaN`` or ``Infinity``."""

    raise ValueError(f"non-finite JSON constant {value!r} is not allowed")


def reject_non_json_constant(value: str) -> object:
    """Reject a JSON constant outside the standard, such as ``NaN``."""

    raise ValueError(f"non-standard JSON constant {value!r}")


def loads_strict_object(
    text: str,
    *,
    parse_constant: Callable[[str], object],
    not_object_message: str,
    error_factory: Callable[[str], Exception],
    invalid_message: Callable[[Exception], str] | None = None,
) -> dict[str, object]:
    """Parse one strict JSON value, requiring a top-level object."""

    try:
        value = json.loads(
            text,
            object_pairs_hook=unique_object_pairs,
            parse_constant=parse_constant,
            parse_float=parse_finite_float,
        )
    except (json.JSONDecodeError, ValueError) as exc:
        if invalid_message is not None:
            message = invalid_message(exc)
        else:
            message = f"invalid JSON: {exc}"
        raise error_factory(message) from exc
    if not isinstance(value, dict):
        raise error_factory(not_object_message)
    return value


def parse_finite_float(value: str) -> float:
    """Parse a JSON number, rejecting non-finite results."""

    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"non-finite JSON number {value!r} is not allowed")
    return result
