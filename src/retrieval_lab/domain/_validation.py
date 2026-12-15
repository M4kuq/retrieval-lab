"""Shared validation helpers for domain records."""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Mapping, Sequence
from types import MappingProxyType
from typing import NoReturn, TypeVar

from retrieval_lab.exceptions import EvaluationError, RetrievalLabError

from .json_types import JSONValue

_ErrorT = TypeVar("_ErrorT", bound=RetrievalLabError)


def fail(error_type: type[_ErrorT], message: str) -> NoReturn:
    """Raise a package exception without exposing an implementation exception."""

    raise error_type(message)


def require_non_empty_string(
    value: object,
    *,
    field_name: str,
    error_type: type[_ErrorT],
    message: str | None = None,
) -> str:
    """Return a string after validating that it contains visible content."""

    if not isinstance(value, str) or not value.strip():
        fail(
            error_type,
            message
            if message is not None
            else f"{field_name} must be a non-empty string",
        )
    return value


def require_utf8_encodable_string(
    value: str,
    *,
    field_name: str,
    error_type: type[_ErrorT],
) -> str:
    """Return a string after validating that it can be encoded as UTF-8."""

    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise error_type(
            f"{field_name} contains text that cannot be encoded as UTF-8"
        ) from exc
    return value


def require_utf8_encodable_json_mapping(
    value: Mapping[str, JSONValue],
    *,
    field_name: str,
    error_type: type[_ErrorT],
) -> Mapping[str, JSONValue]:
    """Validate that every key and string in a JSON mapping is UTF-8 encodable."""

    for key, item in value.items():
        require_utf8_encodable_string(
            key,
            field_name=f"{field_name} key",
            error_type=error_type,
        )
        _require_utf8_encodable_json_value(
            item,
            location=f"{field_name}.{key}",
            error_type=error_type,
        )
    return value


def _require_utf8_encodable_json_value(
    value: JSONValue,
    *,
    location: str,
    error_type: type[_ErrorT],
) -> None:
    if isinstance(value, str):
        require_utf8_encodable_string(
            value,
            field_name=location,
            error_type=error_type,
        )
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _require_utf8_encodable_json_value(
                item,
                location=f"{location}[{index}]",
                error_type=error_type,
            )
    elif isinstance(value, Mapping):
        for key, item in value.items():
            require_utf8_encodable_string(
                key,
                field_name=f"{location} key",
                error_type=error_type,
            )
            _require_utf8_encodable_json_value(
                item,
                location=f"{location}.{key}",
                error_type=error_type,
            )


_RESERVED_FILE_NAMES = {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"} | {
    f"{prefix}{digit}" for prefix in ("COM", "LPT") for digit in range(10)
}
_SUPERSCRIPT_DIGITS = str.maketrans("¹²³", "123")


def is_plain_file_name(value: str) -> bool:
    """Return whether a value is usable as a single path component."""

    return (
        bool(value)
        and value == value.strip()
        and value.isprintable()
        and not value.endswith(".")
        and value.split(".", 1)[0].strip().upper().translate(_SUPERSCRIPT_DIGITS)
        not in _RESERVED_FILE_NAMES
        and not any(character in value for character in '/\\:<>"|?*')
    )


def require_unique_excluded_query_ids(
    values: object,
    *,
    error_type: type[_ErrorT],
) -> tuple[str, ...]:
    """Return excluded query IDs after checking they are unique and non-empty."""

    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        fail(error_type, "excluded query IDs must be a sequence of strings")
    result: list[str] = []
    for query_id in values:
        if not isinstance(query_id, str) or not query_id.strip():
            fail(error_type, "excluded query IDs must be non-empty strings")
        result.append(query_id)
    if len(set(result)) != len(result):
        fail(error_type, "excluded query IDs must be unique")
    return tuple(result)


def require_positive_int(
    value: object,
    *,
    field_name: str,
    error_type: type[_ErrorT],
    message: str | None = None,
) -> int:
    """Return a positive integer, rejecting booleans explicitly."""

    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        fail(
            error_type,
            message
            if message is not None
            else f"{field_name} must be a positive integer",
        )
    return value


def require_non_negative_int(
    value: object,
    *,
    field_name: str,
    error_type: type[_ErrorT],
) -> int:
    """Return a non-negative integer, rejecting booleans explicitly."""

    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        fail(error_type, f"{field_name} must be a non-negative integer")
    return value


def require_finite_float(
    value: object,
    *,
    field_name: str,
    error_type: type[_ErrorT],
    message: str | None = None,
) -> float:
    """Return a finite numeric value as ``float``."""

    text = message if message is not None else f"{field_name} must be a finite number"
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        fail(error_type, text)
    try:
        normalized = float(value)
    except OverflowError as exc:
        raise error_type(text) from exc
    if not math.isfinite(normalized):
        fail(error_type, text)
    return normalized


def require_ranged_float(
    value: object,
    *,
    error_type: type[_ErrorT],
    message: str,
    minimum: float,
    maximum: float | None = None,
    minimum_exclusive: bool = False,
) -> float:
    """Return a finite numeric value as ``float`` within the given bounds."""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        fail(error_type, message)
    try:
        normalized = float(value)
    except OverflowError as exc:
        raise error_type(message) from exc
    if not math.isfinite(normalized):
        fail(error_type, message)
    if normalized <= minimum if minimum_exclusive else normalized < minimum:
        fail(error_type, message)
    if maximum is not None and normalized > maximum:
        fail(error_type, message)
    return normalized


def finite_float(value: object, field_name: str) -> float:
    """Return a finite numeric value as ``float``, raising ``EvaluationError``."""

    return require_finite_float(
        value, field_name=field_name, error_type=EvaluationError
    )


def read_clock(clock: Callable[[], float]) -> float:
    """Return a finite clock reading as ``float``, raising ``EvaluationError``."""

    try:
        value = float(clock())
    except (TypeError, ValueError, OverflowError) as exc:
        raise EvaluationError("clock must return a finite number") from exc
    if not math.isfinite(value):
        fail(EvaluationError, "clock must return a finite number")
    return value


def has_unique_items(
    values: Collection[object],
    *,
    error_type: type[_ErrorT],
    error_message: str,
) -> bool:
    """Return whether every item is unique, rejecting unhashable items."""

    try:
        return len(set(values)) == len(values)
    except TypeError as exc:
        raise error_type(error_message) from exc


def normalize_json_mapping(
    value: object,
    *,
    field_name: str,
    error_type: type[_ErrorT],
) -> Mapping[str, JSONValue]:
    """Validate and defensively copy a mapping containing JSON values."""

    if not isinstance(value, Mapping):
        fail(error_type, f"{field_name} must be a mapping with string keys")

    normalized: dict[str, JSONValue] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            fail(error_type, f"{field_name} keys must be strings")
        normalized[key] = _normalize_json_value(
            item,
            location=f"{field_name}.{key}",
            error_type=error_type,
        )
    return MappingProxyType(normalized)


def _normalize_json_value(
    value: object,
    *,
    location: str,
    error_type: type[_ErrorT],
) -> JSONValue:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            fail(error_type, f"{location} must not contain NaN or infinity")
        return value
    if isinstance(value, list):
        return [
            _normalize_json_value(
                item,
                location=f"{location}[{index}]",
                error_type=error_type,
            )
            for index, item in enumerate(value)
        ]
    if isinstance(value, Mapping):
        result: dict[str, JSONValue] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                fail(error_type, f"{location} keys must be strings")
            result[key] = _normalize_json_value(
                item,
                location=f"{location}.{key}",
                error_type=error_type,
            )
        return result
    fail(
        error_type,
        f"{location} contains unsupported JSON value type {type(value).__name__}",
    )
