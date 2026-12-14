"""Local corpus loaders for UTF-8 text, Markdown, and native JSONL."""

from __future__ import annotations

import json
import os
import tempfile
import unicodedata
from collections.abc import Mapping, Sequence
from contextlib import suppress
from fnmatch import fnmatchcase
from pathlib import Path

from retrieval_lab.domain import Document
from retrieval_lab.domain._strict_json import (
    loads_strict_object as _loads_strict_object,
)
from retrieval_lab.domain._strict_json import (
    reject_non_json_constant as _reject_non_json_constant,
)
from retrieval_lab.domain._validation import normalize_json_mapping
from retrieval_lab.exceptions import CorpusValidationError

_SUPPORTED_SUFFIXES = frozenset({".txt", ".md", ".markdown", ".jsonl"})


def load_documents(
    path: str | Path,
    *,
    include: Sequence[str] = (),
) -> tuple[Document, ...]:
    """Load supported local documents in deterministic source-path order."""

    source = _coerce_path(path)
    files, root = _discover_files(source, include=include)
    documents: list[Document] = []
    identifier_locations: dict[str, str] = {}

    for file_path in files:
        relative_source = _relative_source(file_path, root)
        if file_path.suffix.lower() == ".jsonl":
            loaded = _load_jsonl(file_path, source=relative_source)
        else:
            loaded = (_load_text(file_path, source=relative_source),)
        for document in loaded:
            location = (
                document.source if document.source is not None else relative_source
            )
            if document.id in identifier_locations:
                raise CorpusValidationError(
                    f"duplicate document ID {document.id!r} at {location}; first "
                    f"seen at {identifier_locations[document.id]}"
                )
            identifier_locations[document.id] = location
            documents.append(document)

    return tuple(documents)


def documents_to_jsonl(documents: Sequence[Document]) -> str:
    """Serialize documents in deterministic canonical corpus JSONL.

    Each record carries ``id`` and ``text``, plus ``metadata`` when the
    document has any, with keys sorted and a final newline. The corpus
    JSONL format has no ``source`` field: a document's source is derived
    from the file it is loaded from, so reloading saved output sets
    ``source`` from the destination file rather than preserving the
    in-memory value.
    """

    if isinstance(documents, (str, bytes)) or not isinstance(documents, Sequence):
        raise CorpusValidationError("documents must be a sequence of Document")
    items = tuple(documents)
    if not items:
        raise CorpusValidationError("documents must not be empty")
    records: list[str] = []
    seen_ids: set[str] = set()
    for document in items:
        if not isinstance(document, Document):
            raise CorpusValidationError("documents must contain only Document values")
        identifier = unicodedata.normalize("NFC", document.id)
        if identifier in seen_ids:
            raise CorpusValidationError(f"duplicate document ID {identifier!r}")
        seen_ids.add(identifier)
        record: dict[str, object] = {
            "id": identifier,
            "text": _normalize_text(document.text),
        }
        if document.metadata:
            try:
                normalized_metadata = normalize_json_mapping(
                    document.metadata,
                    field_name=f"Document[{identifier!r}].metadata",
                    error_type=CorpusValidationError,
                )
            except RecursionError as exc:
                raise CorpusValidationError(
                    f"document {identifier!r} metadata is cyclic or nested too deeply"
                ) from exc
            record["metadata"] = dict(normalized_metadata)
        records.append(_dumps_corpus_record(record, identifier))
    return "\n".join(records) + "\n"


def save_documents_to_jsonl(documents: Sequence[Document], path: str | Path) -> Path:
    """Atomically save documents as canonical corpus JSONL at ``path``.

    ``path`` must use the ``.jsonl`` extension, the only one
    :func:`load_documents` parses as corpus JSONL. The saved file holds
    no ``source`` field; reloading it derives each document's ``source``
    from ``path``.
    """

    text = documents_to_jsonl(documents)
    try:
        target = Path(path)
        if target.suffix.lower() != ".jsonl":
            raise CorpusValidationError(
                f"corpus JSONL path must use the .jsonl extension: {target}"
            )
        target.parent.mkdir(parents=True, exist_ok=True)
    except (OSError, TypeError, ValueError) as exc:
        raise CorpusValidationError(
            f"cannot prepare corpus path {path!s}: {exc}"
        ) from exc
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=target.parent,
            prefix=".retrieval-lab-",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
        temporary = None
    except (OSError, TypeError, ValueError) as exc:
        raise CorpusValidationError(f"cannot write corpus {target}: {exc}") from exc
    finally:
        if temporary is not None:
            with suppress(OSError):
                temporary.unlink(missing_ok=True)
    return target


def _dumps_corpus_record(record: Mapping[str, object], identifier: str) -> str:
    try:
        text = json.dumps(
            record,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        text.encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise CorpusValidationError(
            f"document {identifier!r} cannot be serialized as strict JSON: {exc}"
        ) from exc
    return (
        text.replace("\u0085", "\\u0085")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _coerce_path(path: str | Path) -> Path:
    try:
        source = Path(path)
    except TypeError as exc:
        raise CorpusValidationError("corpus path must be a string or Path") from exc
    try:
        exists = source.exists()
    except OSError as exc:
        raise CorpusValidationError(
            f"cannot inspect corpus path {source}: {exc}"
        ) from exc
    if not exists:
        raise CorpusValidationError(f"corpus path does not exist: {source}")
    return source


def _discover_files(
    source: Path,
    *,
    include: Sequence[str] = (),
) -> tuple[tuple[Path, ...], Path]:
    if isinstance(include, (str, bytes)) or not isinstance(include, Sequence):
        raise CorpusValidationError("corpus include must be a sequence of glob strings")
    patterns = tuple(include)
    if any(not isinstance(pattern, str) or not pattern.strip() for pattern in patterns):
        raise CorpusValidationError(
            "corpus include must contain non-empty glob strings"
        )
    try:
        if source.is_file():
            if source.suffix.lower() not in _SUPPORTED_SUFFIXES:
                raise CorpusValidationError(
                    f"unsupported corpus file type {source.suffix or '<none>'!r}: "
                    f"{source}; expected one of {sorted(_SUPPORTED_SUFFIXES)}"
                )
            relative = unicodedata.normalize("NFC", source.name)
            selected = (
                (source,)
                if not patterns or _matches_include(relative, patterns)
                else ()
            )
            if patterns and not selected:
                raise CorpusValidationError(
                    "corpus include matched no documents; adjust the configured globs"
                )
            return selected, source.parent
        if not source.is_dir():
            raise CorpusValidationError(
                f"corpus path must be a regular file or directory: {source}"
            )
        candidates = tuple(
            file_path
            for file_path in source.rglob("*")
            if file_path.is_file() and file_path.suffix.lower() in _SUPPORTED_SUFFIXES
        )
    except CorpusValidationError:
        raise
    except OSError as exc:
        raise CorpusValidationError(f"cannot inspect corpus {source}: {exc}") from exc

    files = tuple(
        sorted(
            (
                item
                for item in candidates
                if not patterns
                or _matches_include(
                    unicodedata.normalize("NFC", item.relative_to(source).as_posix()),
                    patterns,
                )
            ),
            key=lambda item: unicodedata.normalize(
                "NFC", item.relative_to(source).as_posix()
            ),
        )
    )
    if not files:
        if patterns and candidates:
            raise CorpusValidationError(
                "corpus include matched no documents; adjust the configured globs"
            )
        raise CorpusValidationError(
            f"corpus directory has no supported files: {source}; expected "
            f"{sorted(_SUPPORTED_SUFFIXES)}"
        )
    return files, source


def _matches_include(source: str, patterns: Sequence[str]) -> bool:
    normalized_source = source.replace("\\", "/")
    for raw_pattern in patterns:
        pattern = raw_pattern.replace("\\", "/")
        if fnmatchcase(normalized_source, pattern):
            return True
        if pattern.startswith("**/") and fnmatchcase(
            normalized_source, pattern.removeprefix("**/")
        ):
            return True
    return False


def _relative_source(path: Path, root: Path) -> str:
    try:
        relative = path.relative_to(root).as_posix()
    except ValueError as exc:
        raise CorpusValidationError(
            f"document path {path} is outside corpus root {root}"
        ) from exc
    return unicodedata.normalize("NFC", relative)


def _load_text(path: Path, *, source: str) -> Document:
    text = _normalize_text(_read_utf8(path))
    if not text.strip():
        raise CorpusValidationError(f"{path}:1: document text must not be empty")
    return Document(id=source, text=text, source=source)


def _load_jsonl(path: Path, *, source: str) -> tuple[Document, ...]:
    text = _read_utf8(path)
    if not text:
        raise CorpusValidationError(f"{path}:1: corpus JSONL must not be empty")
    documents: list[Document] = []
    identifiers: dict[str, int] = {}
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            raise CorpusValidationError(
                f"{path}:{line_number}: blank lines are not valid JSONL records"
            )
        record = _parse_json_object(line, path=path, line_number=line_number)
        document = _parse_corpus_record(
            record,
            path=path,
            line_number=line_number,
            source=source,
        )
        if document.id in identifiers:
            raise CorpusValidationError(
                f"{path}:{line_number}: duplicate document ID {document.id!r}; "
                f"first seen on line {identifiers[document.id]}"
            )
        identifiers[document.id] = line_number
        documents.append(document)
    return tuple(documents)


def _read_utf8(path: Path) -> str:
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise CorpusValidationError(f"cannot read corpus file {path}: {exc}") from exc
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as exc:
        line_number = data[: exc.start].count(b"\n") + 1
        raise CorpusValidationError(
            f"{path}:{line_number}: corpus files must be valid UTF-8"
        ) from exc


def _normalize_text(value: str) -> str:
    normalized_newlines = value.replace("\r\n", "\n").replace("\r", "\n")
    return unicodedata.normalize("NFC", normalized_newlines)


def _parse_json_object(
    line: str,
    *,
    path: Path,
    line_number: int,
) -> dict[str, object]:
    return _loads_strict_object(
        line,
        parse_constant=_reject_non_json_constant,
        not_object_message="each record must be a JSON object",
        error_factory=lambda message: CorpusValidationError(
            f"{path}:{line_number}: {message}"
        ),
    )


def _parse_corpus_record(
    record: Mapping[str, object],
    *,
    path: Path,
    line_number: int,
    source: str,
) -> Document:
    required = {"id", "text"}
    allowed = required | {"metadata"}
    missing = sorted(required - set(record))
    unknown = sorted(set(record) - allowed)
    if missing or unknown:
        raise CorpusValidationError(
            f"{path}:{line_number}: record fields are invalid; "
            f"missing={missing}, unknown={unknown}"
        )
    identifier = _record_string(record["id"], "id", path, line_number)
    text = _normalize_text(_record_string(record["text"], "text", path, line_number))
    metadata_value = record.get("metadata", {})
    try:
        metadata = normalize_json_mapping(
            metadata_value,
            field_name=f"Document[{identifier!r}].metadata",
            error_type=CorpusValidationError,
        )
        return Document(
            id=identifier,
            text=text,
            metadata=metadata,
            source=source,
        )
    except CorpusValidationError as exc:
        raise CorpusValidationError(f"{path}:{line_number}: {exc}") from exc


def _record_string(
    value: object,
    field_name: str,
    path: Path,
    line_number: int,
) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CorpusValidationError(
            f"{path}:{line_number}: {field_name} must be a non-empty string"
        )
    return unicodedata.normalize("NFC", value)


__all__ = ["documents_to_jsonl", "load_documents", "save_documents_to_jsonl"]
