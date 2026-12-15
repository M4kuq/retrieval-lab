import os
import re
from pathlib import Path

import pytest

from retrieval_lab import loaders
from retrieval_lab.domain import Document
from retrieval_lab.exceptions import CorpusValidationError
from retrieval_lab.loaders import (
    documents_to_jsonl,
    load_documents,
    save_documents_to_jsonl,
)


def test_load_single_text_uses_stable_relative_path_id_and_source(
    tmp_path: Path,
) -> None:
    source = tmp_path / "manual.txt"
    source.write_text("本文\r\n続き", encoding="utf-8", newline="")

    first = load_documents(source)
    second = load_documents(source)

    assert first == second
    assert first[0].id == "manual.txt"
    assert first[0].source == "manual.txt"
    assert first[0].text == "本文\n続き"


def test_load_directory_recurses_and_orders_by_posix_relative_source(
    tmp_path: Path,
) -> None:
    (tmp_path / "nested").mkdir()
    (tmp_path / "z.txt").write_text("z", encoding="utf-8")
    (tmp_path / "nested" / "b.markdown").write_text("b", encoding="utf-8")
    (tmp_path / "a.md").write_text("a", encoding="utf-8")
    (tmp_path / "ignored.pdf").write_bytes(b"not loaded")

    documents = load_documents(tmp_path)

    assert [document.id for document in documents] == [
        "a.md",
        "nested/b.markdown",
        "z.txt",
    ]
    assert [document.source for document in documents] == [
        "a.md",
        "nested/b.markdown",
        "z.txt",
    ]


def test_load_text_normalizes_unicode_to_nfc(tmp_path: Path) -> None:
    source = tmp_path / "unicode.md"
    source.write_text("cafe\u0301", encoding="utf-8")

    document = load_documents(source)[0]

    assert document.text == "café"


def test_load_corpus_jsonl_preserves_ids_metadata_order_and_source(
    tmp_path: Path,
) -> None:
    source = tmp_path / "corpus.jsonl"
    source.write_text(
        '{"id":"doc-2","text":"二番目","metadata":{"section":2}}\n'
        '{"id":"doc-1","text":"一番目"}\n',
        encoding="utf-8",
    )

    documents = load_documents(source)

    assert [document.id for document in documents] == ["doc-2", "doc-1"]
    assert documents[0].metadata == {"section": 2}
    assert documents[1].metadata == {}
    assert all(document.source == "corpus.jsonl" for document in documents)


def test_load_directory_detects_duplicate_ids_across_jsonl_files(
    tmp_path: Path,
) -> None:
    record = '{"id":"duplicate","text":"text"}\n'
    (tmp_path / "a.jsonl").write_text(record, encoding="utf-8")
    (tmp_path / "b.jsonl").write_text(record, encoding="utf-8")

    with pytest.raises(CorpusValidationError, match="duplicate document ID"):
        load_documents(tmp_path)


def test_load_jsonl_detects_duplicate_ids_after_nfc_normalization(
    tmp_path: Path,
) -> None:
    source = tmp_path / "corpus.jsonl"
    source.write_text(
        '{"id":"doc-e\u0301","text":"one"}\n{"id":"doc-é","text":"two"}\n',
        encoding="utf-8",
    )

    with pytest.raises(CorpusValidationError, match=r":2: duplicate document ID"):
        load_documents(source)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("", "must not be empty"),
        ("{broken}\n", "invalid JSON"),
        ("[]\n", "must be a JSON object"),
        ('{"id":"doc-1"}\n', "missing=['text']"),
        ('{"id":"doc-1","text":"x","extra":1}\n', "unknown=['extra']"),
        ('{"id":"doc-1","text":" "}\n', "text must be a non-empty string"),
        ('{"id":"doc-1","text":"x","metadata":[]}\n', "metadata"),
        ('{"id":"doc-1","id":"doc-2","text":"x"}\n', "duplicate JSON key"),
    ],
)
def test_load_jsonl_wraps_invalid_records_with_path_and_line(
    tmp_path: Path,
    content: str,
    message: str,
) -> None:
    source = tmp_path / "bad.jsonl"
    source.write_text(content, encoding="utf-8")

    with pytest.raises(CorpusValidationError) as captured:
        load_documents(source)

    assert f"{source}:1:" in str(captured.value)
    assert message in str(captured.value)


def test_load_rejects_empty_text_file(tmp_path: Path) -> None:
    source = tmp_path / "empty.md"
    source.write_text(" \n", encoding="utf-8")

    with pytest.raises(CorpusValidationError, match="document text must not be empty"):
        load_documents(source)


def test_load_text_file_uses_relative_source_as_id_and_normalizes(
    tmp_path: Path,
) -> None:
    nested = tmp_path / "nested"
    nested.mkdir()
    source = nested / "doc.txt"
    source.write_bytes("cafe\u0301\r\nsecond line".encode())

    documents = load_documents(tmp_path)

    assert len(documents) == 1
    assert documents[0].id == "nested/doc.txt"
    assert documents[0].source == "nested/doc.txt"
    assert documents[0].text == "café\nsecond line"
    assert documents[0].metadata == {}


def test_load_rejects_empty_text_file_with_path_and_line(tmp_path: Path) -> None:
    source = tmp_path / "blank.txt"
    source.write_text("  \n", encoding="utf-8")

    with pytest.raises(CorpusValidationError) as captured:
        load_documents(source)

    assert str(captured.value) == f"{source}:1: document text must not be empty"


def test_load_rejects_non_utf8_with_line(tmp_path: Path) -> None:
    source = tmp_path / "bad.txt"
    source.write_bytes(b"valid\n\xff")

    with pytest.raises(CorpusValidationError, match=r":2:.*UTF-8"):
        load_documents(source)


def test_include_filters_files_before_reading_excluded_invalid_utf8(
    tmp_path: Path,
) -> None:
    (tmp_path / "included.txt").write_text("valid", encoding="utf-8")
    (tmp_path / "excluded.txt").write_bytes(b"invalid \xff UTF-8")

    documents = load_documents(tmp_path, include=("included.txt",))

    assert [document.source for document in documents] == ["included.txt"]


def test_include_no_match_reports_actionable_error_for_file_and_directory(
    tmp_path: Path,
) -> None:
    source = tmp_path / "single.txt"
    source.write_text("valid", encoding="utf-8")
    with pytest.raises(CorpusValidationError, match="include matched no documents"):
        load_documents(source, include=("missing.txt",))

    with pytest.raises(CorpusValidationError, match="include matched no documents"):
        load_documents(tmp_path, include=("missing.txt",))


def test_load_rejects_unsupported_single_file(tmp_path: Path) -> None:
    source = tmp_path / "manual.pdf"
    source.write_bytes(b"pdf")

    with pytest.raises(CorpusValidationError, match="unsupported corpus file type"):
        load_documents(source)


def test_load_rejects_directory_without_supported_files(tmp_path: Path) -> None:
    (tmp_path / "manual.pdf").write_bytes(b"pdf")

    with pytest.raises(CorpusValidationError, match="no supported files"):
        load_documents(tmp_path)


def test_load_rejects_missing_path(tmp_path: Path) -> None:
    with pytest.raises(CorpusValidationError, match="does not exist"):
        load_documents(tmp_path / "missing")


def test_load_rejects_non_path_values() -> None:
    with pytest.raises(CorpusValidationError, match="must be a string or Path"):
        load_documents(123)  # type: ignore[arg-type]


def test_load_wraps_path_inspection_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken_exists(self: Path) -> bool:
        raise OSError("denied")

    monkeypatch.setattr(Path, "exists", broken_exists)

    with pytest.raises(CorpusValidationError, match="cannot inspect corpus path"):
        load_documents(tmp_path)


@pytest.mark.parametrize("include", ["*.txt", b"*.txt", {"*.txt"}])
def test_load_rejects_non_sequence_include(tmp_path: Path, include: object) -> None:
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")

    with pytest.raises(
        CorpusValidationError, match="include must be a sequence of glob strings"
    ):
        load_documents(tmp_path, include=include)  # type: ignore[arg-type]


@pytest.mark.parametrize("patterns", [("",), ("  ",), (123,)])
def test_load_rejects_blank_or_non_string_include_patterns(
    tmp_path: Path, patterns: tuple[object, ...]
) -> None:
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")

    with pytest.raises(
        CorpusValidationError, match="include must contain non-empty glob strings"
    ):
        load_documents(tmp_path, include=patterns)  # type: ignore[arg-type]


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="requires POSIX FIFOs")
def test_load_rejects_non_regular_paths(tmp_path: Path) -> None:
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)

    with pytest.raises(
        CorpusValidationError, match="must be a regular file or directory"
    ):
        load_documents(fifo)


def test_discovery_wraps_inspection_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken_is_file(self: Path) -> bool:
        raise OSError("denied")

    monkeypatch.setattr(Path, "is_file", broken_is_file)

    with pytest.raises(
        CorpusValidationError,
        match=rf"cannot inspect corpus {re.escape(str(tmp_path))}: denied",
    ):
        load_documents(tmp_path)


def test_relative_source_rejects_paths_outside_the_root() -> None:
    with pytest.raises(CorpusValidationError, match="outside corpus root"):
        loaders._relative_source(Path("/elsewhere/doc.txt"), Path("/corpus"))


def test_read_failures_are_wrapped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "manual.txt"
    source.write_text("valid", encoding="utf-8")

    def broken_read_bytes(self: Path) -> bytes:
        raise OSError("denied")

    monkeypatch.setattr(Path, "read_bytes", broken_read_bytes)

    with pytest.raises(CorpusValidationError, match="cannot read corpus file"):
        load_documents(source)


@pytest.mark.parametrize("blank", ["", "  "])
def test_jsonl_rejects_blank_lines(tmp_path: Path, blank: str) -> None:
    source = tmp_path / "corpus.jsonl"
    source.write_text(
        f'{{"id": "a", "text": "x"}}\n{blank}\n{{"id": "b", "text": "y"}}\n',
        encoding="utf-8",
    )

    with pytest.raises(CorpusValidationError, match=r":2: blank lines are not valid"):
        load_documents(source)


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_jsonl_rejects_non_standard_json_constants(
    tmp_path: Path, constant: str
) -> None:
    source = tmp_path / "corpus.jsonl"
    source.write_text(
        f'{{"id": "a", "text": "x", "metadata": {{"score": {constant}}}}}\n',
        encoding="utf-8",
    )

    with pytest.raises(CorpusValidationError, match="non-standard JSON constant"):
        load_documents(source)


@pytest.mark.parametrize("score", ["1e400", "-1e400"])
def test_jsonl_rejects_overflowing_numbers(tmp_path: Path, score: str) -> None:
    source = tmp_path / "corpus.jsonl"
    source.write_text(
        f'{{"id": "a", "text": "x", "metadata": {{"score": {score}}}}}\n',
        encoding="utf-8",
    )

    with pytest.raises(CorpusValidationError, match="non-finite JSON number"):
        load_documents(source)


def test_jsonl_preserves_finite_float_metadata(tmp_path: Path) -> None:
    source = tmp_path / "corpus.jsonl"
    source.write_text(
        '{"id": "a", "text": "x", "metadata": {"score": 1.5}}\n',
        encoding="utf-8",
    )

    documents = load_documents(source)

    assert documents[0].metadata == {"score": 1.5}


def test_documents_to_jsonl_is_deterministic_and_omits_empty_metadata() -> None:
    documents = (
        Document(id="b", text="second", metadata={"z": 1, "a": "x"}),
        Document(id="a", text="first"),
    )

    text = documents_to_jsonl(documents)

    assert text == (
        '{"id":"b","metadata":{"a":"x","z":1},"text":"second"}\n'
        '{"id":"a","text":"first"}\n'
    )
    assert documents_to_jsonl(documents) == text


def test_documents_to_jsonl_normalizes_text_newlines() -> None:
    text = documents_to_jsonl((Document(id="a", text="one\r\ntwo"),))

    assert text == '{"id":"a","text":"one\\ntwo"}\n'


def test_save_documents_round_trips_through_load_documents(tmp_path: Path) -> None:
    documents = (
        Document(
            id="doc-1",
            text="本文です",
            metadata={"tags": ["x", "y"], "score": 1.5},
            source="originals/doc-1.md",
        ),
        Document(id="doc-2", text="second", source="originals/doc-2.md"),
    )
    target = tmp_path / "nested" / "corpus.jsonl"

    returned = save_documents_to_jsonl(documents, target)

    assert returned == target
    loaded = load_documents(target)
    assert [document.id for document in loaded] == ["doc-1", "doc-2"]
    assert [document.text for document in loaded] == ["本文です", "second"]
    assert loaded[0].metadata == {"tags": ["x", "y"], "score": 1.5}
    assert loaded[1].metadata == {}
    assert [document.source for document in loaded] == [
        "corpus.jsonl",
        "corpus.jsonl",
    ]


def test_documents_to_jsonl_rejects_non_sequence() -> None:
    with pytest.raises(CorpusValidationError, match="sequence of Document"):
        documents_to_jsonl("not documents")  # type: ignore[arg-type]


def test_documents_to_jsonl_rejects_empty_sequence() -> None:
    with pytest.raises(CorpusValidationError, match="must not be empty"):
        documents_to_jsonl(())


def test_documents_to_jsonl_rejects_non_document_values() -> None:
    with pytest.raises(CorpusValidationError, match="only Document values"):
        documents_to_jsonl((Document(id="a", text="x"), "nope"))  # type: ignore[list-item]


def test_documents_to_jsonl_rejects_duplicate_ids() -> None:
    documents = (Document(id="a", text="x"), Document(id="a", text="y"))

    with pytest.raises(CorpusValidationError, match="duplicate document ID 'a'"):
        documents_to_jsonl(documents)


def test_documents_to_jsonl_rejects_unserializable_metadata() -> None:
    document = Document(id="a", text="x")
    object.__setattr__(document, "metadata", {"score": float("nan")})

    with pytest.raises(CorpusValidationError, match="NaN or infinity"):
        documents_to_jsonl((document,))


def test_documents_to_jsonl_rejects_surrogate_metadata() -> None:
    document = Document(id="a", text="x")
    object.__setattr__(document, "metadata", {"note": "\ud800"})

    with pytest.raises(CorpusValidationError, match="cannot be encoded as UTF-8"):
        documents_to_jsonl((document,))


def test_save_documents_rejects_unpreparable_path(tmp_path: Path) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("file", encoding="utf-8")

    with pytest.raises(CorpusValidationError, match="cannot prepare corpus path"):
        save_documents_to_jsonl(
            (Document(id="a", text="x"),), blocker / "nested" / "corpus.jsonl"
        )


def test_save_documents_rejects_directory_target(tmp_path: Path) -> None:
    target = tmp_path / "corpus.jsonl"
    target.mkdir()

    with pytest.raises(CorpusValidationError, match="cannot write corpus"):
        save_documents_to_jsonl((Document(id="a", text="x"),), target)

    assert list(tmp_path.iterdir()) == [target]
    assert list(target.iterdir()) == []


def test_documents_to_jsonl_rejects_ids_colliding_after_nfc_normalization() -> None:
    documents = (Document(id="é", text="x"), Document(id="é", text="y"))

    with pytest.raises(CorpusValidationError, match="duplicate document ID"):
        documents_to_jsonl(documents)


def test_documents_to_jsonl_rejects_lone_surrogates() -> None:
    document = Document(id="a", text="x")
    object.__setattr__(document, "text", "x\ud800y")

    with pytest.raises(CorpusValidationError, match="strict JSON"):
        documents_to_jsonl((document,))


def test_load_documents_rejects_lone_surrogate_text_with_location(
    tmp_path: Path,
) -> None:
    source = tmp_path / "corpus.jsonl"
    source.write_text('{"id": "a", "text": "x\\ud800y"}\n', encoding="utf-8")

    with pytest.raises(CorpusValidationError) as excinfo:
        load_documents(source)

    message = str(excinfo.value)
    assert "cannot be encoded as UTF-8" in message
    assert f"{source}:1:" in message


def test_save_documents_failure_preserves_existing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "corpus.jsonl"
    original = b'{"id":"old","text":"keep"}\n'
    target.write_bytes(original)

    def fail_replace(source: object, destination: object) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr(loaders.os, "replace", fail_replace)

    with pytest.raises(CorpusValidationError, match="cannot write corpus"):
        save_documents_to_jsonl((Document(id="a", text="x"),), target)

    assert target.read_bytes() == original
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.parametrize("separator", ["\u0085", "\u2028", "\u2029"])
def test_save_documents_round_trips_unicode_line_separators(
    tmp_path: Path, separator: str
) -> None:
    documents = (
        Document(
            id="a",
            text=f"first{separator}second",
            metadata={"note": f"x{separator}y"},
        ),
    )
    target = tmp_path / "corpus.jsonl"

    save_documents_to_jsonl(documents, target)

    loaded = load_documents(target)
    assert loaded[0].text == f"first{separator}second"
    assert loaded[0].metadata == {"note": f"x{separator}y"}


def test_save_documents_round_trips_canonical_form(tmp_path: Path) -> None:
    documents = (Document(id="a", text="cafe\u0301", metadata={"e\u0301": 1}),)
    target = tmp_path / "corpus.jsonl"

    save_documents_to_jsonl(documents, target)

    loaded = load_documents(target)
    assert loaded[0].text == "caf\u00e9"
    assert loaded[0].metadata == {"e\u0301": 1}


def test_save_documents_rejects_non_jsonl_extension(tmp_path: Path) -> None:
    with pytest.raises(CorpusValidationError, match=r"\.jsonl extension"):
        save_documents_to_jsonl((Document(id="a", text="x"),), tmp_path / "corpus.txt")

    assert list(tmp_path.iterdir()) == []


def test_documents_to_jsonl_revalidates_metadata_mutated_after_construction() -> None:
    document = Document(id="a", text="x", metadata={"tags": []})
    document.metadata["tags"].append({1: "x"})  # type: ignore[attr-defined]

    with pytest.raises(CorpusValidationError, match="metadata"):
        documents_to_jsonl((document,))


def test_documents_to_jsonl_rejects_cyclic_metadata() -> None:
    document = Document(id="a", text="x", metadata={"tags": []})
    cyclic: list[object] = []
    cyclic.append(cyclic)
    document.metadata["tags"].append(cyclic)  # type: ignore[attr-defined]

    with pytest.raises(CorpusValidationError, match="cyclic or nested too deeply"):
        documents_to_jsonl((document,))
