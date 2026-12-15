import pytest

from retrieval_lab.domain._validation import (
    finite_float,
    is_plain_file_name,
    require_finite_float,
    require_non_empty_string,
    require_positive_int,
    require_unique_excluded_query_ids,
)
from retrieval_lab.exceptions import EvaluationError, RetrieverContractError
from retrieval_lab.retrievers.base import validate_search_arguments


@pytest.mark.parametrize(
    "value", ["test", "test.v2", "dev-1", "train_2", "test..x", "com10"]
)
def test_is_plain_file_name_accepts_plain_names(value: str) -> None:
    assert is_plain_file_name(value)


@pytest.mark.parametrize(
    "value",
    [
        "",
        " test",
        "test ",
        "test.",
        ".",
        "..",
        "a/b",
        "a\\b",
        "a:b",
        "CON",
        "con",
        "aux.txt",
        "LPT9",
        "COM9",
        "COM0",
        "CONIN$",
        "CONOUT$",
        "COM¹",
        "CON .x",
        "COM1.txt",
        "LPT1.foo",
        "CONIN$.x",
        "nul.txt",
        "com².txt",
        "a|b",
        "tab\tname",
    ],
)
def test_is_plain_file_name_rejects_non_plain_names(value: str) -> None:
    assert not is_plain_file_name(value)


def test_require_positive_int_returns_valid_value() -> None:
    assert (
        require_positive_int(5, field_name="top_k", error_type=RetrieverContractError)
        == 5
    )


@pytest.mark.parametrize("value", [0, -1, True, False, 1.5, "5", None])
def test_require_positive_int_uses_default_message(value: object) -> None:
    with pytest.raises(RetrieverContractError) as excinfo:
        require_positive_int(
            value, field_name="top_k", error_type=RetrieverContractError
        )

    assert str(excinfo.value) == "top_k must be a positive integer"


def test_require_positive_int_uses_custom_message() -> None:
    with pytest.raises(EvaluationError) as excinfo:
        require_positive_int(
            0,
            field_name="count",
            error_type=EvaluationError,
            message="count must be positive; for example, count=3",
        )

    assert str(excinfo.value) == "count must be positive; for example, count=3"


def test_require_positive_int_keeps_empty_message() -> None:
    with pytest.raises(EvaluationError) as excinfo:
        require_positive_int(
            0, field_name="count", error_type=EvaluationError, message=""
        )

    assert str(excinfo.value) == ""


@pytest.mark.parametrize("top_k", [0, -3, True])
def test_search_arguments_keep_example_in_top_k_message(top_k: object) -> None:
    with pytest.raises(RetrieverContractError) as excinfo:
        validate_search_arguments("query", top_k)  # type: ignore[arg-type]

    assert (
        str(excinfo.value) == "top_k must be a positive integer; for example, top_k=5"
    )


def test_finite_float_returns_valid_value() -> None:
    assert finite_float(3, "value") == 3.0
    assert finite_float(1.5, "value") == 1.5


def test_finite_float_rejects_int_that_overflows_float() -> None:
    with pytest.raises(
        EvaluationError, match="value must be a finite number"
    ) as raised:
        finite_float(10**400, "value")

    assert isinstance(raised.value.__cause__, OverflowError)


def test_require_finite_float_rejects_int_that_overflows_float() -> None:
    with pytest.raises(
        EvaluationError, match="value must be a finite number"
    ) as raised:
        require_finite_float(10**400, field_name="value", error_type=EvaluationError)

    assert isinstance(raised.value.__cause__, OverflowError)


def test_require_finite_float_uses_custom_message() -> None:
    with pytest.raises(EvaluationError) as excinfo:
        require_finite_float(
            float("inf"),
            field_name="score",
            error_type=EvaluationError,
            message="score must be a finite number or None",
        )

    assert str(excinfo.value) == "score must be a finite number or None"


def test_require_finite_float_custom_message_keeps_overflow_cause() -> None:
    with pytest.raises(EvaluationError) as raised:
        require_finite_float(
            10**400,
            field_name="score",
            error_type=EvaluationError,
            message="score must be a finite number or None",
        )

    assert str(raised.value) == "score must be a finite number or None"
    assert isinstance(raised.value.__cause__, OverflowError)


def test_require_non_empty_string_uses_custom_message() -> None:
    with pytest.raises(EvaluationError) as excinfo:
        require_non_empty_string(
            "  ",
            field_name="revision",
            error_type=EvaluationError,
            message="revision must be a non-empty string or None",
        )

    assert str(excinfo.value) == "revision must be a non-empty string or None"


def test_require_non_empty_string_uses_default_message() -> None:
    with pytest.raises(EvaluationError) as excinfo:
        require_non_empty_string("", field_name="name", error_type=EvaluationError)

    assert str(excinfo.value) == "name must be a non-empty string"


def test_require_unique_excluded_query_ids_rejects_unencodable_id() -> None:
    with pytest.raises(
        EvaluationError,
        match=r"excluded_query_ids\[0\] contains text that cannot be encoded as UTF-8",
    ):
        require_unique_excluded_query_ids(["\ud800bad"], error_type=EvaluationError)


def test_require_unique_excluded_query_ids_reports_unencodable_index() -> None:
    with pytest.raises(
        EvaluationError,
        match=r"excluded_query_ids\[1\] contains text that cannot be encoded as UTF-8",
    ):
        require_unique_excluded_query_ids(
            ["q-1", "\ud800bad"], error_type=EvaluationError
        )


def test_require_unique_excluded_query_ids_accepts_encodable_ids() -> None:
    assert require_unique_excluded_query_ids(
        ["q-1", "q-2", "q-日本語"], error_type=EvaluationError
    ) == ("q-1", "q-2", "q-日本語")
