import pytest

from retrieval_lab.domain._validation import (
    finite_float,
    require_finite_float,
    require_positive_int,
)
from retrieval_lab.exceptions import EvaluationError, RetrieverContractError
from retrieval_lab.retrievers.base import validate_search_arguments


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
