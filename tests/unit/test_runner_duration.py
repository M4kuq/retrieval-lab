from __future__ import annotations

import pytest

from retrieval_lab.exceptions import EvaluationError
from retrieval_lab.runner import _event_duration_ms


def test_event_duration_ms_returns_recorded_duration() -> None:
    assert _event_duration_ms({"duration_ms": 12}) == 12.0
    assert _event_duration_ms({"duration_ms": 1.5}) == 1.5


def test_event_duration_ms_defaults_to_zero_when_absent() -> None:
    assert _event_duration_ms({}) == 0.0


@pytest.mark.parametrize(
    "value",
    [10**400, float("inf"), float("-inf"), float("nan"), True, False, "12", None],
)
def test_event_duration_ms_rejects_invalid_duration(value: object) -> None:
    with pytest.raises(EvaluationError, match="duration_ms must be a finite number"):
        _event_duration_ms({"duration_ms": value})  # type: ignore[dict-item]


def test_event_duration_ms_overflow_keeps_cause() -> None:
    with pytest.raises(EvaluationError) as raised:
        _event_duration_ms({"duration_ms": 10**400})

    assert str(raised.value) == "duration_ms must be a finite number"
    assert isinstance(raised.value.__cause__, OverflowError)
