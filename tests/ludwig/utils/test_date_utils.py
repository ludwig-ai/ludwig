import datetime
from contextlib import nullcontext as does_not_raise
from typing import Any, ContextManager

import pytest

from ludwig.utils import date_utils
from ludwig.utils.date_utils import convert_number_to_datetime


@pytest.fixture(scope="module")
def reference_datetime() -> datetime.datetime:
    return datetime.datetime.fromtimestamp(1691600953.443032, tz=datetime.UTC).replace(tzinfo=None)


@pytest.mark.parametrize(
    "timestamp,raises",
    [
        pytest.param(1691600953.443032, does_not_raise(), id="float-s"),
        pytest.param(1691600953443.032, does_not_raise(), id="float-ms"),
        pytest.param(1691600953, does_not_raise(), id="int-s"),
        pytest.param(1691600953443, does_not_raise(), id="int-ms"),
        pytest.param("1691600953.443032", does_not_raise(), id="string[float]-s"),
        pytest.param("1691600953443.0032", does_not_raise(), id="string[float]-ms"),
        pytest.param("1691600953", does_not_raise(), id="string[int]-s"),
        pytest.param("1691600953443", does_not_raise(), id="string[int]-ms"),
        pytest.param("foo", pytest.raises(ValueError), id="string error"),
        pytest.param([1691600953.443032], pytest.raises(ValueError), id="list error"),
        pytest.param(datetime.datetime(2023, 8, 9, 13, 9, 13), pytest.raises(ValueError), id="datetime error"),
        pytest.param(None, pytest.raises(ValueError), id="NoneType error"),
    ],
)
def test_convert_number_to_datetime(reference_datetime: datetime.datetime, timestamp: Any, raises: ContextManager):
    """Ensure that numeric timestamps are correctly converted to datetime objects.

    Args:
        reference_datetime: A datetime object with the expected date/time
        timestamp: The timestamp to convert in s or ms
        raises: context manager to check for expected exceptions
    """
    with raises:
        dt = convert_number_to_datetime(timestamp)

        # Check that the returned datetime is accurate to the scale of seconds.
        assert dt.year == reference_datetime.year
        assert dt.month == reference_datetime.month
        assert dt.day == reference_datetime.day
        assert dt.hour == reference_datetime.hour
        assert dt.minute == reference_datetime.minute
        assert dt.second == reference_datetime.second


@pytest.mark.parametrize("scale", [1, 10**3, 10**6, 10**9], ids=["s", "ms", "us", "ns"])
@pytest.mark.parametrize("date", ["2023-08-09", "2001-09-08", "1985-06-15", "1965-03-02"])
def test_convert_number_to_datetime_units(date: str, scale: int):
    """Older dates have fewer digits, or a negative sign, but their unit must still be recognized."""
    expected = datetime.datetime.fromisoformat(date)
    seconds = int(expected.replace(tzinfo=datetime.UTC).timestamp())
    assert convert_number_to_datetime(seconds * scale) == expected


@pytest.mark.parametrize("scale", [1, 10**3, 10**6, 10**9], ids=["s", "ms", "us", "ns"])
def test_convert_number_to_datetime_empty_date(scale: int):
    assert convert_number_to_datetime(-62135596800 * scale) == datetime.datetime(1, 1, 1)


@pytest.mark.parametrize("timestamp", [float("inf"), float("-inf"), float("nan"), 1e30, -1e30])
def test_convert_number_to_datetime_invalid(timestamp: float):
    with pytest.raises(ValueError):
        convert_number_to_datetime(timestamp)


def test_long_strings_are_not_parsed():
    """The time to parse them is quadratic in their length."""
    with pytest.raises(ValueError, match="up to 256 characters"):
        date_utils.parse_datetime("1." * 1000)
