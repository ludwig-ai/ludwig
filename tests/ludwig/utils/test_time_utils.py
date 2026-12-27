import pytest

from ludwig.utils.time_utils import strdelta


@pytest.mark.parametrize(
    "milliseconds, expected",
    [
        (1500, "1.5000s"),
        (1050, "1.0500s"),
        (1005, "1.0050s"),
        (0.45, "0.0004s"),
        (2000, "2.0000s"),
        (3723004, "1h 2m 3.0040s"),
    ],
)
def test_strdelta(milliseconds, expected):
    assert strdelta(milliseconds) == expected
