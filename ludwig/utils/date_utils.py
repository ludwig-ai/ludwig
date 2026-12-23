#! /usr/bin/env python
# Copyright (c) 2023 Predibase, Inc., 2019 Uber Technologies, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
from datetime import date, datetime, UTC

from dateutil.parser import parse, ParserError

from ludwig.api_annotations import DeveloperAPI

# Numeric timestamps from this value on (the year 2286 in seconds) are not in seconds.
MAX_TIMESTAMP_S = 1e10
# 0001-01-01, which some systems store if there is no date. Its value in seconds would be taken for milliseconds.
EMPTY_DATE_S = -62135596800
# Parsing takes quadratic time, and written dates are much shorter.
MAX_DATE_LENGTH = 256


@DeveloperAPI
def create_vector_from_datetime_obj(datetime_obj):
    yearday = datetime_obj.toordinal() - date(datetime_obj.year, 1, 1).toordinal() + 1

    midnight = datetime_obj.replace(hour=0, minute=0, second=0, microsecond=0)
    second_of_day = (datetime_obj - midnight).seconds

    return [
        datetime_obj.year,
        datetime_obj.month,
        datetime_obj.day,
        datetime_obj.weekday(),
        yearday,
        datetime_obj.hour,
        datetime_obj.minute,
        datetime_obj.second,
        second_of_day,
    ]


@DeveloperAPI
def parse_datetime(timestamp: float | int | str) -> datetime:
    """Parse a datetime from a string or a numeric timestamp.

    Args:
        timestamp: A datetime string or numeric timestamp.

    Returns:
        A datetime representation of `timestamp`.
    """
    if isinstance(timestamp, str) and len(timestamp) > MAX_DATE_LENGTH:
        raise ValueError(f"A date has up to {MAX_DATE_LENGTH} characters, found {len(timestamp)}.")
    try:
        dt = parse(timestamp)
    except (OverflowError, ParserError, TypeError):
        dt = convert_number_to_datetime(timestamp)

    return dt


@DeveloperAPI
def convert_number_to_datetime(timestamp: float | int | str) -> datetime:
    """Convert a numeric timestamp to a datetime object.

    `datetime` objects can be created from POSIX timestamps like those returned by `time.time()`.

    Args:
        timestamp: A numeric timestamp.

    Returns:
        A datetime representation of `timestamp`.

    Raises:
        ValueError: Raised if `timestamp` is not a number or not a valid datetime.
    """
    try:
        timestamp = float(timestamp)
    except TypeError:
        raise ValueError(f"Provided value {timestamp} is not a valid numeric timestamp")

    # `datetime.datetime.fromtimestamp` expects a timestamp in seconds. Larger values are in milliseconds, microseconds or
    # nanoseconds, which are factors of 1000 apart.
    for units_per_second in (1, 1e3, 1e6, 1e9):
        timestamp_s = timestamp / units_per_second
        if abs(timestamp_s) < MAX_TIMESTAMP_S or timestamp_s == EMPTY_DATE_S:
            break
    else:
        raise ValueError(f"Provided value {timestamp} is not a valid timestamp, not even in nanoseconds")

    # Convert the timestamp to a datetime object. If it is not a valid timestamp, `ValueError` is raised.
    dt = datetime.fromtimestamp(timestamp_s, tz=UTC).replace(tzinfo=None)
    return dt
