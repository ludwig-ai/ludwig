"""Checks of files in Arrow formats, whose columns can have types that run code when they are read."""

import base64
import io
import os
import re
import sys
from typing import BinaryIO

from fsspec.core import url_to_fs
from packaging import version

from ludwig.api_annotations import DeveloperAPI
from ludwig.utils.fs_utils import is_http

# Extension types whose values or metadata are pickled Python objects. Ray registers the first one when it is imported,
# and pandas then unpickles the values of such a column in any file.
_PICKLED_TYPES = (b"ray.data.arrow_pickled_object", b"arrow.py_extension_type")
_RAY_TENSOR_TYPES = (b"ray.data.arrow_tensor", b"ray.data.arrow_variable_shaped_tensor")

_PARQUET_MAGIC = b"PAR1"
_FEATHER_MAGIC = b"ARROW1"
_BASE64_RUN = re.compile(rb"[A-Za-z0-9+/]{16,}")


@DeveloperAPI
def refuse_pickled_columns(path: str) -> None:
    """Raises an error if Parquet or Feather files have columns that are unpickled when they are read.

    Unpickling runs any code that the author of a file chose. The names of the types are searched in the raw bytes of
    the schema, because some versions of Ray already unpickle a part of the schema when pyarrow reads it.

    Args:
        path: Path or URL of a file or of a directory of files, or a pattern such as `data/*.parquet`. Files of other
            formats, and missing ones, are left to the function that reads them.

    Raises:
        ValueError: If a file has such a column.

    Example:
        >>> refuse_pickled_columns("loans.parquet")  # doctest: +SKIP
    """
    # Resolves the path as pandas does. `get_fs_and_path` ends it at characters such as "#", which names can have.
    fs, resolved_path = url_to_fs(path)
    if is_http(path):  # looking for a directory would download the file
        file_paths = [resolved_path]
    elif fs.isdir(resolved_path):
        file_paths = fs.find(resolved_path)
    elif fs.exists(resolved_path):
        file_paths = [resolved_path]
    else:
        matches = fs.glob(resolved_path) if any(character in resolved_path for character in "*?[") else []
        file_paths = [file for match in matches for file in (fs.find(match) if fs.isdir(match) else [match])]

    pickled_types = _get_pickled_types()
    for file_path in file_paths:
        schema = _read_raw_schema(fs, file_path)
        if found := [name.decode() for name in pickled_types if name in schema]:
            raise ValueError(
                f"Cannot read '{file_path}': it has columns of the type {', '.join(found)}, which holds pickled Python "
                "objects. Reading them could run code that is hidden in the file. If you trust the file, write it again "
                "with columns of ordinary types."
            )


def _get_pickled_types() -> tuple[bytes, ...]:
    ray = sys.modules.get("ray")
    # These versions pickled the shape of tensors, and unpickle it without asking. Others use JSON.
    if ray is not None and (2, 49) <= version.parse(ray.__version__).release[:2] < (2, 55):
        return _PICKLED_TYPES + _RAY_TENSOR_TYPES
    return _PICKLED_TYPES


def _read_raw_schema(fs, path: str) -> bytes:
    """Returns the bytes of a Parquet or Feather file that can have names of extension types."""
    try:
        with fs.open(path, "rb") as file:
            return _find_schema(file)
    except ValueError:
        if not is_http(path):
            raise
        # Some servers only send whole files.
        with fs.open(path, "rb", block_size=0) as file:
            return _find_schema(io.BytesIO(file.read()))


def _find_schema(file: BinaryIO) -> bytes:
    size = file.seek(0, os.SEEK_END)
    file.seek(max(size - 10, 0))
    ending = file.read()
    # Both formats end with a footer, its length and the name of the format.
    for magic in (_PARQUET_MAGIC, _FEATHER_MAGIC):
        if ending.endswith(magic) and len(ending) >= len(magic) + 4:
            end = size - len(magic) - 4
            footer_length = int.from_bytes(ending[-len(magic) - 4 : -len(magic)], "little")
            file.seek(max(end - footer_length, 0))
            footer = file.read(min(footer_length, end))
            return footer if magic == _FEATHER_MAGIC else b"\n".join(_decode_base64_runs(footer))
    return b""


def _decode_base64_runs(footer: bytes) -> list[bytes]:
    """Decodes every text in a Parquet footer that can be base64, which is how it stores the Arrow schema."""
    decoded = []
    for run in _BASE64_RUN.findall(footer):
        # The bytes before the text can look like a part of it, so its start is unknown.
        for start in range(4):
            text = run[start:]
            decoded.append(base64.b64decode(text[: len(text) // 4 * 4]))
    return decoded
