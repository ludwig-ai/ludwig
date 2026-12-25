"""Files with pickled columns are refused before anything is unpickled."""

import pickle
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import pandas as pd
import pyarrow as pa
import pyarrow.feather
import pyarrow.parquet as pq
import pytest

from ludwig.data.dataset.pandas import _load_parquet
from ludwig.utils import arrow_utils
from ludwig.utils.data_utils import read_feather, read_parquet

UNPICKLED = []


class _Payload:
    def __reduce__(self):
        return UNPICKLED.append, ("unpickled",)


def _pickled_table(name="ray.data.arrow_pickled_object", nest=lambda type_: (type_, lambda value: value)):
    """A table as another program would write it: the type is only named in the metadata of a binary column."""
    value = pickle.dumps(_Payload())
    field = pa.field(
        "x", pa.large_binary(), metadata={"ARROW:extension:name": name, "ARROW:extension:metadata": "null"}
    )
    column_type, wrap = nest(field)
    if column_type is field:
        return pa.table([pa.array([value], pa.large_binary())], schema=pa.schema([field]))
    return pa.table([pa.array([wrap(value)], column_type)], schema=pa.schema([pa.field("nested", column_type)]))


NESTINGS = {
    "top": lambda field: (field, lambda value: value),
    "struct": lambda field: (pa.struct([field]), lambda value: {"x": value}),
    "list": lambda field: (pa.list_(field), lambda value: [value]),
}


@pytest.fixture(autouse=True)
def no_unpickling():
    pytest.importorskip("ray.data")  # registers the types
    UNPICKLED.clear()
    yield
    assert UNPICKLED == []


@pytest.mark.parametrize("nesting", NESTINGS)
@pytest.mark.parametrize("options", [{}, {"nrows": 1}])
def test_parquet_is_refused(tmp_path, nesting, options):
    path = tmp_path / "data.parquet"
    pq.write_table(_pickled_table(nest=NESTINGS[nesting]), path)
    for read in (lambda: read_parquet(str(path), pd, **options), lambda: _load_parquet(str(path))):
        with pytest.raises(ValueError, match="arrow_pickled_object"):
            read()


@pytest.mark.parametrize("nesting", NESTINGS)
def test_feather_is_refused(tmp_path, nesting):
    path = tmp_path / "data.feather"
    pa.feather.write_feather(_pickled_table(nest=NESTINGS[nesting]), path, compression="uncompressed")
    with pytest.raises(ValueError, match="arrow_pickled_object"):
        read_feather(str(path), pd)


@pytest.mark.parametrize("pattern", ["", "/*.parquet"])
def test_every_file_is_checked(tmp_path, pattern):
    dd = pytest.importorskip("dask.dataframe")
    pq.write_table(pa.table({"x": [b"a"]}), tmp_path / "part0.parquet")
    pq.write_table(_pickled_table(), tmp_path / "part1.parquet")
    with pytest.raises(ValueError, match="part1.parquet"):
        read_parquet(f"{tmp_path}{pattern}", dd)


@pytest.mark.parametrize("name", ["loans#1.parquet", "loans?.parquet", "loans%20.parquet", "[loans].parquet"])
def test_unusual_names(tmp_path, name):
    pq.write_table(_pickled_table(), tmp_path / name)
    with pytest.raises(ValueError, match="arrow_pickled_object"):
        read_parquet(str(tmp_path / name), pd)


def test_downloads(tmp_path):
    pq.write_table(_pickled_table(), tmp_path / "pickled.parquet")
    pq.write_table(pa.table({"x": [1]}), tmp_path / "plain.parquet")
    handler = partial(SimpleHTTPRequestHandler, directory=str(tmp_path))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_port}"
        assert read_parquet(f"{url}/plain.parquet", pd)["x"].tolist() == [1]
        with pytest.raises(ValueError, match="arrow_pickled_object"):
            read_parquet(f"{url}/pickled.parquet", pd)
        server.shutdown()


@pytest.mark.parametrize("column_name_length", range(1, 9))
def test_name_is_found_at_every_position(tmp_path, column_name_length):
    """The schema is stored as base64, where the same text looks different depending on its position."""
    path = tmp_path / "data.parquet"
    table = _pickled_table().append_column("y" * column_name_length, pa.array([1]))
    pq.write_table(table, path, store_schema=True)
    with pytest.raises(ValueError, match="arrow_pickled_object"):
        arrow_utils.refuse_pickled_columns(str(path))


@pytest.mark.parametrize(
    "ray_version, is_refused", [("2.48.0", False), ("2.49.0", True), ("2.54.1", True), ("2.55.0", False)]
)
def test_tensors_are_refused_if_ray_unpickles_their_shape(tmp_path, monkeypatch, ray_version, is_refused):
    path = tmp_path / "data.parquet"
    pq.write_table(_pickled_table("ray.data.arrow_tensor_v2"), path)
    monkeypatch.setattr("ray.__version__", ray_version)
    if is_refused:
        with pytest.raises(ValueError, match="arrow_tensor"):
            arrow_utils.refuse_pickled_columns(str(path))
    else:
        arrow_utils.refuse_pickled_columns(str(path))


@pytest.mark.parametrize("format_name", ["parquet", "feather"])
def test_other_files_are_read(tmp_path, format_name):
    """Pandas has extension types, too, and texts can name the refused ones."""
    path = tmp_path / f"data.{format_name}"
    df = pd.DataFrame(
        {
            "period": pd.period_range("2026-01", periods=2, freq="M"),
            "category": pd.Categorical(["a", "b"]),
            "text": ["ray.data.arrow_pickled_object", "b"],
            "vector": [[1.0, 2.0], [3.0, 4.0]],
        }
    )
    getattr(df, f"to_{format_name}")(path)
    read = {"parquet": read_parquet, "feather": read_feather}[format_name]
    assert read(str(path), pd)[["period", "category", "text"]].equals(df[["period", "category", "text"]])


def test_missing_and_foreign_files_are_left_to_the_reader(tmp_path):
    arrow_utils.refuse_pickled_columns(str(tmp_path / "missing.parquet"))
    (tmp_path / "short.parquet").write_bytes(b"PAR1")
    (tmp_path / "text.parquet").write_text("x,y\n1,2\n")
    arrow_utils.refuse_pickled_columns(str(tmp_path))
