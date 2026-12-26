import types

import pandas as pd
import pytest

from ludwig.constants import SPLIT
from ludwig.data.concatenate_datasets import concatenate_df


@pytest.mark.parametrize("partitions", [None, 2], ids=["pandas", "dask"])
def test_rows_keep_the_split_of_their_data_set(partitions):
    """Dask restarts the index of every data frame it concatenates, which must not move rows to another split."""
    data_frames = [pd.DataFrame({"x": range(start, end)}) for start, end in [(0, 6), (6, 9), (9, 11)]]
    if partitions is None:
        df_lib = pd
    else:
        dd = pytest.importorskip("dask.dataframe")
        df_lib = dd
        data_frames = [dd.from_pandas(df, npartitions=partitions) for df in data_frames]
    concatenated = concatenate_df(*data_frames, _backend(df_lib))

    if partitions is not None:
        concatenated = concatenated.compute()
    assert concatenated["x"].tolist() == list(range(11))
    assert concatenated[SPLIT].tolist() == [0] * 6 + [1] * 3 + [2] * 2


def test_missing_data_sets_have_no_rows():
    concatenated = concatenate_df(pd.DataFrame({"x": [1, 2]}), None, pd.DataFrame({"x": [3]}), _backend(pd))
    assert concatenated[SPLIT].tolist() == [0, 0, 2]


def _backend(df_lib):
    return types.SimpleNamespace(df_engine=types.SimpleNamespace(df_lib=df_lib))
