import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ludwig.api import LudwigModel
from ludwig.backend.base import LocalBackend
from ludwig.constants import CHECKSUM, META, TEST, TRAINING, VALIDATION
from ludwig.data.cache.manager import alphanum, PreprocessedDataCache
from ludwig.data.cache.types import CacheableDataframe, wrap
from ludwig.data.dataset.pandas import PandasDatasetManager
from ludwig.data.preprocessing import preprocess_for_prediction
from ludwig.globals import TRAINING_PREPROC_FILE_NAME
from ludwig.schema.model_config import ModelConfig
from tests.integration_tests.utils import category_feature, LocalTestBackend, sequence_feature


@pytest.fixture
def change_test_dir(tmpdir, monkeypatch):
    monkeypatch.chdir(tmpdir)


@pytest.mark.parametrize("use_df", [True, False], ids=["df", "filename"])
@pytest.mark.parametrize("use_split", [True, False], ids=["split", "no_split"])
@pytest.mark.parametrize("use_cache_dir", [True, False], ids=["cache_dir", "no_cache_dir"])
def test_cache_dataset(use_cache_dir, use_split, use_df, tmpdir, change_test_dir):
    dataset_manager = PandasDatasetManager(backend=LocalTestBackend())
    cache_dir = os.path.join(tmpdir, "cache") if use_cache_dir else None
    manager = PreprocessedDataCache(dataset_manager, cache_dir=cache_dir)

    config = {
        "input_features": [sequence_feature(encoder={"reduce_output": "sum"})],
        "output_features": [category_feature(decoder={"vocab_size": 2}, reduce_input="sum")],
        "combiner": {"type": "concat", "output_size": 14},
        "preprocessing": {},
    }

    def touch(basename):
        path = os.path.join(tmpdir, f"{basename}.csv")
        Path(path).touch()
        return path

    def create_dataset(name):
        if use_df:
            return CacheableDataframe(df=pd.DataFrame(), name=name, checksum=name)
        else:
            return wrap(touch(name))

    dataset = training_set = test_set = validation_set = None
    if not use_split:
        dataset = create_dataset("dataset")
        cache_key = manager.get_cache_key(dataset, config)
    else:
        training_set = create_dataset("train")
        test_set = create_dataset("test")
        validation_set = create_dataset("validation")
        cache_key = manager.get_cache_key(training_set, config, validation_set, test_set)

    training_set_metadata = {
        CHECKSUM: cache_key,
    }

    cache = manager.get_dataset_cache(config, dataset, training_set, test_set, validation_set)
    cache_map = cache.cache_map
    assert len(cache_map) == 4

    train_path = os.path.join(cache_dir, alphanum(cache_key)) if use_cache_dir else os.path.join(tmpdir, "dataset")
    test_path = val_path = train_path

    if use_split and not use_cache_dir:
        train_path = os.path.join(tmpdir, "train")
        test_path = os.path.join(tmpdir, "test")
        val_path = os.path.join(tmpdir, "validation")

    # CacheableDataframe has no backing file, so its cache directory is the system tempdir.
    # CacheablePath uses the file's own directory (tmpdir).
    if use_df and not use_cache_dir:
        train_path = os.path.join(tempfile.gettempdir(), "dataset")
        test_path = val_path = train_path
        if use_split:
            train_path = os.path.join(tempfile.gettempdir(), "train")
            test_path = os.path.join(tempfile.gettempdir(), "test")
            val_path = os.path.join(tempfile.gettempdir(), "validation")

    data_ext = dataset_manager.data_format  # "parquet"
    assert cache_map[META] == f"{train_path}.meta.json"
    assert cache_map[TRAINING] == f"{train_path}.{TRAINING_PREPROC_FILE_NAME}"
    assert cache_map[TEST] == f"{test_path}.test.{data_ext}"
    assert cache_map[VALIDATION] == f"{val_path}.validation.{data_ext}"

    for cache_path in cache_map.values():
        assert not os.path.exists(cache_path)

    training_set = pd.DataFrame()
    test_set = pd.DataFrame()
    validation_set = pd.DataFrame()

    manager.create_directory()
    cache.put(training_set, test_set, validation_set, training_set_metadata)

    for cache_path in cache_map.values():
        assert os.path.exists(cache_path)

    cache.delete()

    for cache_path in cache_map.values():
        assert not os.path.exists(cache_path)


@pytest.mark.parametrize("changed_split", [None, "train", "validation", "test"])
def test_changed_split_file_invalidates_cache(tmpdir, changed_split):
    """Only the training file used to be checked, so new validation or test rows were ignored."""
    manager = PreprocessedDataCache(PandasDatasetManager(backend=LocalTestBackend()))
    config = {"input_features": [], "output_features": [], "preprocessing": {}}
    paths = {name: Path(tmpdir) / f"{name}.csv" for name in ("train", "validation", "test")}
    for path in paths.values():
        path.write_text("x,y\n1,2\n")

    def get_checksum():
        splits = {name: wrap(str(path)) for name, path in paths.items()}
        cache = manager.get_dataset_cache(config, None, splits["train"], splits["test"], splits["validation"])
        return cache.checksum

    original_checksum = get_checksum()
    if changed_split:
        paths[changed_split].write_text("x,y\n1,2\n3,4\n")

    assert (get_checksum() == original_checksum) == (changed_split is None)


@pytest.mark.parametrize("has_missing_targets", [True, False])
@pytest.mark.parametrize("keep_cache", [True, False])
def test_split_depends_on_the_training_seed(tmpdir, keep_cache, has_missing_targets):
    """Training with another seed used to reuse the cached split, and predicting to split with the default seed."""
    csv_path = Path(tmpdir) / "data.csv"
    dataset = pd.DataFrame({"x": np.arange(200.0), "y": np.arange(200.0)})
    if has_missing_targets:
        dataset.loc[::10, "y"] = None
    dataset.to_csv(csv_path, index=False)
    config = {
        "input_features": [{"name": "x", "type": "number", "preprocessing": {"normalization": None}}],
        "output_features": [{"name": "y", "type": "number"}],
        "trainer": {"epochs": 1, "batch_size": 64},
    }

    def get_test_rows(random_seed):
        model = LudwigModel(config, backend=LocalTestBackend())
        preprocessed = model.preprocess(
            str(csv_path), random_seed=random_seed, skip_save_processed_input=not keep_cache
        )
        column = model.config_obj.input_features[0].proc_column
        at_prediction, _ = preprocess_for_prediction(
            model.config_obj,
            str(csv_path),
            training_set_metadata=preprocessed.training_set_metadata,
            split="test",
            include_outputs=False,
            backend=model.backend,
        )
        at_training = set(preprocessed.test_set.dataset[column].flatten())
        assert set(at_prediction.dataset[column].flatten()) == at_training
        return at_training

    first_rows = get_test_rows(random_seed=1)
    assert get_test_rows(random_seed=2) != first_rows
    assert get_test_rows(random_seed=1) == first_rows


def test_cache_directory_receives_everything_that_is_written(tmp_path):
    """The directory had to exist, and the splits were written next to the dataset even if that is read-only."""
    dataset_dir, cache_dir = tmp_path / "data", tmp_path / "new" / "cache"
    dataset_dir.mkdir()
    csv_path = dataset_dir / "data.csv"
    pd.DataFrame({"x": np.arange(200.0), "y": np.arange(200.0)}).to_csv(csv_path, index=False)
    config = {
        "input_features": [{"name": "x", "type": "number"}],
        "output_features": [{"name": "y", "type": "number"}],
    }

    model = LudwigModel(config, backend=LocalBackend(cache_dir=str(cache_dir)))
    model.preprocess(str(csv_path), skip_save_processed_input=False)

    assert [path.name for path in dataset_dir.iterdir()] == ["data.csv"]
    assert (cache_dir / "data.split.parquet").exists()
    assert len(list(cache_dir.glob("*.meta.json"))) == 1


def test_remote_cache_directories_are_not_created(monkeypatch):
    """Creating a bucket needs permissions that writing to it does not."""
    monkeypatch.setattr("ludwig.data.cache.manager.makedirs", lambda *args, **kwargs: pytest.fail("created"))
    cache = PreprocessedDataCache(PandasDatasetManager(backend=LocalTestBackend()), cache_dir="s3://bucket/cache")
    cache.create_directory()
    assert cache.get_split_path("s3://data/loans.csv") == "s3://bucket/cache/loans.split.parquet"


def test_loaded_model_uses_the_cache(tmpdir):
    """Defaults that changed their type when the config was saved used to change the key of the cache."""
    csv_path = Path(tmpdir) / "data.csv"
    pd.DataFrame({"x": np.arange(200.0), "y": ["a", "b"] * 100, "z": [True, False] * 100}).to_csv(csv_path, index=False)
    config = ModelConfig.from_dict(
        {
            "input_features": [{"name": "x", "type": "number"}],
            "output_features": [{"name": "y", "type": "category"}, {"name": "z", "type": "binary"}],
        }
    ).to_dict()
    loaded_config = ModelConfig.from_dict(json.loads(json.dumps(config))).to_dict()

    manager = PreprocessedDataCache(PandasDatasetManager(backend=LocalTestBackend()))
    keys = [manager.get_cache_key(wrap(str(csv_path)), each_config) for each_config in (config, loaded_config)]
    assert keys[0] == keys[1]
