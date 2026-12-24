"""Weights only fit the vocabularies and statistics that they were trained with, also when training continues."""

import json
import os

import numpy as np
import pandas as pd
import pytest

from ludwig.api import LudwigModel
from ludwig.globals import MODEL_FILE_NAME, TRAIN_SET_METADATA_FILE_NAME
from ludwig.utils import trainer_utils
from ludwig.utils.trainer_utils import ProgressTracker
from tests.integration_tests.utils import LocalTestBackend


def _write_dataset(path, counts: dict[str, int], offset: float) -> str:
    """Categories are numbered by their frequency, and numbers are normalized by their mean."""
    categories = np.repeat(list(counts), list(counts.values()))
    rows = {
        "category": categories,
        "size": np.arange(len(categories)) + offset,
        "target": np.where(categories == "a", "yes", "no"),
    }
    pd.DataFrame(rows).to_csv(path, index=False)
    return str(path)


def _config(epochs: int) -> dict:
    return {
        "input_features": [
            {"name": "category", "type": "category"},
            {"name": "size", "type": "number", "preprocessing": {"normalization": "zscore"}},
        ],
        "output_features": [{"name": "target", "type": "category"}],
        "combiner": {"type": "concat"},
        "preprocessing": {"split": {"type": "random", "probabilities": [0.8, 0.1, 0.1]}},
        "trainer": {"epochs": epochs, "batch_size": 32, "learning_rate": 0.01},
    }


def _get_feature_metadata(model) -> dict:
    metadata = json.loads(json.dumps(model.training_set_metadata, default=lambda value: value.tolist()))
    return {name: metadata[name] for name in ("category", "size", "target")}


@pytest.mark.parametrize("has_cache_of_other_model", [False, True])
def test_metadata_is_kept_after_the_dataset_changed(has_cache_of_other_model, tmp_path):
    first_path = _write_dataset(tmp_path / "first.csv", {"a": 100, "b": 60, "c": 40}, offset=0)
    second_path = _write_dataset(tmp_path / "second.csv", {"b": 100, "c": 60, "a": 40}, offset=1000)
    model = LudwigModel(_config(epochs=3), backend=LocalTestBackend())
    model.train(dataset=first_path, output_directory=str(tmp_path / "first"), skip_save_processed_input=True)
    expected = _get_feature_metadata(model)

    if has_cache_of_other_model:
        other = LudwigModel(_config(epochs=3), backend=LocalTestBackend())
        other.train(dataset=second_path, output_directory=str(tmp_path / "other"))
        assert _get_feature_metadata(other) != expected

    # Fine-tuning on another dataset
    model_path = os.path.join(tmp_path, "first", os.listdir(tmp_path / "first")[0], MODEL_FILE_NAME)
    finetuned = LudwigModel.load(model_path, backend=LocalTestBackend())
    results = finetuned.train(dataset=second_path, output_directory=str(tmp_path / "second"))
    assert _get_feature_metadata(finetuned) == expected

    # Continuing it, without its cached dataset
    for path in tmp_path.glob("second.*"):
        if path.suffix != ".csv":
            path.unlink()
    if has_cache_of_other_model:
        other.train(dataset=second_path, output_directory=str(tmp_path / "other"))
    continued = LudwigModel(_config(epochs=6), backend=LocalTestBackend())
    continued.train(dataset=second_path, model_resume_path=results.output_directory)

    assert _get_feature_metadata(continued) == expected
    with open(os.path.join(results.output_directory, MODEL_FILE_NAME, TRAIN_SET_METADATA_FILE_NAME)) as metadata_file:
        saved = json.load(metadata_file)
    assert {name: saved[name] for name in expected} == expected
    losses = continued.evaluate(dataset=second_path)[0]["target"], finetuned.evaluate(dataset=second_path)[0]["target"]
    assert losses[0]["loss"] <= losses[1]["loss"] * 1.1


def test_interrupted_saves_keep_the_previous_progress(tmp_path, monkeypatch):
    path = tmp_path / "training_progress.json"
    tracker = object.__new__(ProgressTracker)
    tracker.steps = 1
    tracker.save(str(path))

    def write_half(filepath, _):
        with open(filepath, "w") as output_file:
            output_file.write('{"steps"')
        raise KeyboardInterrupt

    monkeypatch.setattr(trainer_utils, "save_json", write_half)
    tracker.steps = 2
    with pytest.raises(KeyboardInterrupt):
        tracker.save(str(path))
    assert json.loads(path.read_text()) == {"steps": 1}
