"""Tests of the data check of `ludwig preprocess`, which finds the media files that training could not decode."""

import wave
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image

from ludwig import preprocess
from ludwig.preprocess import preprocess_cli, UndecodableDataError

NUM_ROWS = 12


def _write_images(directory):
    paths = [directory / f"image_{i}.png" for i in range(NUM_ROWS)]
    for i, path in enumerate(paths):
        Image.fromarray(np.full((8, 8, 3), i, dtype=np.uint8)).save(path)
    return paths


def _write_audio(directory):
    paths = [directory / f"audio_{i}.wav" for i in range(NUM_ROWS)]
    for path in paths:
        with wave.open(str(path), "w") as file:
            file.setnchannels(1)
            file.setsampwidth(2)
            file.setframerate(16_000)
            file.writeframes(np.arange(4000, dtype=np.int16).tobytes())
    return paths


def _write_dataset(directory, paths):
    """Writes a CSV whose split column puts rows 0-7 into training, 8-9 into validation and 10-11 into test."""
    dataset_path = directory / "data.csv"
    split = [0] * 8 + [1] * 2 + [2] * 2
    pd.DataFrame({"media": paths, "label": range(NUM_ROWS), "split": split}).to_csv(dataset_path, index=False)
    return str(dataset_path)


def _config(feature_type, **preprocessing):
    return {
        "input_features": [{"name": "media", "type": feature_type, "preprocessing": preprocessing}],
        "output_features": [{"name": "label", "type": "number"}],
        "preprocessing": {"split": {"type": "fixed"}},
    }


@pytest.mark.parametrize("mode", ["lazy", "lazy_cached"])
@pytest.mark.parametrize("feature_type, write_files", [("image", _write_images), ("audio", _write_audio)])
def test_lists_the_bad_files_of_all_splits(tmp_path, feature_type, write_files, mode):
    paths = write_files(tmp_path)
    paths[3].write_bytes(b"not a media file")
    paths[9].unlink()
    config = _config(feature_type, mode=mode)

    with pytest.raises(UndecodableDataError) as raised:
        preprocess_cli(config, dataset=_write_dataset(tmp_path, paths), check_data=True, backend="local")

    summary, *lines = str(raised.value).splitlines()
    assert summary.startswith(f"2 of {NUM_ROWS} ")
    assert lines == [
        f"training set, row 3, feature `media`: {paths[3]}: ValueError: The file cannot be read.",
        f"validation set, row 1, feature `media`: {paths[9]}: ValueError: The file cannot be read.",
    ]


@pytest.mark.parametrize(
    "preprocessing, reason",
    [
        # Decoding works, but the image cannot be stacked with the others: https://github.com/ludwig-ai/ludwig/issues/4346
        ({"num_channels": 3, "height": 8, "width": 8}, r"The image has shape (4, 8, 8), but (3, 8, 8) is expected."),
        ({"infer_image_num_channels": False}, "Image has 4 channels, unlike the first image"),
    ],
)
def test_lists_images_with_another_number_of_channels(tmp_path, preprocessing, reason):
    paths = _write_images(tmp_path)
    paths[5] = tmp_path / "image_5.npy"
    np.save(paths[5], np.zeros((4, 8, 8), dtype=np.uint8))

    with pytest.raises(UndecodableDataError) as raised:
        preprocess_cli(
            _config("image", **preprocessing),
            dataset=_write_dataset(tmp_path, paths),
            check_data=True,
            backend="local",
        )

    summary, line = str(raised.value).splitlines()
    assert summary.startswith(f"1 of {NUM_ROWS} ")
    assert line.startswith(f"training set, row 5, feature `media`: {paths[5]}: ValueError: {reason}")


def test_passes_images_that_are_class_masks(tmp_path):
    dataset = _write_dataset(tmp_path, _write_images(tmp_path))
    config = _config("image", num_channels=3, height=8, width=8, infer_image_num_classes=True, num_classes=NUM_ROWS)
    preprocess_cli(config, dataset=dataset, check_data=True, backend="local")


@pytest.mark.parametrize("feature_type, write_files", [("image", _write_images), ("audio", _write_audio)])
def test_passes_good_files(tmp_path, feature_type, write_files):
    dataset = _write_dataset(tmp_path, write_files(tmp_path))
    preprocess_cli(_config(feature_type), dataset=dataset, check_data=True, backend="local")


def test_bad_files_are_not_checked_by_default(tmp_path):
    paths = _write_images(tmp_path)
    paths[3].write_bytes(b"not a media file")
    preprocess_cli(_config("image"), dataset=_write_dataset(tmp_path, paths), backend="local")


def test_warns_about_features_that_are_decoded_eagerly(tmp_path, caplog):
    dataset = _write_dataset(tmp_path, _write_images(tmp_path))
    with caplog.at_level("WARNING", logger="ludwig.preprocess"):
        preprocess_cli(_config("image", mode="eager"), dataset=dataset, check_data=True, backend="local")
    assert "does not cover the features ['media']" in caplog.text


def test_rejects_the_ray_backend_before_preprocessing(monkeypatch):
    def fail(**kwargs):
        raise AssertionError("The dataset must not be preprocessed")

    model = SimpleNamespace(backend=SimpleNamespace(BACKEND_TYPE="ray"), preprocess=fail)
    monkeypatch.setattr(preprocess, "LudwigModel", lambda **kwargs: model)
    with pytest.raises(ValueError, match="does not support the Ray backend"):
        preprocess_cli({}, check_data=True)


@pytest.mark.parametrize("is_broken", [True, False])
def test_command_line_exit_code(tmp_path, is_broken):
    paths = _write_images(tmp_path)
    if is_broken:
        paths[3].write_bytes(b"not a media file")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(_config("image")))
    arguments = ["--dataset", _write_dataset(tmp_path, paths), "-pc", str(config_path), "--check_data"]

    if is_broken:
        with pytest.raises(SystemExit) as raised:
            preprocess.cli(arguments)
        assert raised.value.code == 1
    else:
        preprocess.cli(arguments)
