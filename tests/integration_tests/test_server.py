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
import io
import json
import logging
import os
import struct
import sys
import zlib
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import torch
import torchaudio
from PIL import Image
from scipy.io import wavfile
from starlette.datastructures import UploadFile

from ludwig import serve
from ludwig.api import LudwigModel
from ludwig.constants import BATCH_SIZE, TRAINER
from ludwig.serve import server
from ludwig.utils import serving_limits, serving_media
from ludwig.utils.data_utils import read_csv
from ludwig.utils.image_utils import read_image_from_path
from tests.integration_tests.utils import (
    audio_feature,
    category_feature,
    generate_data,
    image_feature,
    LocalTestBackend,
    number_feature,
    text_feature,
)

logger = logging.getLogger(__name__)

ALL_FEATURES_PRESENT_ERROR = "Data received does not contain all input features"

try:
    from starlette.testclient import TestClient
except ImportError:
    logger.error(
        " fastapi and other serving dependencies are not installed. "
        "In order to install all serving dependencies run "
        "pip install ludwig[serve]"
    )
    sys.exit(-1)


def train_and_predict_model(input_features, output_features, data_csv, output_directory):
    """Helper method to avoid code repetition for training a model and using it for prediction.

    :param input_features: input schema
    :param output_features: output schema
    :param data_csv: path to data
    :param output_directory: model output directory
    :return: None
    """
    config = {
        "input_features": input_features,
        "output_features": output_features,
        "combiner": {"type": "concat", "output_size": 14},
        TRAINER: {"train_steps": 1, BATCH_SIZE: 128},
    }
    model = LudwigModel(config, backend=LocalTestBackend())
    model.train(
        dataset=data_csv,
        skip_save_processed_input=True,
        skip_save_progress=True,
        skip_save_unprocessed_output=True,
        output_directory=output_directory,
    )
    model.predict(dataset=data_csv, output_directory=output_directory)
    return model


def train_and_predict_model_with_stratified_split(input_features, output_features, data_csv, output_directory):
    """Same as above, but with stratified split."""
    print(f'output_features[0]["column"]: {output_features[0]["column"]}')
    config = {
        "input_features": input_features,
        "output_features": output_features,
        TRAINER: {"train_steps": 1, BATCH_SIZE: 128},
        "preprocessing": {
            "split": {"column": output_features[0]["column"], "probabilities": [0.7, 0.1, 0.2], "type": "stratify"},
        },
    }
    model = LudwigModel(config, backend=LocalTestBackend())
    model.train(
        dataset=data_csv,
        skip_save_processed_input=True,
        skip_save_progress=True,
        skip_save_unprocessed_output=True,
        output_directory=output_directory,
    )
    model.predict(dataset=data_csv, output_directory=output_directory)
    return model


def output_keys_for(output_features, dataset_df):
    keys = []
    for feature in output_features:
        name = feature["name"]
        if feature["type"] == "category":
            keys.append(f"{name}_predictions")
            keys.append(f"{name}_probability")
            keys.append(f"{name}_probabilities")
            for category in dataset_df[feature["column"]].unique():
                keys.append(f"{name}_probabilities_{category}")

        elif feature["type"] == "number":
            keys.append(f"{name}_predictions")
        else:
            raise NotImplementedError
    return keys


def convert_to_form(entry):
    data = {}
    files = []
    for k, v in entry.items():
        if isinstance(v, str) and os.path.exists(v):
            file = open(v, "rb")
            files.append((k, (v, file.read(), "application/octet-stream")))
        else:
            data[k] = v
    return data, files


def convert_to_batch_form(data_df):
    data = data_df.to_dict(orient="split")
    files = {
        "dataset": (None, json.dumps(data), "application/json"),
    }
    for row in data["data"]:
        for v in row:
            if isinstance(v, str) and os.path.exists(v) and v not in files:
                files[v] = (v, open(v, "rb"), "application/octet-stream")
    return files


def test_server_integration_with_images(tmpdir):
    # Image Inputs
    image_dest_folder = os.path.join(tmpdir, "generated_images")

    # Resnet encoder
    input_features = [
        image_feature(
            folder=image_dest_folder,
            encoder={"output_size": 16, "out_channels": 8},
            preprocessing={
                "in_memory": True,
                "height": 32,
                "width": 32,
                "num_channels": 3,
                "lazy_cache_dir": str(tmpdir / "lazy_media"),
            },
        ),
        text_feature(encoder={"type": "embed", "min_len": 1}),
        number_feature(normalization="zscore"),
    ]
    output_features = [category_feature(decoder={"vocab_size": 4}), number_feature()]

    np.random.seed(123)  # reproducible synthetic data
    rel_path = generate_data(input_features, output_features, os.path.join(tmpdir, "dataset.csv"))

    model = train_and_predict_model(input_features, output_features, data_csv=rel_path, output_directory=tmpdir)

    app = server(model)
    client = TestClient(app)
    response = client.get("/")
    assert response.status_code == 200

    response = client.post("/predict")
    # expect the HTTP 400 error code for this situation
    assert response.status_code == 400
    assert ALL_FEATURES_PRESENT_ERROR in str(response.json())

    data_df = read_csv(rel_path)

    # One-off prediction
    first_entry = data_df.T.to_dict()[0]
    data, files = convert_to_form(first_entry)
    server_response = client.post("/predict", data=data, files=files)
    assert server_response.status_code == 200
    server_response = server_response.json()

    server_response_keys = sorted(list(server_response.keys()))
    assert server_response_keys == sorted(output_keys_for(output_features, data_df))

    model_output, _ = model.predict(dataset=[first_entry], data_format=dict)
    model_output = model_output.to_dict("records")[0]
    assert model_output == server_response

    # Batch prediction
    assert len(data_df) > 1
    files = convert_to_batch_form(data_df)
    server_response = client.post("/batch_predict", files=files)
    assert server_response.status_code == 200
    server_response = server_response.json()

    server_response_keys = sorted(server_response["columns"])
    assert server_response_keys == sorted(output_keys_for(output_features, data_df))
    assert len(data_df) == len(server_response["data"])

    model_output, _ = model.predict(dataset=data_df)
    model_output = model_output.to_dict("split")
    assert model_output == server_response


def test_server_integration_with_stratified_split(tmpdir):
    input_features = [
        text_feature(encoder={"type": "embed", "min_len": 1}),
        number_feature(normalization="zscore"),
    ]
    output_features = [category_feature(decoder={"vocab_size": 4})]

    np.random.seed(123)  # reproducible synthetic data
    rel_path = generate_data(input_features, output_features, os.path.join(tmpdir, "dataset.csv"), num_examples=50)

    model = train_and_predict_model_with_stratified_split(
        input_features, output_features, data_csv=rel_path, output_directory=tmpdir
    )

    app = server(model)
    client = TestClient(app)
    response = client.get("/")
    assert response.status_code == 200

    response = client.post("/predict")
    # expect the HTTP 400 error code for this situation
    assert response.status_code == 400
    assert ALL_FEATURES_PRESENT_ERROR in str(response.json())

    data_df = read_csv(rel_path)

    # One-off prediction
    first_entry = data_df.T.to_dict()[0]
    data, files = convert_to_form(first_entry)
    server_response = client.post("/predict", data=data, files=files)
    assert server_response.status_code == 200
    server_response = server_response.json()

    server_response_keys = sorted(list(server_response.keys()))
    assert server_response_keys == sorted(output_keys_for(output_features, data_df))

    model_output, _ = model.predict(dataset=[first_entry], data_format=dict)
    model_output = model_output.to_dict("records")[0]
    assert model_output == server_response

    # Batch prediction
    assert len(data_df) > 1
    files = convert_to_batch_form(data_df)
    server_response = client.post("/batch_predict", files=files)
    assert server_response.status_code == 200
    server_response = server_response.json()

    server_response_keys = sorted(server_response["columns"])
    assert server_response_keys == sorted(output_keys_for(output_features, data_df))
    assert len(data_df) == len(server_response["data"])

    model_output, _ = model.predict(dataset=data_df)
    model_output = model_output.to_dict("split")
    assert model_output == server_response


@pytest.mark.parametrize("single_record", [False, True])
def test_server_integration_with_audio(single_record, tmpdir):
    # Audio Inputs
    audio_dest_folder = os.path.join(tmpdir, "generated_audio")

    # Resnet encoder
    input_features = [
        audio_feature(
            folder=audio_dest_folder,
        ),
        text_feature(encoder={"type": "embed", "min_len": 1}),
        number_feature(normalization="zscore"),
    ]
    output_features = [category_feature(decoder={"vocab_size": 4}), number_feature()]

    rel_path = generate_data(input_features, output_features, os.path.join(tmpdir, "dataset.csv"))

    model = train_and_predict_model(input_features, output_features, data_csv=rel_path, output_directory=tmpdir)

    app = server(model)
    client = TestClient(app)
    response = client.get("/")
    assert response.status_code == 200

    response = client.post("/predict")
    # expect the HTTP 400 error code for this situation
    assert response.status_code == 400
    assert ALL_FEATURES_PRESENT_ERROR in str(response.json())

    data_df = read_csv(rel_path)

    if single_record:
        # Single record prediction
        first_entry = data_df.T.to_dict()[0]
        data, files = convert_to_form(first_entry)
        server_response = client.post("/predict", data=data, files=files)
        assert server_response.status_code == 200
        server_response = server_response.json()

        server_response_keys = sorted(list(server_response.keys()))
        assert server_response_keys == sorted(output_keys_for(output_features, data_df))

        model_output, _ = model.predict(dataset=[first_entry], data_format=dict)
        model_output = model_output.to_dict("records")[0]
        assert model_output == server_response
    else:
        # Batch prediction
        assert len(data_df) > 1
        files = convert_to_batch_form(data_df)
        server_response = client.post("/batch_predict", files=files)
        assert server_response.status_code == 200
        server_response = server_response.json()

        server_response_keys = sorted(server_response["columns"])
        assert server_response_keys == sorted(output_keys_for(output_features, data_df))
        assert len(data_df) == len(server_response["data"])

        model_output, _ = model.predict(dataset=data_df)
        model_output = model_output.to_dict("split")
        assert model_output == server_response


def _wav_bytes(samples: torch.Tensor, sampling_rate: int = 16000) -> bytes:
    """Contents of a 16 bit WAV file with the samples, which have a dimension for channels and one for time."""
    file = io.BytesIO()
    wavfile.write(file, sampling_rate, (samples.numpy().T * 32767).astype(np.int16))
    return file.getvalue()


def _media_model(feature_type, *, name="media", **preprocessing):
    feature = {"name": name, "column": "media", "type": feature_type, "preprocessing": preprocessing}
    return Mock(
        config={
            "input_features": [feature],
            "output_features": [],
        }
    )


@pytest.mark.parametrize("feature_type", ["image", "audio"])
@pytest.mark.parametrize("endpoint", ["/predict", "/batch_predict"])
def test_multipart_media_requires_upload(feature_type, endpoint):
    model = _media_model(feature_type, name="model_feature")
    data = {"media": "attachment"}
    if endpoint == "/batch_predict":
        data = {"dataset": json.dumps({"columns": ["media"], "data": [["attachment"]]})}

    response = TestClient(server(model)).post(endpoint, data=data)

    assert response.status_code == 400
    assert response.json() == {"error": "Upload a file for media input 'media'."}
    model.predict.assert_not_called()


def test_batch_resolves_uploads_only_in_media_columns():
    model = _media_model("audio")
    model.config["input_features"].extend(
        [
            {"name": "caption", "column": "caption", "type": "text"},
            {"name": "embedding", "column": "embedding", "type": "vector"},
        ]
    )
    paths = []
    samples = torch.sin(torch.arange(1600) / 10)[None]

    def predict(dataset):
        paths.extend(Path(value) for value in dataset["media"])
        for path in paths:
            decoded, sampling_rate = torchaudio.load(str(path))
            assert sampling_rate == 16000
            torch.testing.assert_close(decoded, samples, atol=1e-4, rtol=0)
        assert dataset["caption"].tolist() == ["upload.wav", "ordinary text"]
        assert dataset["embedding"].tolist() == [[1], [2]]
        return pd.DataFrame({"result": [1, 2]}), None

    model.predict.side_effect = predict
    dataset = {
        "columns": ["media", "caption", "embedding"],
        "data": [["upload.wav", "upload.wav", [1]], ["upload.wav", "ordinary text", [2]]],
    }
    response = TestClient(server(model)).post(
        "/batch_predict",
        data={"dataset": json.dumps(dataset)},
        files={"file": ("upload.wav", _wav_bytes(samples), "audio/wav")},
    )

    assert response.status_code == 200
    assert len(paths) == 2 and paths[0] == paths[1]
    assert not paths[0].exists()


@pytest.mark.parametrize("endpoint", ["/predict", "/batch_predict"])
@pytest.mark.parametrize("limit", ["request", "upload", "pixels"])
def test_serving_enforces_media_limits(endpoint, limit, monkeypatch):
    if limit == "request":
        monkeypatch.setattr(serving_limits, "MAX_REQUEST_BYTES", 64)
    elif limit == "upload":
        monkeypatch.setattr(serve, "MAX_UPLOAD_BYTES", 32)
    else:
        monkeypatch.setattr(serving_media, "MAX_IMAGE_PIXELS", 8)

    image = io.BytesIO()
    Image.new("RGB", (4, 4)).save(image, format="PNG")
    model = _media_model("image")
    data = {}
    field = "media"
    if endpoint == "/batch_predict":
        field = "file"
        data = {"dataset": json.dumps({"columns": ["media"], "data": [["upload.png"]]})}
    response = TestClient(server(model)).post(
        endpoint, data=data, files={field: ("upload.png", image.getvalue(), "image/png")}
    )

    assert response.status_code == 413
    model.predict.assert_not_called()


def test_serving_limits_streamed_form_without_content_length(monkeypatch):
    monkeypatch.setattr(serving_limits, "MAX_REQUEST_BYTES", 12)
    model = _media_model("image")
    response = TestClient(server(model)).post(
        "/predict",
        headers={"content-type": "application/x-www-form-urlencoded"},
        content=iter([b"media=", b"placeholder"]),
    )

    assert response.status_code == 413
    model.predict.assert_not_called()


def _post_batch(model, filenames, uploads, **server_options):
    """Sends a batch request with one row for each file name."""
    dataset = {"columns": ["media"], "data": [[filename] for filename in filenames]}
    files = [("file", (name, contents, "application/octet-stream")) for name, contents in uploads.items()]
    return TestClient(server(model, **server_options)).post(
        "/batch_predict", data={"dataset": json.dumps(dataset)}, files=files
    )


def _answering(model):
    model.predict.side_effect = lambda dataset: (pd.DataFrame({"result": [1] * len(dataset)}), None)
    return model


def test_batch_rows_are_limited():
    image = io.BytesIO()
    Image.new("RGB", (4, 4)).save(image, format="PNG")
    model = _answering(_media_model("image"))
    uploads = {"a.png": image.getvalue()}

    assert _post_batch(model, ["a.png"] * 3, uploads, max_batch_rows=3).status_code == 200
    model.predict.reset_mock()
    response = _post_batch(model, ["a.png"] * 4, uploads, max_batch_rows=3)

    assert response.status_code == 413
    assert response.json() == {"error": "Prediction batch exceeds 3 rows."}
    model.predict.assert_not_called()


@pytest.mark.parametrize("feature_type", ["image", "audio"])
def test_media_limits_count_each_row(feature_type, monkeypatch):
    # One upload is decoded or resized again for each row that names it.
    monkeypatch.setattr(serving_media, "MAX_BATCH_PIXELS", 40)
    monkeypatch.setattr(serving_media, "MAX_BATCH_AUDIO_SECONDS", 0.25)
    image = io.BytesIO()
    Image.new("RGB", (4, 4)).save(image, format="PNG")
    contents = {"image": image.getvalue(), "audio": _wav_bytes(torch.zeros(1, 1600))}[feature_type]
    model = _answering(_media_model(feature_type))

    assert _post_batch(model, ["a"] * 2, {"a": contents}).status_code == 200
    model.predict.reset_mock()
    assert _post_batch(model, ["a"] * 3, {"a": contents}).status_code == 413
    model.predict.assert_not_called()


@pytest.mark.parametrize("limit", ["MAX_AUDIO_SECONDS", "MAX_BATCH_AUDIO_SAMPLES"])
def test_long_audio_is_rejected(limit, monkeypatch):
    model = _answering(_media_model("audio"))
    uploads = {"a.wav": _wav_bytes(torch.zeros(2, 16000))}
    assert _post_batch(model, ["a.wav"], uploads).status_code == 200
    model.predict.reset_mock()

    monkeypatch.setattr(serving_media, limit, 0.5 if limit == "MAX_AUDIO_SECONDS" else 16000)
    response = _post_batch(model, ["a.wav"], uploads)

    assert response.status_code == 413
    assert response.json() == {"error": "Uploaded audio exceeds the length limit."}
    model.predict.assert_not_called()


@pytest.mark.parametrize("sampling_rate", [1, 47999, 383975, 400000])
def test_unusual_sampling_rates_are_rejected(sampling_rate):
    model = _media_model("audio", sampling_rate_in_hz=48000)
    response = _post_batch(model, ["a.wav"], {"a.wav": _wav_bytes(torch.zeros(1, 1600), sampling_rate)})
    assert response.status_code == 400
    assert "sampling rate" in response.json()["error"]
    model.predict.assert_not_called()


@pytest.mark.parametrize("sampling_rate, target", [(5512, 16000), (22255, 16000), (44100, 48000), (47999, None)])
def test_other_sampling_rates_are_accepted(sampling_rate, target):
    model = _answering(_media_model("audio", sampling_rate_in_hz=target))
    uploads = {"a.wav": _wav_bytes(torch.zeros(1, 1600), sampling_rate)}
    assert _post_batch(model, ["a.wav"], uploads).status_code == 200


def test_work_to_convert_sampling_rates_is_limited(monkeypatch):
    monkeypatch.setattr(serving_media, "MAX_BATCH_FILTER_COEFFICIENTS", 2 * 160 * 147)
    model = _answering(_media_model("audio", sampling_rate_in_hz=48000))
    uploads = {"a.wav": _wav_bytes(torch.zeros(1, 1600), 44100)}
    assert _post_batch(model, ["a.wav"] * 2, uploads).status_code == 200
    assert _post_batch(model, ["a.wav"] * 3, uploads).status_code == 413


@pytest.mark.parametrize(
    "start, is_audio",
    [
        (b"\xff\xfb\x90", True),  # MP3
        (bytes(500) + b"\xff\xfb\x90", True),
        (bytes(500) + b"ID3\x04\x00\x00\x00\x00\x00\x02ab\xff\xfb\x90", True),
        (b"fLaC" + bytes(600) + b"<MPD", True),  # can be in compressed audio by chance
        (b"fLaC" + bytes(600) + b"<mpd profiles='urn:mpeg:DASH:profile:isoff-live:2011'", False),
        (b"\xff\xf1\x50", True),  # AAC
        (b"\x00\x00\x00\x20ftypM4A ", True),
        (b".snd\x00\x00\x00\x18", True),
        ((b"\x47" + bytes(187)) * 3, True),
        (b"\xff\xe0\n", False),
        (b"s=abftypjp2 ", False),
        (b"\x47" + bytes(600), False),
        (b"", False),
    ],
)
def test_audio_containers(start, is_audio):
    assert serving_media._is_audio_container(start) == is_audio
    # FFmpeg finds descriptions of network streams behind other contents.
    assert not serving_media._is_audio_container(start + b"\nv=0\nc=IN IP4 127.0.0.1\nm=audio 9 RTP/AVP 0\n")


@pytest.mark.parametrize("filename", ["a.wav", "a.m3u8"])
@pytest.mark.parametrize("prefix", [b"", b"ID3\x04\x00\x00\x00\x00\x00\x00"])
@pytest.mark.parametrize(
    "contents", ["ffconcat version 1.0\nfile {name}\n", "#EXTM3U\n#EXTINF:1,\n{path}\n#EXT-X-ENDLIST\n"]
)
def test_audio_uploads_cannot_refer_to_other_files(filename, prefix, contents, tmp_path):
    other = tmp_path / "other.wav"
    other.write_bytes(_wav_bytes(torch.zeros(1, 1600)))
    model = _media_model("audio")
    upload = prefix + contents.format(name=other.name, path=other).encode()

    response = _post_batch(model, [filename], {filename: upload})

    assert response.status_code == 400
    assert response.json() == {"error": "Upload a supported audio file."}
    model.predict.assert_not_called()


@pytest.mark.parametrize("container", ["wav", "mp3", "flac", "ogg", "tagged mp3"])
def test_audio_uploads_keep_their_samples(container, tmp_path):
    from torchcodec.encoders import AudioEncoder

    path = tmp_path / f"original.{container.split()[-1]}"
    # The rate is one that the encoders of all formats support.
    AudioEncoder(torch.stack([torch.sin(torch.arange(24000) / n) / 2 for n in (10, 20)]), sample_rate=48000).to_file(
        path
    )
    if container == "tagged mp3":
        path.write_bytes(b"ID3\x04\x00\x00\x00\x00\x01\x00" + bytes(128) + path.read_bytes())
    expected, expected_rate = torchaudio.load(str(path))

    with ExitStack() as files:
        upload = UploadFile(io.BytesIO(path.read_bytes()), filename="x")
        converted, _ = serve._read_media_upload(upload, serve._Input("audio"), files, serving_media.MediaBudget())
        samples, sampling_rate = torchaudio.load(converted)

    assert sampling_rate == expected_rate
    torch.testing.assert_close(samples, expected, atol=0, rtol=0)
    assert not os.path.exists(converted)


def _png_bytes(color, mode="RGB", size=(16, 16)) -> bytes:
    file = io.BytesIO()
    Image.new(mode, size, color).save(file, format="PNG")
    return file.getvalue()


def _palette_png() -> bytes:
    file = io.BytesIO()
    Image.new("RGB", (16, 16), (255, 0, 0)).quantize(4).save(file, format="PNG")
    return file.getvalue()


def _deep_png() -> bytes:
    """A PNG of three channels with 16 bits, which PIL cannot write."""

    def chunk(name, data):
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))

    rows = (b"\0" + struct.pack(">HHH", 65535, 256, 0) * 16) * 16
    header = struct.pack(">IIBBBBB", 16, 16, 16, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")


@pytest.mark.parametrize(
    "image_bytes",
    [_png_bytes(7, "L"), _png_bytes((7, 9), "LA"), _png_bytes((1, 2, 3, 4), "RGBA"), _palette_png(), _deep_png()],
    ids=["gray", "gray with alpha", "alpha", "palette", "16 bits"],
)
def test_images_are_read_as_for_the_training(image_bytes, tmp_path):
    training_path = tmp_path / "image.png"
    training_path.write_bytes(image_bytes)
    seen = []

    def predict(dataset):
        seen.extend(read_image_from_path(path, 3) for path in dataset["media"])
        return pd.DataFrame({"result": [1]}), None

    model = _media_model("image")
    model.predict.side_effect = predict
    assert _post_batch(model, ["a"], {"a": image_bytes}).status_code == 200
    assert torch.equal(seen[0], read_image_from_path(str(training_path), 3))


def test_photos_with_added_pictures_are_accepted():
    file = io.BytesIO()
    pictures = [Image.new("RGB", (8, 8), color) for color in ("red", "blue")]
    pictures[0].save(file, format="MPO", save_all=True, append_images=pictures[1:])
    model = _answering(_media_model("image"))
    assert _post_batch(model, ["a.jpg"], {"a.jpg": file.getvalue()}).status_code == 200


@pytest.mark.parametrize("mode", ["lazy", "lazy_cached", "eager"])
def test_each_upload_gets_its_own_answer(mode, tmp_path, monkeypatch):
    """The first image that a server got used to be the input of all following predictions."""
    monkeypatch.setattr("ludwig.data.lazy_utils.get_default_lazy_cache_dir", lambda: tmp_path)
    colors = {"red": (255, 0, 0), "blue": (0, 0, 255)}
    rows = []
    for index in range(40):
        color = "red" if index % 2 else "blue"
        path = tmp_path / f"{index}.png"
        path.write_bytes(_png_bytes(colors[color]))
        rows.append({"photo": str(path), "color": color})
    preprocessing = {"height": 16, "width": 16, "num_channels": 3, "mode": mode}
    config = {
        "input_features": [
            {
                "name": "photo",
                "type": "image",
                "encoder": {"type": "stacked_cnn", "output_size": 8},
                "preprocessing": preprocessing,
            }
        ],
        "output_features": [{"name": "color", "type": "category"}],
        "trainer": {"epochs": 1, "batch_size": 16},
    }
    model = LudwigModel(config, backend=LocalTestBackend())
    model.train(dataset=pd.DataFrame(rows), skip_save_processed_input=True, output_directory=str(tmp_path / "results"))
    files_after_training = set(tmp_path.rglob("*"))
    client = TestClient(server(model))

    def predict(color):
        response = client.post("/predict", files={"photo": ("a.png", _png_bytes(colors[color]), "image/png")})
        return response.json()["color_probabilities"]

    def predict_from_path(color):
        predictions, _ = model.predict(dataset=pd.DataFrame(rows).query("color == @color").head(1))
        return predictions["color_probabilities"].iloc[0]

    answers = {color: predict(color) for color in ("red", "blue")}
    assert answers["red"] != answers["blue"]
    for color, answer in answers.items():
        np.testing.assert_allclose(answer, predict_from_path(color), rtol=1e-5)
    assert set(tmp_path.rglob("*")) == files_after_training  # uploads do not stay on the disk


def test_models_that_use_a_media_column_twice_are_refused():
    """The last feature decided how a column was read, so the server opened the path or URL that a client sent."""
    model = _media_model("image")
    model.config["input_features"].append({"name": "kind", "column": "media", "type": "category"})
    with pytest.raises(ValueError, match="'media' is the input of features of different types"):
        server(model)


@pytest.mark.parametrize(
    "dataset",
    [
        {"columns": ["x"], "data": {"x": [1] * 5}},
        {"columns": ["x"], "data": [1, 2]},
        {"columns": ["x"], "data": [[1, 2]]},
        {"columns": ["x"], "data": [[1]], "index": [1, 2]},
        {"columns": "x", "data": [[1]]},
        [],
        None,
    ],
)
def test_batches_have_to_be_tables(dataset):
    """An object of columns got around the limit on rows."""
    model = Mock(config={"input_features": [{"name": "x", "column": "x", "type": "number"}], "output_features": []})
    data = {"dataset": json.dumps(dataset)} if dataset is not None else {"other": "1"}
    assert TestClient(server(model)).post("/batch_predict", data=data).status_code == 400
    model.predict.assert_not_called()


@pytest.mark.parametrize("index", [None, [7]])
def test_batches_can_have_an_index(index):
    model = Mock(config={"input_features": [{"name": "x", "column": "x", "type": "number"}], "output_features": []})
    model.predict.side_effect = lambda dataset: (dataset, None)
    data = {"dataset": json.dumps({"columns": ["x"], "data": [[1]], "index": index})}
    response = TestClient(server(model)).post("/batch_predict", data=data)
    assert (response.status_code, response.json()["index"]) == (200, index or [0])
