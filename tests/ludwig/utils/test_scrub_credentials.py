import copy
import json
import logging
import sys
from types import SimpleNamespace
from unittest import mock

import pandas as pd
import pytest

from ludwig.api import LudwigModel
from ludwig.callbacks import Callback
from ludwig.contribs.comet import CometCallback
from ludwig.contribs.mlflow import MlflowCallback
from ludwig.experiment_utils import get_experiment_description
from ludwig.utils.misc_utils import scrub_command_line, scrub_creds

SECRET = "not-a-real-key"
CONFIG = {
    "input_features": [{"name": "x", "type": "number"}],
    "output_features": [{"name": "y", "type": "binary"}],
    "trainer": {"train_steps": 1, "batch_size": 8},
    "backend": {"type": "local", "credentials": {"artifacts": {"client_kwargs": {"aws_secret_access_key": SECRET}}}},
}


@pytest.mark.parametrize("key", ["credentials", "cache_credentials"])
def test_scrub_creds_keeps_the_original(key):
    config = {"backend": {"type": "local", key: {"cache": {"key": SECRET}}}}
    original = copy.deepcopy(config)
    assert scrub_creds(config) == {"backend": {"type": "local", key: {}}}
    assert config == original


@pytest.mark.parametrize("config", [{}, {"backend": "local"}, {"backend": None}, {"backend": {"type": "ray"}}])
def test_scrub_creds_without_credentials(config):
    assert scrub_creds(config) == config


@pytest.mark.parametrize(
    "arguments",
    [
        ["--config_str", json.dumps(CONFIG)],
        [f"--config_str={json.dumps(CONFIG)}"],
        ["-cs", f"backend:\n  credentials:\n    cache:\n      key: {SECRET}"],
        ["-cs", f"{{backend: {{credentials: {{cache: {{key: {SECRET}}}}}}}"],  # a bracket is missing
    ],
)
def test_scrub_command_line(arguments):
    scrubbed = scrub_command_line(["train", *arguments, "--dataset", "credentials.csv"])
    assert SECRET not in " ".join(scrubbed)
    assert scrubbed[0] == "train"
    assert scrubbed[-2:] == ["--dataset", "credentials.csv"]


def test_description_has_no_credentials(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["ludwig", "train", "--config_str", json.dumps(CONFIG)])
    description = get_experiment_description(CONFIG, dataset="data.csv", backend=mock.MagicMock())
    assert SECRET not in str(description)


def test_callbacks_and_logs_get_no_credentials(tmp_path, caplog):
    configs = []

    class ConfigCallback(Callback):
        def on_train_init(self, base_config, *args, **kwargs):
            configs.append(base_config)

        def on_train_start(self, model, config, *args, **kwargs):
            configs.append(config)

    model = LudwigModel(CONFIG, callbacks=[ConfigCallback()], logging_level=logging.INFO)
    with caplog.at_level(logging.INFO, logger="ludwig"):
        model.train(dataset=pd.DataFrame({"x": range(20), "y": [0, 1] * 10}), output_directory=str(tmp_path))

    assert len(configs) == 2
    assert SECRET not in str(configs)
    assert SECRET not in caplog.text
    saved_files = [path for path in tmp_path.rglob("*") if path.is_file()]
    assert saved_files
    assert not [path for path in saved_files if SECRET.encode() in path.read_bytes()]


def test_mlflow_config_has_no_credentials():
    with mock.patch("ludwig.contribs.mlflow.mlflow") as mlflow:
        MlflowCallback.log_config(SimpleNamespace(log_artifacts=True), CONFIG)
    (logged_config, _), _ = mlflow.log_dict.call_args
    assert logged_config["backend"] == {"type": "local", "credentials": {}}


def test_comet_command_has_no_credentials():
    command = CometCallback._make_command_line(None, "train", ["--config_str", json.dumps(CONFIG)])
    assert command.startswith("ludwig train --config_str")
    assert SECRET not in command
