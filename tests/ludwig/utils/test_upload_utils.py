from __future__ import annotations

import logging
import os
import pathlib
import shutil
from unittest import mock

import numpy as np
import pandas as pd
import pytest
from huggingface_hub.utils import filter_repo_objects

from ludwig import upload
from ludwig.api import LudwigModel
from ludwig.globals import MODEL_FILE_NAME, MODEL_HYPERPARAMETERS_FILE_NAME, MODEL_WEIGHTS_FILE_NAME
from ludwig.utils.upload_utils import HuggingFaceHub

logger = logging.getLogger(__name__)


def _build_fake_model_repo(
    destination_directory: str,
    experiment_name: str,
    file_names: list[str],
    *,
    model_directory_name: str = MODEL_FILE_NAME,
    model_weights_directory_name: str = MODEL_WEIGHTS_FILE_NAME,
) -> None:
    """This utility function accepts the "destination_directory" and list of file names on input.

    It then makes directory hierarchy "my_simple_experiment_run" / "model" / "model_weights" under
    "destination_directory" and creates empty files for each file name specified in bottom-most (leaf) directory (file
    names must be leaf file names, not paths).
    """
    # Create a temporary folder designating training output directory.
    model_directory: pathlib.Path = pathlib.Path(destination_directory) / experiment_name / model_directory_name
    model_weights_directory: pathlib.Path = model_directory / model_weights_directory_name
    model_weights_directory.mkdir(parents=True, exist_ok=True)

    # Create files within the "model_weights" subdirectory.
    file_name: str
    for file_name in file_names:
        pathlib.Path(model_weights_directory / file_name).touch()
    pathlib.Path(model_directory / MODEL_HYPERPARAMETERS_FILE_NAME).touch()


@pytest.fixture
def output_directory_manager(tmpdir) -> str:
    """This convenience fixture creates temporary directory "training_results_output" and yields it to user test
    functions.

    When the user test functions complete their execution, this fixture resumes and cleans up the temporary directory.
    """
    # Create a temporary folder designating training output directory.
    output_directory: str = str(tmpdir.mkdir("training_results_output"))

    yield output_directory

    # Clean up: Remove the temporary output directory and its contents.
    shutil.rmtree(output_directory)


@pytest.mark.parametrize(
    "file_names,error_raised",
    [
        pytest.param(
            [
                "pytorch_model.bin",
            ],
            None,
            id="pretrained_model_weights_bin",
        ),
        pytest.param(
            [
                "model.safetensors",
            ],
            None,
            id="pretrained_model_weights_safetensors",
        ),
        pytest.param(
            [
                "model-00001-of-00002.safetensors",
                "model-00002-of-00002.safetensors",
                "model.safetensors.index.json",
            ],
            None,
            id="pretrained_model_weights_safetensors_shards",
        ),
        pytest.param(
            [
                "adapter_model.bin",
            ],
            None,
            id="adapter_model_weights_bin_unmerged",  # backward compatibility for peft versions < 0.7.0
        ),
        pytest.param(
            [
                "adapter_model.safetensors",
            ],
            None,
            id="adapter_model_weights_safetensors_unmerged",
        ),
        pytest.param(
            [
                "adapter_model.bin",
                "adapter_model.safetensors",
            ],
            None,
            id="adapter_model_weights_bin_and_safetensors_unmerged",  # backward compatibility for peft versions < 0.7.0
        ),
        pytest.param(
            [
                "pytorch_model.bin",
                "adapter_model.safetensors",
            ],
            None,
            id="pretrained_model_weights_bin_and_adapter_model_weights_safetensors_merged",
        ),
        pytest.param(
            [],
            (
                ValueError,
                "Can't find model weights at {model_weights_path}. Trained model weights should either be saved as `model.safetensors` or `pytorch_model.bin` for regular model training, or have `adapter_model.bin` or `adapter_model.safetensors` if using parameter efficient fine-tuning methods like LoRA.",
            ),
            id="model_weights_missing",
        ),
        pytest.param(
            [
                "pytorch_model.safetensors",
            ],
            (
                ValueError,
                "Can't find model weights at {model_weights_path}. Trained model weights should either be saved as `model.safetensors` or `pytorch_model.bin` for regular model training, or have `adapter_model.bin` or `adapter_model.safetensors` if using parameter efficient fine-tuning methods like LoRA.",
            ),
            id="model_weights_unexpected_name_format_combination",
        ),
        pytest.param(
            [
                "pytorch_model.unkn",
            ],
            (
                ValueError,
                "Can't find model weights at {model_weights_path}. Trained model weights should either be saved as `model.safetensors` or `pytorch_model.bin` for regular model training, or have `adapter_model.bin` or `adapter_model.safetensors` if using parameter efficient fine-tuning methods like LoRA.",
            ),
            id="model_weights_unrecognized_format",
        ),
        pytest.param(
            [
                "unknown_model.safetensors",
            ],
            (
                ValueError,
                "Can't find model weights at {model_weights_path}. Trained model weights should either be saved as `model.safetensors` or `pytorch_model.bin` for regular model training, or have `adapter_model.bin` or `adapter_model.safetensors` if using parameter efficient fine-tuning methods like LoRA.",
            ),
            id="model_weights_unrecognized_name",
        ),
    ],
)
@pytest.mark.unit
def test_upload_to_hf_hub__validate_upload_parameters(
    output_directory_manager, file_names: list[str], error_raised: tuple[type, str] | None
):
    """Test "HuggingFaceHub._validate_upload_parameters()", which is executed in the path of upload to HuggingFace
    Hub; for example: `upload hf_hub -repo_id "hf-account/repo-name" --model_path.

    /content/results/api_experiment_run`.

    Each test case consists of: 1) Populating the temporary output directory ("training_results_output) with zero or
    more test model weights file; 2) Executing "HuggingFaceHub._validate_upload_parameters()"; and 3) Asserting on
    presence/absence of errors.
    """
    output_directory: str = output_directory_manager
    _build_fake_model_repo(
        destination_directory=output_directory, experiment_name="my_simple_experiment_run", file_names=file_names
    )

    model_path: pathlib.Path = pathlib.Path(output_directory) / "my_simple_experiment_run"
    model_weights_path: pathlib.Path = pathlib.Path(model_path / MODEL_FILE_NAME / MODEL_WEIGHTS_FILE_NAME)

    repo_id: str = "test_account/test_repo"
    model_path: str = str(model_path)
    if error_raised:
        error_class: type
        error_message: str
        error_class, error_message = error_raised
        with pytest.raises(error_class) as excinfo:
            HuggingFaceHub._validate_upload_parameters(
                repo_id=repo_id,
                model_path=model_path,
            )

        assert str(excinfo.value) == error_message.format(model_weights_path=model_weights_path)
    else:
        try:
            HuggingFaceHub._validate_upload_parameters(
                repo_id=repo_id,
                model_path=model_path,
            )
        except Exception as exc:
            assert False, f'"HuggingFaceHub._validate_upload_parameters()" raised an exception: "{exc}".'


@pytest.fixture
def trained_model_path(tmp_path) -> str:
    """Experiment directory of a small trained model that is not an LLM."""
    df = pd.DataFrame({"x": np.linspace(0, 1, 40), "y": ["a", "b"] * 20})
    config = {
        "input_features": [{"name": "x", "type": "number"}],
        "output_features": [{"name": "y", "type": "category"}],
        "trainer": {"epochs": 1},
    }
    return LudwigModel(config, backend="local").train(df, output_directory=str(tmp_path / "results")).output_directory


@pytest.mark.parametrize("path", ["experiment", "model", "model_with_slash"])
def test_uploaded_model_can_be_loaded(trained_model_path, tmp_path, path):
    """Only LLMs could be uploaded, because their weights are a directory."""
    uploaded = tmp_path / "repo"

    def copy_uploaded_files(folder_path, allow_patterns=None, **kwargs):
        for file in pathlib.Path(folder_path).rglob("*"):
            relative_path = str(file.relative_to(folder_path))
            if file.is_file() and (
                not allow_patterns or list(filter_repo_objects([relative_path], allow_patterns=allow_patterns))
            ):
                (uploaded / relative_path).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(file, uploaded / relative_path)
        return "commit"

    model_path = os.path.join(trained_model_path, "" if path == "experiment" else MODEL_FILE_NAME)
    if path == "model_with_slash":
        model_path += "/"
    api = mock.Mock(upload_folder=mock.Mock(side_effect=copy_uploaded_files))
    with mock.patch("ludwig.utils.upload_utils.hf_hub_login", return_value=api):
        assert LudwigModel.upload_to_hf_hub("account/model", model_path)

    assert sorted(os.listdir(uploaded)) == [
        "model_hyperparameters.json",
        "model_weights.safetensors",
        "training_set_metadata.json",
    ]
    predictions, _ = LudwigModel.load(str(uploaded), backend="local").predict(pd.DataFrame({"x": [0.5]}))
    assert len(predictions) == 1


def test_upload_needs_the_metadata_of_the_model(trained_model_path):
    os.remove(os.path.join(trained_model_path, MODEL_FILE_NAME, "training_set_metadata.json"))
    with pytest.raises(ValueError, match="Can't find 'training_set_metadata.json'"):
        HuggingFaceHub._validate_upload_parameters(repo_id="account/model", model_path=trained_model_path)


@pytest.mark.parametrize(
    "arguments, is_private", [([], False), (["--private", "true"], True), (["-p", "False"], False)]
)
def test_upload_command_reads_private(arguments, is_private):
    with mock.patch("ludwig.upload.upload_cli") as upload_cli:
        upload.cli(["hf_hub", "--repo_id", "account/model", "--model_path", "results", *arguments])
    assert upload_cli.call_args.kwargs["private"] is is_private
