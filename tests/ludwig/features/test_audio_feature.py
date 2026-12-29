import os
from random import choice
from string import ascii_lowercase, ascii_uppercase, digits

import numpy as np
import pandas as pd
import pytest
import torch

from ludwig.backend import LOCAL_BACKEND
from ludwig.constants import BFILL, ENCODER_OUTPUT, PROC_COLUMN
from ludwig.features.audio_feature import AudioFeatureMixin, AudioInputFeature
from ludwig.schema.features.audio_feature import AudioInputFeatureConfig
from ludwig.schema.utils import load_config_with_kwargs
from ludwig.utils.torch_utils import get_torch_device
from tests.integration_tests.utils import audio_feature, category_feature, generate_data

BATCH_SIZE = 2
SEQ_SIZE = 20
AUDIO_W_SIZE = 16

CHARS = ascii_uppercase + ascii_lowercase + digits
VOCAB = ["".join(choice(CHARS) for _ in range(2)) for _ in range(256)]
DEVICE = get_torch_device()


@pytest.mark.parametrize("encoder", ["rnn", "stacked_cnn", "parallel_cnn", "stacked_parallel_cnn", "rnn", "cnnrnn"])
def test_audio_input_feature(encoder: str) -> None:
    audio_config = {
        "name": "audio_feature",
        "type": "audio",
        "preprocessing": {
            "type": "fbank",
            "window_length_in_s": 0.04,
            "window_shift_in_s": 0.02,
            "num_filter_bands": 80,
            "audio_file_length_limit_in_s": 3.0,
        },
        "encoder": {
            "type": encoder,
            "should_embed": False,
            "vocab": VOCAB,
            "max_sequence_length": SEQ_SIZE,
            "embedding_size": AUDIO_W_SIZE,
        },
    }

    audio_config, _ = load_config_with_kwargs(AudioInputFeatureConfig, audio_config)
    audio_input_feature = AudioInputFeature(audio_config).to(DEVICE)

    audio_tensor = torch.randn([BATCH_SIZE, SEQ_SIZE, AUDIO_W_SIZE], dtype=torch.float32).to(DEVICE)
    encoder_output = audio_input_feature(audio_tensor)
    assert encoder_output[ENCODER_OUTPUT].shape[1:] == audio_input_feature.output_shape


@pytest.mark.parametrize("feature_type", ["raw", "stft", "stft_phase", "group_delay", "fbank"])
def test_add_feature_data(feature_type, tmpdir):
    preprocessing_params = {
        "audio_file_length_limit_in_s": 3.0,
        "missing_value_strategy": BFILL,
        "in_memory": True,
        "padding_value": 0,
        "norm": "per_file",
        "type": feature_type,
        "window_length_in_s": 0.04,
        "window_shift_in_s": 0.02,
        "num_fft_points": None,
        "window_type": "hamming",
        "num_filter_bands": 80,
    }
    audio_dest_folder = os.path.join(tmpdir, "generated_audio")
    audio_feature_config = audio_feature(audio_dest_folder, preprocessing=preprocessing_params)
    data_df_path = generate_data(
        [audio_feature_config],
        [category_feature(vocab_size=5, reduce_input="sum")],
        os.path.join(tmpdir, "data.csv"),
        num_examples=10,
    )
    data_df = pd.read_csv(data_df_path)
    metadata = {
        audio_feature_config["name"]: AudioFeatureMixin.get_feature_meta(
            {}, data_df[audio_feature_config["name"]], preprocessing_params, LOCAL_BACKEND, True
        )
    }

    proc_df = {}
    AudioFeatureMixin.add_feature_data(
        feature_config=audio_feature_config,
        input_df=data_df,
        proc_df=proc_df,
        metadata=metadata,
        preprocessing_parameters=preprocessing_params,
        backend=LOCAL_BACKEND,
        skip_save_processed_input=False,
    )

    assert len(proc_df[audio_feature_config[PROC_COLUMN]]) == 10


def test_lazy_decode_unreadable_audio(tmpdir):
    path = os.path.join(tmpdir, "truncated.wav")
    with open(path, "wb") as f:
        f.write(b"RIFF")

    decode = AudioFeatureMixin._make_lazy_decode_fn(
        audio_feature_dict={"type": "fbank", "window_length_in_s": 0.04, "window_shift_in_s": 0.02},
        feature_dim=80,
        max_length=5,
        padding_value=0.5,
        normalization_type=None,
    )

    np.testing.assert_array_equal(decode(path), np.full((5, 80), 0.5, dtype=np.float32))


def test_padding_does_not_change_the_encoding():
    config = {
        "name": "audio",
        "type": "audio",
        "preprocessing": {"padding_value": 0.5},
        "encoder": {
            "type": "mamba",
            "should_embed": False,
            "max_sequence_length": 8,
            "embedding_size": 3,
            "d_model": 16,
            "n_layers": 2,
            "output_size": 8,
        },
    }
    config, _ = load_config_with_kwargs(AudioInputFeatureConfig, config)
    feature = AudioInputFeature(config).eval()
    audio = torch.randn(1, 5, 3)
    audio[:, 2] = 0.5  # a step within the audio that has the padding value is not padding
    padded_audio = torch.cat([audio, torch.full((1, 3, 3), 0.5)], dim=1)
    expected = feature(audio)[ENCODER_OUTPUT]
    torch.testing.assert_close(feature(padded_audio)[ENCODER_OUTPUT], expected, atol=1e-5, rtol=1e-5)
    assert feature(torch.full((1, 8, 3), 0.5))[ENCODER_OUTPUT].isfinite().all()
