import pytest
import torch

from ludwig.constants import DEFAULT_AUDIO_TENSOR_LENGTH
from ludwig.utils.audio_utils import (
    get_default_audio,
    get_fbank,
    get_group_delay,
    get_phase_stft_magnitude,
    get_stft_magnitude,
    is_audio_score,
)


@pytest.mark.parametrize(
    "path, score",
    [
        ("data.wav", 1),
        ("/home/peter/file.amb", 1),
        ("my.mp3", 1),
        ("data.ogg", 1),
        ("data.vorbis", 1),
        ("data.flac", 1),
        ("data.opus", 1),
        ("data.sphere", 1),
        ("video.mp4", 0),
        ("image.png", 0),
        (".wav/image.png", 0),
    ],
)
def test_is_audio_score(path: str, score: int):
    assert is_audio_score(path) == score


@pytest.mark.parametrize("num_samples", [1, 100, 639, 640])
@pytest.mark.parametrize(
    "get_feature,kwargs",
    [
        (get_stft_magnitude, {}),
        (get_phase_stft_magnitude, {}),
        (get_group_delay, {}),
        (get_fbank, {"num_filter_bands": 80}),
    ],
)
def test_audio_up_to_one_window_gives_one_frame(get_feature, kwargs, num_samples):
    # The window has 640 samples, and the shift has 160.
    params = {"window_length_in_s": 0.04, "window_shift_in_s": 0.01, "num_fft_points": 640, "window_type": "hamming"}
    audio = torch.rand(1, num_samples, generator=torch.Generator().manual_seed(0))

    feature = get_feature(audio, 16000, **params, **kwargs)

    assert feature.shape[1] == 1
    assert feature.isfinite().all()


def test_get_default_audio_with_different_numbers_of_channels():
    mono = torch.tensor([[1.0, 2.0]])
    stereo = torch.tensor([[3.0, 4.0, 5.0], [9.0, 9.0, 9.0]])

    audio, sampling_rate = get_default_audio([(mono, 16000), (stereo, 16000)])

    # The mean of the first channels, padded with zeros.
    assert audio.shape == (1, DEFAULT_AUDIO_TENSOR_LENGTH)
    assert audio[0, :4].tolist() == [2.0, 3.0, 2.5, 0.0]
    assert sampling_rate == 16000
