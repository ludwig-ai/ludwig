"""Pretrained audio encoders using HuggingFace transformers.

All of them take raw waveforms with a sampling rate of 16 kHz, which the preprocessing of the audio feature provides, and
compute the inputs of the pretrained model in the same way as its feature extractor.
"""

import logging

import torch
import torch.nn.functional as F

from ludwig.api_annotations import DeveloperAPI
from ludwig.constants import AUDIO, ENCODER_OUTPUT
from ludwig.encoders.base import Encoder
from ludwig.encoders.pretrained_utils import get_architecture, get_config, is_in_checkpoint
from ludwig.encoders.registry import register_encoder
from ludwig.encoders.types import EncoderOutputDict
from ludwig.schema.encoders.audio_encoders import (
    HuBERTEncoderConfig,
    PRETRAINED_AUDIO_SAMPLING_RATE,
    Wav2Vec2EncoderConfig,
    WhisperEncoderConfig,
)

logger = logging.getLogger(__name__)


def _get_lengths(waveforms: torch.Tensor) -> torch.Tensor:
    """Returns the number of samples before the padding, which is the zeros at the end.

    Args:
        waveforms: Tensor of shape [batch_size, num_samples].
    """
    num_samples = waveforms.shape[1]
    positions = torch.arange(1, num_samples + 1, device=waveforms.device)
    lengths = ((waveforms != 0) * positions).amax(dim=1)
    # A silent recording does not have any other samples.
    return torch.where(lengths == 0, num_samples, lengths)


class _PretrainedAudioEncoder(Encoder):
    """Base class for encoders that apply a pretrained model to waveforms.

    Args:
        model: The pretrained model, or one whose weights are loaded later.
        pretrained_model_name_or_path: Name or path of the pretrained model.
        trainable: Whether to train the weights of the model.
        reduce_output: How to reduce the sequence of vectors: "mean", "last", "cls_pooled" (the first one) or None.
        encoder_config: The config of the encoder.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        pretrained_model_name_or_path: str,
        trainable: bool,
        reduce_output: str | None,
        encoder_config,
    ):
        super().__init__()
        self.config = encoder_config
        self.model = model
        self.architecture = get_architecture(pretrained_model_name_or_path, model)
        self._reduce_output = reduce_output
        # The audio feature sets it, because it depends on the preprocessing.
        self._max_num_samples = encoder_config.max_sequence_length if encoder_config else None
        if not trainable:
            model.requires_grad_(False)

    def _get_num_vectors(self, num_samples: torch.Tensor | int) -> torch.Tensor | int:
        """Returns the length of the output of the model for a number of samples."""
        raise NotImplementedError

    def _apply_model(self, waveforms: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Returns the output of the model with shape [batch_size, num_vectors, hidden_size]."""
        raise NotImplementedError

    def forward(self, inputs: torch.Tensor, mask: torch.Tensor | None = None) -> EncoderOutputDict:
        """Encodes waveforms.

        Args:
            inputs: Tensor of shape [batch_size, num_samples] or [batch_size, num_samples, 1].
            mask: Not used. The zeros at the end of a waveform are ignored.
        """
        waveforms = inputs.reshape(inputs.shape[0], -1)
        lengths = _get_lengths(waveforms)
        hidden = self._apply_model(waveforms, lengths)
        num_vectors = self._get_num_vectors(lengths).clamp(1, hidden.shape[1])

        if self._reduce_output == "mean":
            is_audio = torch.arange(hidden.shape[1], device=hidden.device) < num_vectors.unsqueeze(1)
            hidden = (hidden * is_audio.unsqueeze(2)).sum(dim=1) / num_vectors.unsqueeze(1)
        elif self._reduce_output == "last":
            hidden = hidden[torch.arange(hidden.shape[0], device=hidden.device), num_vectors - 1]
        elif self._reduce_output == "cls_pooled":
            hidden = hidden[:, 0]
        return {ENCODER_OUTPUT: hidden}

    @property
    def output_shape(self) -> torch.Size:
        hidden_size = self.model.config.hidden_size
        if self._reduce_output is None:
            return torch.Size([int(self._get_num_vectors(self._max_num_samples)), hidden_size])
        return torch.Size([hidden_size])

    @property
    def input_shape(self) -> torch.Size:
        return torch.Size([self._max_num_samples or 1, 1])


class _WaveformEncoder(_PretrainedAudioEncoder):
    """Base class for wav2vec 2.0 and HuBERT, which have the same inputs and the same convolutions."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # During training, the models mask spans of vectors, which has to be shorter than the audio.
        if self._max_num_samples and self._get_num_vectors(self._max_num_samples) <= self.model.config.mask_time_length:
            self.model.config.mask_time_prob = 0.0

    def _get_num_vectors(self, num_samples: torch.Tensor | int) -> torch.Tensor | int:
        for kernel_size, stride in zip(self.model.config.conv_kernel, self.model.config.conv_stride):
            num_samples = (num_samples - kernel_size) // stride + 1
        return num_samples

    def _apply_model(self, waveforms: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        is_audio = torch.arange(waveforms.shape[1], device=waveforms.device) < lengths.unsqueeze(1)
        mean = (waveforms.sum(dim=1) / lengths).unsqueeze(1)
        variance = (((waveforms - mean) * is_audio) ** 2).sum(dim=1) / lengths
        waveforms = (waveforms - mean) / torch.sqrt(variance.unsqueeze(1) + 1e-7) * is_audio
        # Models with group normalization were trained without a mask.
        attention_mask = is_audio.long() if self.model.config.feat_extract_norm == "layer" else None
        return self.model(waveforms, attention_mask=attention_mask).last_hidden_state


@DeveloperAPI
@register_encoder("wav2vec2", [AUDIO])
class Wav2Vec2Encoder(_WaveformEncoder):
    """Wav2Vec 2.0 audio encoder (Baevski et al., NeurIPS 2020).

    Self-supervised speech representation learning. Processes raw audio waveforms
    through a CNN feature encoder and transformer to produce contextualized speech
    representations. Pretrained on unlabeled speech data.

    Use when: speech recognition, speaker identification, audio classification,
    or any task requiring speech understanding from raw waveforms.
    """

    def __init__(
        self,
        pretrained_model_name_or_path: str = "facebook/wav2vec2-base",
        use_pretrained: bool = True,
        trainable: bool = True,
        saved_weights_in_checkpoint: bool = False,
        architecture: dict | None = None,
        reduce_output: str | None = "mean",
        encoder_config=None,
        **kwargs,
    ):
        from transformers import Wav2Vec2Config, Wav2Vec2Model

        if use_pretrained and not is_in_checkpoint(
            saved_weights_in_checkpoint, pretrained_model_name_or_path, architecture
        ):
            model = Wav2Vec2Model.from_pretrained(pretrained_model_name_or_path, dtype=torch.float32)
        else:
            model = Wav2Vec2Model(
                get_config(Wav2Vec2Config, type(self), pretrained_model_name_or_path, use_pretrained, architecture)
            )
        super().__init__(model, pretrained_model_name_or_path, trainable, reduce_output, encoder_config)

    @staticmethod
    def get_schema_cls():
        return Wav2Vec2EncoderConfig


@DeveloperAPI
@register_encoder("hubert", [AUDIO])
class HuBERTEncoder(_WaveformEncoder):
    """HuBERT audio encoder (Hsu et al., IEEE/ACM TASLP 2021).

    Self-supervised speech representation learning by masked prediction of hidden units.
    Learns robust speech representations from raw audio without transcriptions.

    Use when: speaker verification, emotion recognition, audio classification, or
    speech tasks where self-supervised representations outperform supervised ones.
    """

    def __init__(
        self,
        pretrained_model_name_or_path: str = "facebook/hubert-base-ls960",
        use_pretrained: bool = True,
        trainable: bool = True,
        saved_weights_in_checkpoint: bool = False,
        architecture: dict | None = None,
        reduce_output: str | None = "mean",
        encoder_config=None,
        **kwargs,
    ):
        from transformers import HubertConfig, HubertModel

        if use_pretrained and not is_in_checkpoint(
            saved_weights_in_checkpoint, pretrained_model_name_or_path, architecture
        ):
            model = HubertModel.from_pretrained(pretrained_model_name_or_path, dtype=torch.float32)
        else:
            model = HubertModel(
                get_config(HubertConfig, type(self), pretrained_model_name_or_path, use_pretrained, architecture)
            )
        super().__init__(model, pretrained_model_name_or_path, trainable, reduce_output, encoder_config)

    @staticmethod
    def get_schema_cls():
        return HuBERTEncoderConfig


@DeveloperAPI
@register_encoder("whisper", [AUDIO])
class WhisperEncoder(_PretrainedAudioEncoder):
    """Whisper audio encoder (Radford et al., ICML 2023).

    Uses only the encoder portion of OpenAI's Whisper model. Computes log-mel
    spectrograms from waveforms and produces rich audio representations. Trained on
    680,000 hours of multilingual audio data.

    The model works on 30 seconds of audio. Shorter audio is padded, and the rest of
    longer audio is ignored.

    Use when: multilingual speech, noisy audio, or tasks benefiting from Whisper's
    robust audio representations.
    """

    _FFT_SIZE = 400
    _HOP_LENGTH = 160

    def __init__(
        self,
        pretrained_model_name_or_path: str = "openai/whisper-base",
        use_pretrained: bool = True,
        trainable: bool = True,
        saved_weights_in_checkpoint: bool = False,
        architecture: dict | None = None,
        reduce_output: str | None = "mean",
        encoder_config=None,
        **kwargs,
    ):
        from transformers import WhisperConfig, WhisperModel
        from transformers.audio_utils import mel_filter_bank

        if use_pretrained and not is_in_checkpoint(
            saved_weights_in_checkpoint, pretrained_model_name_or_path, architecture
        ):
            model = WhisperModel.from_pretrained(pretrained_model_name_or_path, dtype=torch.float32)
        else:
            model = WhisperModel(
                get_config(WhisperConfig, type(self), pretrained_model_name_or_path, use_pretrained, architecture)
            )
        super().__init__(model.encoder, pretrained_model_name_or_path, trainable, reduce_output, encoder_config)

        mel_filters = mel_filter_bank(
            num_frequency_bins=self._FFT_SIZE // 2 + 1,
            num_mel_filters=self.model.config.num_mel_bins,
            min_frequency=0.0,
            max_frequency=PRETRAINED_AUDIO_SAMPLING_RATE / 2,
            sampling_rate=PRETRAINED_AUDIO_SAMPLING_RATE,
            norm="slaney",
            mel_scale="slaney",
        )
        self.register_buffer("_mel_filters", torch.tensor(mel_filters, dtype=torch.float32), persistent=False)
        self.register_buffer("_window", torch.hann_window(self._FFT_SIZE), persistent=False)

    def _get_num_vectors(self, num_samples: torch.Tensor | int) -> torch.Tensor | int:
        # A convolution of the model halves the number of frames.
        samples_per_vector = 2 * self._HOP_LENGTH
        num_vectors = (num_samples + samples_per_vector - 1) // samples_per_vector
        max_num_vectors = self.model.config.max_source_positions
        if isinstance(num_vectors, torch.Tensor):
            return num_vectors.clamp(max=max_num_vectors)
        return min(num_vectors, max_num_vectors)

    def _apply_model(self, waveforms: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        num_vectors = self._get_num_vectors(waveforms.shape[1])
        num_samples = self.model.config.max_source_positions * 2 * self._HOP_LENGTH
        waveforms = F.pad(waveforms, (0, max(0, num_samples - waveforms.shape[1])))[:, :num_samples]
        # Half precision cannot represent the small values of a power spectrum.
        with torch.autocast(device_type=waveforms.device.type, enabled=False):
            log_mel = self._get_log_mel_spectrogram(waveforms.float())
        hidden = self.model(log_mel).last_hidden_state
        return hidden[:, :num_vectors]

    def _get_log_mel_spectrogram(self, waveforms: torch.Tensor) -> torch.Tensor:
        spectrum = torch.stft(waveforms, self._FFT_SIZE, self._HOP_LENGTH, window=self._window, return_complex=True)[
            ..., :-1
        ]
        mel_spectrogram = self._mel_filters.T @ spectrum.abs() ** 2
        log_mel = mel_spectrogram.clamp(min=1e-10).log10()
        log_mel = torch.maximum(log_mel, log_mel.amax(dim=(1, 2), keepdim=True) - 8.0)
        return (log_mel + 4.0) / 4.0

    @staticmethod
    def get_schema_cls():
        return WhisperEncoderConfig
