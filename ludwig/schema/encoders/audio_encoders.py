from typing import TYPE_CHECKING

from ludwig.api_annotations import DeveloperAPI
from ludwig.constants import AUDIO
from ludwig.schema import utils as schema_utils
from ludwig.schema.encoders.base import BaseEncoderConfig
from ludwig.schema.encoders.utils import register_encoder_config
from ludwig.schema.metadata.parameter_metadata import INTERNAL_ONLY

if TYPE_CHECKING:
    from ludwig.schema.features.preprocessing.audio import AudioPreprocessingConfig


# The models were trained with audio of this sampling rate.
PRETRAINED_AUDIO_SAMPLING_RATE = 16_000


class PretrainedAudioEncoderConfig(BaseEncoderConfig):
    """Base config for pretrained audio encoders."""

    def set_fixed_preprocessing_params(self, model_type: str, preprocessing: "AudioPreprocessingConfig"):
        """The models compute their inputs from the waveform, and recognize the padding by its value."""
        preprocessing.type = "raw"
        preprocessing.sampling_rate_in_hz = PRETRAINED_AUDIO_SAMPLING_RATE
        preprocessing.padding_value = 0.0
        preprocessing.norm = None

    use_pretrained: bool = schema_utils.Boolean(
        default=True,
        description="Download model weights from pre-trained model.",
    )

    saved_weights_in_checkpoint: bool = schema_utils.Boolean(
        default=False,
        description="Whether to load weights from the saved checkpoint.",
    )

    architecture: dict | None = schema_utils.Dict(
        default=None,
        description=(
            "The name and the Hugging Face config of the model. It is saved with trained models, which can be loaded "
            "without the original one then."
        ),
        parameter_metadata=INTERNAL_ONLY,
    )

    trainable: bool = schema_utils.Boolean(
        default=True,
        description="Is the encoder trainable.",
    )

    reduce_output: str | None = schema_utils.StringOptions(
        ["mean", "last", "cls_pooled"],
        default="mean",
        allow_none=True,
        description=(
            "How to reduce the output tensor along the time/sequence dimension. "
            "'mean' averages over all time steps, 'last' takes the last time step, "
            "'cls_pooled' takes the first time step (CLS token position), "
            "None returns the full sequence."
        ),
    )

    max_sequence_length: int | None = schema_utils.PositiveInteger(
        default=None,
        allow_none=True,
        description="Number of samples of the waveforms, which the preprocessing determines.",
        parameter_metadata=INTERNAL_ONLY,
    )

    embedding_size: int | None = schema_utils.PositiveInteger(
        default=None,
        allow_none=True,
        description="Size of each element of the input, which is 1 for waveforms.",
        parameter_metadata=INTERNAL_ONLY,
    )

    should_embed: bool = schema_utils.Boolean(
        default=False,
        description="Whether the inputs are tokens, which audio is not.",
        parameter_metadata=INTERNAL_ONLY,
    )

    def is_pretrained(self) -> bool:
        return self.use_pretrained


@DeveloperAPI
@register_encoder_config("wav2vec2", AUDIO)
class Wav2Vec2EncoderConfig(PretrainedAudioEncoderConfig):
    """Config for the Wav2Vec2 pretrained audio encoder."""

    @staticmethod
    def module_name():
        return "Wav2Vec2Encoder"

    type: str = schema_utils.ProtectedString("wav2vec2", description="Type of encoder.")

    pretrained_model_name_or_path: str = schema_utils.String(
        default="facebook/wav2vec2-base",
        allow_none=False,
        description=(
            "Name or path of the pretrained model. Can be a HuggingFace model hub identifier "
            "(e.g. 'facebook/wav2vec2-base', 'facebook/wav2vec2-large-xlsr-53') "
            "or a local path to a saved model directory."
        ),
    )


@DeveloperAPI
@register_encoder_config("whisper", AUDIO)
class WhisperEncoderConfig(PretrainedAudioEncoderConfig):
    """Config for the Whisper pretrained audio encoder."""

    @staticmethod
    def module_name():
        return "WhisperEncoder"

    type: str = schema_utils.ProtectedString("whisper", description="Type of encoder.")

    pretrained_model_name_or_path: str = schema_utils.String(
        default="openai/whisper-base",
        allow_none=False,
        description=(
            "Name or path of the pretrained model. Can be a HuggingFace model hub identifier "
            "(e.g. 'openai/whisper-base', 'openai/whisper-small', 'openai/whisper-medium', "
            "'openai/whisper-large-v3') or a local path to a saved model directory."
        ),
    )


@DeveloperAPI
@register_encoder_config("hubert", AUDIO)
class HuBERTEncoderConfig(PretrainedAudioEncoderConfig):
    """Config for the HuBERT pretrained audio encoder."""

    @staticmethod
    def module_name():
        return "HuBERTEncoder"

    type: str = schema_utils.ProtectedString("hubert", description="Type of encoder.")

    pretrained_model_name_or_path: str = schema_utils.String(
        default="facebook/hubert-base-ls960",
        allow_none=False,
        description=(
            "Name or path of the pretrained model. Can be a HuggingFace model hub identifier "
            "(e.g. 'facebook/hubert-base-ls960', 'facebook/hubert-large-ls960-ft') "
            "or a local path to a saved model directory."
        ),
    )
