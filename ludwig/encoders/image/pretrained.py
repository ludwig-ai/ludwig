import inspect
import logging

import torch
import torch.nn.functional as F

from ludwig.api_annotations import DeveloperAPI
from ludwig.constants import ENCODER_OUTPUT, IMAGE
from ludwig.encoders.image.base import ImageEncoder
from ludwig.encoders.registry import register_encoder
from ludwig.encoders.types import EncoderOutputDict
from ludwig.schema.encoders.base import BaseEncoderConfig
from ludwig.schema.encoders.image.pretrained import (
    CLIPImageEncoderConfig,
    DINOv2ImageEncoderConfig,
    SigLIPImageEncoderConfig,
)

logger = logging.getLogger(__name__)


def _is_in_checkpoint(saved_weights_in_checkpoint: bool, model_name: str, architecture: dict | None) -> bool:
    """Returns whether the weights are loaded later.

    A config that is copied from a trained model says so as well, but not if another pretrained model was chosen since.
    """
    return saved_weights_in_checkpoint and (not architecture or architecture["model_name"] == model_name)


def _get_config(
    config_cls, encoder_cls: type[ImageEncoder], model_name: str, use_pretrained: bool, architecture: dict | None
):
    """Returns the architecture of a model whose weights are loaded later, or that starts with random weights."""
    if architecture and architecture["model_name"] == model_name:
        return config_cls.from_dict(architecture["config"])
    if not use_pretrained:
        return config_cls()
    # The default configs are those of the default models, so loading one does not need the Hugging Face Hub. Only the
    # images that DINOv2 was trained with are larger, which changes the number of position embeddings.
    default_config = config_cls(image_size=518) if config_cls.model_type == "dinov2" else config_cls()
    if model_name == inspect.signature(encoder_cls.__init__).parameters["pretrained_model_name_or_path"].default:
        return default_config
    # Models that were saved before Ludwig 0.18.3 do not have the architecture.
    try:
        return config_cls.from_pretrained(model_name)
    except OSError as error:
        logger.warning(
            f"Could not load the config of `{model_name}`, so the model is assumed to have the architecture of the "
            f"default model of the encoder. Its predictions are wrong if it does not. Error: {error}"
        )
        return default_config


def _resize(images: torch.Tensor, size: int) -> torch.Tensor:
    """Resizes images to the only size that the model has position embeddings for."""
    if images.shape[-2:] == (size, size):
        return images
    return F.interpolate(images.float(), size=(size, size), mode="bilinear", antialias=True, align_corners=False)


@DeveloperAPI
@register_encoder("clip", IMAGE)
class CLIPImageEncoder(ImageEncoder):
    """CLIP image encoder (Radford et al., ICML 2021).

    Encodes images using CLIP's vision transformer. Produces embeddings aligned with
    text in a shared latent space, enabling zero-shot classification and multimodal tasks.

    Use when: zero-shot image classification, image-text retrieval, or multimodal
    fusion where visual-semantic alignment matters.
    """

    def __init__(
        self,
        pretrained_model_name_or_path: str = "openai/clip-vit-base-patch32",
        use_pretrained: bool = True,
        trainable: bool = True,
        saved_weights_in_checkpoint: bool = False,
        architecture: dict | None = None,
        encoder_config=None,
        **kwargs,
    ):
        super().__init__()
        self.config = encoder_config

        from transformers import CLIPVisionConfig, CLIPVisionModel

        if use_pretrained and not _is_in_checkpoint(
            saved_weights_in_checkpoint, pretrained_model_name_or_path, architecture
        ):
            logger.info(f"Loading pretrained CLIP vision model: {pretrained_model_name_or_path}")
            self.model = CLIPVisionModel.from_pretrained(pretrained_model_name_or_path)
        else:
            logger.info("Instantiating CLIP vision model without pretrained weights.")
            self.model = CLIPVisionModel(
                _get_config(CLIPVisionConfig, type(self), pretrained_model_name_or_path, use_pretrained, architecture)
            )

        self.architecture = {
            "model_name": pretrained_model_name_or_path,
            "config": self.model.config.to_diff_dict(),
        }
        self._output_dim = self.model.config.hidden_size

        for p in self.model.parameters():
            p.requires_grad_(trainable)

    def forward(self, inputs: torch.Tensor) -> EncoderOutputDict:
        outputs = self.model(pixel_values=_resize(inputs, self.model.config.image_size))
        return {ENCODER_OUTPUT: outputs.pooler_output}

    @staticmethod
    def get_schema_cls() -> type[BaseEncoderConfig]:
        return CLIPImageEncoderConfig

    @property
    def output_shape(self) -> torch.Size:
        return torch.Size([self._output_dim])

    @property
    def input_shape(self) -> torch.Size:
        size = self.model.config.image_size
        return torch.Size([3, size, size])


@DeveloperAPI
@register_encoder("dinov2", IMAGE)
class DINOv2ImageEncoder(ImageEncoder):
    """DINOv2 image encoder (Oquab et al., TMLR 2024).

    Self-supervised visual features that work well as frozen backbones for dense prediction
    and linear probing. No text alignment needed.

    Use when: image classification/segmentation without labels for pretraining,
    dense prediction tasks, or as a general-purpose frozen feature extractor.
    """

    def __init__(
        self,
        pretrained_model_name_or_path: str = "facebook/dinov2-base",
        use_pretrained: bool = True,
        trainable: bool = True,
        saved_weights_in_checkpoint: bool = False,
        architecture: dict | None = None,
        encoder_config=None,
        **kwargs,
    ):
        super().__init__()
        self.config = encoder_config

        from transformers import Dinov2Config, Dinov2Model

        if use_pretrained and not _is_in_checkpoint(
            saved_weights_in_checkpoint, pretrained_model_name_or_path, architecture
        ):
            logger.info(f"Loading pretrained DINOv2 model: {pretrained_model_name_or_path}")
            self.model = Dinov2Model.from_pretrained(pretrained_model_name_or_path)
        else:
            logger.info("Instantiating DINOv2 model without pretrained weights.")
            self.model = Dinov2Model(
                _get_config(Dinov2Config, type(self), pretrained_model_name_or_path, use_pretrained, architecture)
            )

        self.architecture = {
            "model_name": pretrained_model_name_or_path,
            "config": self.model.config.to_diff_dict(),
        }
        self._output_dim = self.model.config.hidden_size

        for p in self.model.parameters():
            p.requires_grad_(trainable)

    def forward(self, inputs: torch.Tensor) -> EncoderOutputDict:
        outputs = self.model(pixel_values=inputs)
        return {ENCODER_OUTPUT: outputs.pooler_output}

    @staticmethod
    def get_schema_cls() -> type[BaseEncoderConfig]:
        return DINOv2ImageEncoderConfig

    @property
    def output_shape(self) -> torch.Size:
        return torch.Size([self._output_dim])

    @property
    def input_shape(self) -> torch.Size:
        size = self.model.config.image_size
        return torch.Size([3, size, size])


@DeveloperAPI
@register_encoder("siglip", IMAGE)
class SigLIPImageEncoder(ImageEncoder):
    """SigLIP image encoder (Zhai et al., ICCV 2023).

    Uses sigmoid loss instead of softmax for image-text pre-training, enabling
    better scaling and more efficient batch processing than CLIP.

    Use when: similar to CLIP but with better scaling properties,
    or when using SigLIP-specific pretrained models.
    """

    def __init__(
        self,
        pretrained_model_name_or_path: str = "google/siglip-base-patch16-224",
        use_pretrained: bool = True,
        trainable: bool = True,
        saved_weights_in_checkpoint: bool = False,
        architecture: dict | None = None,
        encoder_config=None,
        **kwargs,
    ):
        super().__init__()
        self.config = encoder_config

        from transformers import SiglipVisionConfig, SiglipVisionModel

        if use_pretrained and not _is_in_checkpoint(
            saved_weights_in_checkpoint, pretrained_model_name_or_path, architecture
        ):
            logger.info(f"Loading pretrained SigLIP vision model: {pretrained_model_name_or_path}")
            self.model = SiglipVisionModel.from_pretrained(pretrained_model_name_or_path)
        else:
            logger.info("Instantiating SigLIP vision model without pretrained weights.")
            self.model = SiglipVisionModel(
                _get_config(SiglipVisionConfig, type(self), pretrained_model_name_or_path, use_pretrained, architecture)
            )

        self.architecture = {
            "model_name": pretrained_model_name_or_path,
            "config": self.model.config.to_diff_dict(),
        }
        self._output_dim = self.model.config.hidden_size

        for p in self.model.parameters():
            p.requires_grad_(trainable)

    def forward(self, inputs: torch.Tensor) -> EncoderOutputDict:
        outputs = self.model(pixel_values=_resize(inputs, self.model.config.image_size))
        return {ENCODER_OUTPUT: outputs.pooler_output}

    @staticmethod
    def get_schema_cls() -> type[BaseEncoderConfig]:
        return SigLIPImageEncoderConfig

    @property
    def output_shape(self) -> torch.Size:
        return torch.Size([self._output_dim])

    @property
    def input_shape(self) -> torch.Size:
        size = self.model.config.image_size
        return torch.Size([3, size, size])
