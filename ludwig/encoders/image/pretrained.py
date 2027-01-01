import logging

import torch
import torch.nn.functional as F

from ludwig.api_annotations import DeveloperAPI
from ludwig.constants import ENCODER_OUTPUT, IMAGE
from ludwig.encoders.image.base import ImageEncoder
from ludwig.encoders.pretrained_utils import get_architecture, get_config, is_in_checkpoint
from ludwig.encoders.registry import register_encoder
from ludwig.encoders.types import EncoderOutputDict
from ludwig.schema.encoders.base import BaseEncoderConfig
from ludwig.schema.encoders.image.pretrained import (
    CLIPImageEncoderConfig,
    DINOv2ImageEncoderConfig,
    SigLIPImageEncoderConfig,
)

logger = logging.getLogger(__name__)


def _resize(images: torch.Tensor, size: int) -> torch.Tensor:
    """Resizes images to the only size that the model has position embeddings for."""
    if images.shape[-2:] == (size, size):
        return images
    return F.interpolate(images.float(), size=(size, size), mode="bilinear", antialias=True, align_corners=False)


class PatchImageEncoder(ImageEncoder):
    """Hugging Face vision transformers with a single patch embedding grid."""

    num_prefix_tokens = 1

    def forward(self, inputs: torch.Tensor) -> EncoderOutputDict:
        pixels = inputs if self.dynamic_resolution else _resize(inputs, self.model.config.image_size)
        outputs = self.model(pixel_values=pixels)
        if self.reduce_output == "default":
            return {ENCODER_OUTPUT: outputs.pooler_output}

        patch = self.model.config.patch_size
        height, width = pixels.shape[-2:]
        tokens = outputs.last_hidden_state[:, self.num_prefix_tokens :]
        return self.spatial_output(self.patch_grid(tokens, height // patch, width // patch))

    dynamic_resolution = False


@DeveloperAPI
@register_encoder("clip", IMAGE)
class CLIPImageEncoder(PatchImageEncoder):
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
        reduce_output: str | None = "default",
        encoder_config=None,
        **kwargs,
    ):
        super().__init__(reduce_output)
        self.config = encoder_config

        from transformers import CLIPVisionConfig, CLIPVisionModel

        if use_pretrained and not is_in_checkpoint(
            saved_weights_in_checkpoint, pretrained_model_name_or_path, architecture
        ):
            logger.info(f"Loading pretrained CLIP vision model: {pretrained_model_name_or_path}")
            self.model = CLIPVisionModel.from_pretrained(pretrained_model_name_or_path, dtype=torch.float32)
        else:
            logger.info("Instantiating CLIP vision model without pretrained weights.")
            self.model = CLIPVisionModel(
                get_config(CLIPVisionConfig, type(self), pretrained_model_name_or_path, use_pretrained, architecture)
            )

        self.architecture = get_architecture(pretrained_model_name_or_path, self.model)
        self._output_dim = self.model.config.hidden_size

        for p in self.model.parameters():
            p.requires_grad_(trainable)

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
class DINOv2ImageEncoder(PatchImageEncoder):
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
        reduce_output: str | None = "default",
        encoder_config=None,
        **kwargs,
    ):
        super().__init__(reduce_output)
        self.config = encoder_config

        from transformers import Dinov2Config, Dinov2Model

        if use_pretrained and not is_in_checkpoint(
            saved_weights_in_checkpoint, pretrained_model_name_or_path, architecture
        ):
            logger.info(f"Loading pretrained DINOv2 model: {pretrained_model_name_or_path}")
            self.model = Dinov2Model.from_pretrained(pretrained_model_name_or_path, dtype=torch.float32)
        else:
            logger.info("Instantiating DINOv2 model without pretrained weights.")
            self.model = Dinov2Model(
                get_config(Dinov2Config, type(self), pretrained_model_name_or_path, use_pretrained, architecture)
            )

        self.architecture = get_architecture(pretrained_model_name_or_path, self.model)
        self._output_dim = self.model.config.hidden_size

        for p in self.model.parameters():
            p.requires_grad_(trainable)

    dynamic_resolution = True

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
class SigLIPImageEncoder(PatchImageEncoder):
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
        reduce_output: str | None = "default",
        encoder_config=None,
        **kwargs,
    ):
        super().__init__(reduce_output)
        self.config = encoder_config

        from transformers import SiglipVisionConfig, SiglipVisionModel

        if use_pretrained and not is_in_checkpoint(
            saved_weights_in_checkpoint, pretrained_model_name_or_path, architecture
        ):
            logger.info(f"Loading pretrained SigLIP vision model: {pretrained_model_name_or_path}")
            self.model = SiglipVisionModel.from_pretrained(pretrained_model_name_or_path, dtype=torch.float32)
        else:
            logger.info("Instantiating SigLIP vision model without pretrained weights.")
            self.model = SiglipVisionModel(
                get_config(SiglipVisionConfig, type(self), pretrained_model_name_or_path, use_pretrained, architecture)
            )

        self.architecture = get_architecture(pretrained_model_name_or_path, self.model)
        self._output_dim = self.model.config.hidden_size

        for p in self.model.parameters():
            p.requires_grad_(trainable)

    num_prefix_tokens = 0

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
