from typing import TypedDict

import torch


class EncoderOutputDict(TypedDict, total=False):
    encoder_output: torch.Tensor
    spatial_features: torch.Tensor  # [batch, channels, height, width]
    encoder_output_state: torch.Tensor  # only used by sequence and h3 encoders
    attentions: torch.Tensor  # only used by the vit legacy encoder
