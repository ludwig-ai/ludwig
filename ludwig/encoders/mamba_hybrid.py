"""Mamba-2 and Jamba-style hybrid sequence encoders (Phase 6.6.2).

``Mamba2Encoder``
    Successor to Mamba-1.  The key architectural differences:
      * multi-head parametrisation with a per-head scalar decay (SSD simplification —
        Dao & Gu, "State Space Duality", 2024);
      * wider inner expansion with group-wise output gating;
      * slightly cheaper per-step compute because the state update is scalar per head
        instead of the full rank-1 Mamba-1 update.
    Like ``MambaEncoder`` in this repo, this is a pure-PyTorch approximation that
    keeps the architectural pattern without needing the CUDA ``mamba_ssm`` kernel.

``JambaEncoder``
    Hybrid encoder that interleaves Mamba-style SSM blocks with attention blocks.
    Following the Jamba architecture (Lieber et al., 2024), every
    ``attention_every_k``-th layer is a TransformerEncoderLayer (attention + MLP) and
    the remaining layers are Mamba-2 SSM blocks.  Default is ``attention_every_k=4``
    to match the 1:3 attention:SSM ratio reported in the Jamba paper.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ludwig.api_annotations import DeveloperAPI
from ludwig.constants import AUDIO, SEQUENCE, TEXT, TIMESERIES
from ludwig.encoders.base import Encoder
from ludwig.encoders.registry import register_encoder, register_sequence_encoder
from ludwig.modules.embedding_modules import embedding_matrix_on_device
from ludwig.schema.encoders.mamba_hybrid import JambaEncoderConfig, Mamba2EncoderConfig
from ludwig.utils.torch_utils import initializer_registry


def _unmask_empty_sequences(mask: torch.Tensor | None) -> torch.Tensor | None:
    """Keeps all elements of sequences that only have padding, because attention to nothing is not a number.

    Returns a boolean mask whatever the type of ``mask``, so that it can be inverted with ``~``.
    """
    if mask is None:
        return None
    mask = mask.bool()
    return mask | ~mask.any(dim=1, keepdim=True)


def _reduce_sequence(x: torch.Tensor, reduce_output: str | None, mask: torch.Tensor | None) -> torch.Tensor:
    """Reduces the sequence dimension of ``[batch, sequence, hidden]`` over the elements that are not padding.

    Args:
        x: The hidden states.
        reduce_output: How to reduce them. ``None`` and ``"none"`` keep the sequence.
        mask: ``[batch, sequence]``, True for the elements that count. All of them do without a mask.
    """
    if reduce_output in (None, "none"):
        return x
    if mask is None:
        mask = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
    if reduce_output == "max":
        return x.masked_fill(~mask.unsqueeze(-1), torch.finfo(x.dtype).min).max(dim=1).values
    if reduce_output == "last":
        last_index = (mask * torch.arange(x.shape[1], device=x.device)).argmax(dim=1)
        return x[torch.arange(len(x), device=x.device), last_index]
    if reduce_output in ("mean", "sum"):
        total = (x * mask.unsqueeze(-1)).sum(dim=1)
        return total if reduce_output == "sum" else total / mask.sum(dim=1, keepdim=True)
    raise ValueError(
        f"Unknown reduce_output={reduce_output!r}. Valid options: None, 'none', 'mean', 'sum', 'max', 'last'."
    )


class _Mamba2Block(nn.Module):
    """Single Mamba-2 SSM block.

    Input: ``(batch, seq_len, d_model)``.
    Output: ``(batch, seq_len, d_model)``.

    Multi-head SSD approximation: split ``d_model`` into ``num_heads`` channels, give
    each head a learnable scalar decay, mix along the sequence with a depthwise 1D
    convolution, then gate + project back.

    The optional ``padding_mask`` is ``(batch, seq_len)`` and True for the elements to
    ignore, as in PyTorch's ``src_key_padding_mask``. They do not affect the other elements.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int = 8,
        d_conv: int = 4,
        expand_factor: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by num_heads={num_heads}")

        d_inner = d_model * expand_factor
        head_dim = d_inner // num_heads

        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(d_inner, d_inner, kernel_size=d_conv, padding=d_conv - 1, groups=d_inner, bias=True)
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

        # Per-head scalar decay, parametrised in log space for positivity.
        self.log_alpha = nn.Parameter(torch.empty(num_heads).uniform_(math.log(0.1), math.log(0.99)))
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.d_inner = d_inner

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        residual = x
        x = self.norm(x)

        xz = self.in_proj(x)  # (batch, seq_len, 2 * d_inner)
        x_path, gate = xz.chunk(2, dim=-1)  # each (batch, seq_len, d_inner)

        # Left padding must act like the zero prefix of the causal convolution.
        if padding_mask is not None:
            x_path = x_path.masked_fill(padding_mask.unsqueeze(-1), 0.0)

        # Local depthwise convolution (trim trailing padding to preserve causal length).
        batch, seq_len, _ = x_path.shape
        xt = x_path.transpose(1, 2)  # (batch, d_inner, seq_len)
        xt = self.conv1d(xt)[:, :, :seq_len]
        x_path = xt.transpose(1, 2)  # (batch, seq_len, d_inner)

        # Even with a zero input the convolution bias would seed the recurrent state.
        if padding_mask is not None:
            x_path = x_path.masked_fill(padding_mask.unsqueeze(-1), 0.0)

        # Per-head scalar decay mixing (SSD-style): y_t = alpha_h * y_{t-1} + x_t.
        x_path = x_path.view(batch, seq_len, self.num_heads, self.head_dim)
        # (1, num_heads, 1) — hoisted outside the loop; shape unchanged per step.
        alpha = torch.sigmoid(self.log_alpha).view(self.num_heads, 1)
        outputs = torch.empty_like(x_path)
        y = torch.zeros(batch, self.num_heads, self.head_dim, device=x.device, dtype=x.dtype)
        for t in range(seq_len):
            y = alpha * y + x_path[:, t]
            outputs[:, t] = y
        x_path = outputs.view(batch, seq_len, self.d_inner)

        # Gated SiLU output — shared across heads.
        x_path = F.silu(x_path) * gate

        out = self.out_proj(x_path)
        out = self.dropout(out)
        return out + residual


class _Mamba2Stack(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_layers: int,
        num_heads: int,
        d_conv: int,
        expand_factor: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            _Mamba2Block(d_model, num_heads=num_heads, d_conv=d_conv, expand_factor=expand_factor, dropout=dropout)
            for _ in range(n_layers)
        )

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, padding_mask=padding_mask)
        return x


@DeveloperAPI
@register_sequence_encoder("mamba2")
@register_encoder("mamba2", [AUDIO, SEQUENCE, TEXT, TIMESERIES])
class Mamba2Encoder(Encoder):
    """Mamba-2 SSM encoder (Dao & Gu, 2024).

    Multi-head selective SSM with per-head scalar decay.  Linear-time in sequence length like Mamba-1 but with a more
    expressive hidden state and slightly cheaper per-step compute thanks to the state-space duality (SSD)
    simplification.
    """

    def __init__(
        self,
        max_sequence_length: int = 256,
        should_embed: bool = True,
        vocab=None,
        embedding_size: int = 256,
        representation: str = "dense",
        embeddings_trainable: bool = True,
        pretrained_embeddings: str | None = None,
        embeddings_on_cpu: bool = False,
        d_model: int = 256,
        n_layers: int = 4,
        num_heads: int = 8,
        d_conv: int = 4,
        expand_factor: int = 2,
        dropout: float = 0.1,
        output_size: int = 256,
        reduce_output: str = "mean",
        encoder_config=None,
        **kwargs,
    ) -> None:
        super().__init__()
        self.config = encoder_config
        self.should_embed = should_embed
        self.reduce_output = reduce_output
        self.max_sequence_length = max_sequence_length

        if should_embed:
            # The size of a sparse representation is that of the vocabulary.
            self.embedding, embedding_size = embedding_matrix_on_device(
                vocab,
                embedding_size,
                representation=representation,
                embeddings_trainable=embeddings_trainable,
                pretrained_embeddings=pretrained_embeddings,
                force_embedding_size=True,
                embeddings_on_cpu=embeddings_on_cpu,
            )
        else:
            # The elements of the sequence are vectors, or numbers in a time series.
            self.embedding = None
        self.embed_proj = nn.Linear(embedding_size, d_model) if embedding_size != d_model else nn.Identity()

        self.stack = _Mamba2Stack(d_model, n_layers, num_heads, d_conv, expand_factor, dropout)
        self.final_norm = nn.LayerNorm(d_model)
        self.output_proj = nn.Linear(d_model, output_size)

        self._output_size = output_size

    @property
    def input_dtype(self):
        return torch.int32 if self.should_embed else torch.float32

    @property
    def output_shape(self) -> torch.Size:
        if self.reduce_output in (None, "none"):
            return torch.Size([self.max_sequence_length, self._output_size])
        return torch.Size([self._output_size])

    def forward(self, inputs: torch.Tensor, mask=None) -> dict[str, torch.Tensor]:
        if self.should_embed:
            x = self.embedding(inputs.long())
        else:
            x = inputs if inputs.dim() == 3 else inputs.unsqueeze(-1)
        x = self.embed_proj(x)
        mask = _unmask_empty_sequences(mask)
        x = self.stack(x, padding_mask=None if mask is None else ~mask)
        x = self.final_norm(x)
        x = _reduce_sequence(x, self.reduce_output, mask)
        x = self.output_proj(x)
        return {"encoder_output": x}

    @staticmethod
    def get_schema_cls():
        return Mamba2EncoderConfig


@DeveloperAPI
@register_sequence_encoder("jamba")
@register_encoder("jamba", [AUDIO, SEQUENCE, TEXT, TIMESERIES])
class JambaEncoder(Encoder):
    """Jamba-style hybrid encoder (Lieber et al., 2024).

    Interleaves Mamba-2 SSM blocks with TransformerEncoderLayer attention blocks.
    Every ``attention_every_k``-th layer is an attention block; the rest are SSM
    blocks.  With ``attention_every_k=4`` (default) and ``n_layers=8`` the pattern is
    ``[S S S A S S S A]`` — 1:3 attention:SSM as reported in the Jamba paper.

    The attention block is a standard pre-norm Transformer encoder layer so the
    hybrid drops straight in as a Ludwig sequence encoder; the SSM block is the same
    ``_Mamba2Block`` used above.
    """

    def __init__(
        self,
        max_sequence_length: int = 256,
        should_embed: bool = True,
        vocab=None,
        embedding_size: int = 256,
        representation: str = "dense",
        embeddings_trainable: bool = True,
        pretrained_embeddings: str | None = None,
        embeddings_on_cpu: bool = False,
        d_model: int = 256,
        n_layers: int = 8,
        attention_every_k: int = 4,
        num_heads: int = 8,
        ffn_size: int = 1024,
        d_conv: int = 4,
        expand_factor: int = 2,
        dropout: float = 0.1,
        output_size: int = 256,
        reduce_output: str = "mean",
        encoder_config=None,
        **kwargs,
    ) -> None:
        super().__init__()
        self.config = encoder_config
        self.should_embed = should_embed
        self.reduce_output = reduce_output
        self.max_sequence_length = max_sequence_length

        if should_embed:
            # The size of a sparse representation is that of the vocabulary.
            self.embedding, embedding_size = embedding_matrix_on_device(
                vocab,
                embedding_size,
                representation=representation,
                embeddings_trainable=embeddings_trainable,
                pretrained_embeddings=pretrained_embeddings,
                force_embedding_size=True,
                embeddings_on_cpu=embeddings_on_cpu,
            )
        else:
            # The elements of the sequence are vectors, or numbers in a time series.
            self.embedding = None
        self.embed_proj = nn.Linear(embedding_size, d_model) if embedding_size != d_model else nn.Identity()

        layers: list[nn.Module] = []
        for i in range(n_layers):
            if (i + 1) % attention_every_k == 0:
                layers.append(
                    nn.TransformerEncoderLayer(
                        d_model=d_model,
                        nhead=num_heads,
                        dim_feedforward=ffn_size,
                        dropout=dropout,
                        batch_first=True,
                        norm_first=True,
                    )
                )
            else:
                layers.append(
                    _Mamba2Block(
                        d_model, num_heads=num_heads, d_conv=d_conv, expand_factor=expand_factor, dropout=dropout
                    )
                )
        self.layers = nn.ModuleList(layers)
        self.final_norm = nn.LayerNorm(d_model)
        self.output_proj = nn.Linear(d_model, output_size)

        self._output_size = output_size

    @property
    def input_dtype(self):
        return torch.int32 if self.should_embed else torch.float32

    @property
    def output_shape(self) -> torch.Size:
        if self.reduce_output in (None, "none"):
            return torch.Size([self.max_sequence_length, self._output_size])
        return torch.Size([self._output_size])

    def forward(self, inputs: torch.Tensor, mask=None) -> dict[str, torch.Tensor]:
        if self.should_embed:
            x = self.embedding(inputs.long())
        else:
            x = inputs if inputs.dim() == 3 else inputs.unsqueeze(-1)
        x = self.embed_proj(x)
        mask = _unmask_empty_sequences(mask)
        # PyTorch's mask is the opposite of Ludwig's: it is True for the elements to ignore.
        padding_mask = None if mask is None else ~mask
        for layer in self.layers:
            if isinstance(layer, nn.TransformerEncoderLayer):
                x = layer(x, src_key_padding_mask=padding_mask)
            else:
                x = layer(x, padding_mask=padding_mask)
        x = self.final_norm(x)
        x = _reduce_sequence(x, self.reduce_output, mask)
        x = self.output_proj(x)
        return {"encoder_output": x}

    @staticmethod
    def get_schema_cls():
        return JambaEncoderConfig


# Silence unused-import warning — initializer_registry is imported so subclasses can use
# Ludwig's standard weight init if ever extended.
_ = initializer_registry
