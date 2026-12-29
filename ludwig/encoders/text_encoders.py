#! /usr/bin/env python
# Copyright (c) 2023 Predibase, Inc., 2019 Uber Technologies, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
import inspect
import logging
from collections.abc import Callable
from typing import Any, TYPE_CHECKING, TypeVar

import numpy as np
import torch
from torch import nn
from transformers import AutoConfig

from ludwig.api_annotations import DeveloperAPI
from ludwig.constants import ENCODER_OUTPUT, TEXT
from ludwig.encoders.base import Encoder
from ludwig.encoders.pretrained_utils import get_architecture, is_in_checkpoint, load_config_or_default
from ludwig.encoders.registry import register_encoder
from ludwig.encoders.types import EncoderOutputDict
from ludwig.modules.reduction_modules import SequenceReducer
from ludwig.schema.encoders.base import BaseEncoderConfig
from ludwig.schema.encoders.sequence_encoders import SequenceEncoderConfig
from ludwig.schema.encoders.text_encoders import (
    ALBERTConfig,
    AutoTransformerConfig,
    BERTConfig,
    CamemBERTConfig,
    DebertaV2Config,
    DistilBERTConfig,
    ELECTRAConfig,
    GPT2Config,
    GPTConfig,
    LLMEncoderConfig,
    LongformerConfig,
    ModernBERTConfig,
    MT5Config,
    RoBERTaConfig,
    T5Config,
    TfIdfEncoderConfig,
    XLMConfig,
    XLMRoBERTaConfig,
    XLNetConfig,
)
from ludwig.schema.llms.peft import adapter_registry, BaseAdapterConfig
from ludwig.utils.data_utils import clear_data_cache
from ludwig.utils.hf_utils import load_pretrained_hf_model_with_hub_fallback
from ludwig.utils.llm_utils import get_context_len, initialize_adapter, load_pretrained_from_config
from ludwig.utils.tokenizers import HFTokenizer
from ludwig.utils.torch_utils import FreezeModule

if TYPE_CHECKING:
    from transformers import PretrainedConfig, PreTrainedModel

    from ludwig.schema.encoders.text_encoders import HFEncoderConfig

logger = logging.getLogger(__name__)


def _get_text_mask(mask: torch.Tensor | None, num_first: int = 1, num_last: int = 1) -> torch.Tensor | None:
    """Returns the mask of the hidden states without special tokens, ``hidden[:, num_first:-num_last]``.

    That slice only removes the last special token of the texts that fill the whole sequence. In the others it removes
    padding, and the special token is before that, so the mask has to exclude it.

    Args:
        mask: [batch, sequence], not zero for the tokens and zero for the padding, on either side.
        num_first: Number of special tokens before the text.
        num_last: Number of special tokens after the text, at least 1.

    Returns:
        Boolean mask [batch, sequence - num_first - num_last]. Texts without other tokens keep the special ones. None
        without a mask.

    Example:
        >>> _get_text_mask(torch.tensor([[1, 1, 1, 1, 0], [1, 1, 0, 0, 0]]))
        tensor([[ True,  True, False],
                [ True, False, False]])
    """
    if mask is None:
        return None
    mask = mask.bool()
    position = mask.cumsum(dim=1)
    is_text = mask & (position > num_first) & (position <= mask.sum(dim=1, keepdim=True) - num_last)
    text_mask = torch.where(is_text.any(dim=1, keepdim=True), is_text, mask)
    return text_mask[:, num_first:-num_last]


def _get_pooled_output(transformer_outputs) -> torch.Tensor:
    """Returns a vector for each text: the output of the pooling layer or, for models without one, such as DeBERTa, the
    last hidden state of the first token, which is `[CLS]` in models of the BERT family."""
    pooled_output = transformer_outputs.get("pooler_output")
    return transformer_outputs["last_hidden_state"][:, 0] if pooled_output is None else pooled_output


class HFTextEncoder(Encoder):
    def _init_config(self, transformer, schema_keys: list[str], encoder_config: SequenceEncoderConfig):
        """Creates a config object for the encoder using the transformer model and the passed-in encoder config.

        The transformer's config is only known after it is instantiated, so we must update the
        encoder config with the values from the transformer config.

        Args:
            transformer: The transformer model.
            schema_keys: The keys in the encoder config schema. We only want to update the encoder config
                with the values from the transformer config that are in the schema.
            encoder_config: The existing encoder config containing defaults and user-specified values.
                If the values in this config differ from the transformer's config, the transformer's config
                values will override this config's values.
        Returns:
            A new encoder config object with the updated values from the transformer config.
        """
        transformer_config = transformer.config.to_dict()
        final_hf_config_params = {k: v for k, v in transformer_config.items() if k in schema_keys}
        encoder_config_dict = encoder_config.to_dict()
        encoder_config_dict.update(final_hf_config_params)
        if encoder_config.use_pretrained:
            encoder_config_dict["architecture"] = get_architecture(
                encoder_config.pretrained_model_name_or_path, transformer
            )
        return self.get_schema_cls().from_dict(encoder_config_dict)

    def _init_transformer_from_scratch(
        self,
        hf_model_cls: type,
        hf_config_cls: type,
        hf_config_params: dict[str, Any],
        vocab_size: int,
        encoder_config: SequenceEncoderConfig | None,
    ):
        """Initializes the transformer model from scratch. This is in contrast to loading a pre-trained model.

        Args:
            hf_model_cls: The HuggingFace model class.
            hf_config_cls: The HuggingFace config class.
            hf_config_params: The HuggingFace config parameters exposed through the Ludwig schema.
            vocab_size: The vocab size of the dataset. Because we are training from scratch, we can resize the
                token embeddings table freely.
            encoder_config: The config of the encoder, which has the architecture if the model was trained before.
        Returns:
            The transformer model.
        """
        config = hf_config_cls(**hf_config_params)
        # Only the weights are loaded later if the model is a pretrained one. All other models are defined by the
        # parameters of the encoder.
        if getattr(encoder_config, "use_pretrained", False):
            model_name = encoder_config.pretrained_model_name_or_path
            architecture = encoder_config.architecture
            if architecture and architecture["model_name"] == model_name:
                # The size of the vocabulary is part of the architecture.
                return hf_model_cls(hf_config_cls.from_dict(architecture["config"]))

            # Some encoders do not have parameters for the size of the model.
            size_name = hf_config_cls.attribute_map.get("hidden_size", "hidden_size")
            has_size = size_name in hf_config_params
            # Ludwig 0.17.1 to 0.18.2 saved the defaults of DeBERTa instead of the size of the pretrained model.
            if hf_config_cls.model_type == "deberta-v2" or (not has_size and model_name != self.DEFAULT_MODEL_NAME):
                pretrained_config = load_config_or_default(hf_config_cls, model_name, config)
                if pretrained_config is not config:
                    # The vocabulary of the model can be larger than the one of its tokenizer.
                    return hf_model_cls(pretrained_config)
        transformer = hf_model_cls(config)
        self._maybe_resize_token_embeddings(transformer, vocab_size)
        return transformer

    def _maybe_resize_token_embeddings(self, transformer, vocab_size: int) -> None:
        """Resizes the token embeddings if the vocab size is different from the transformer's vocab size.

        This should only happen if we are instantiating a model from scratch (i.e. not loading from a pretrained model
        or checkpoint). Pretrained models update the vocab size stored in the config. This means if we are loading a
        pretrained model from a checkpoint, the config vocab size should match the model's vocab size.

        It is important that pretrained models update the vocab size stored in the config because sometimes the
        pretrained models will have an embeddings table that is a different size than the vocab size. Examples:

        CamemBERT:  https://github.com/huggingface/tokenizers/issues/900#issue-1122256698
        T5:         https://github.com/huggingface/transformers/issues/4875#issue-635471552

        Args:
            transformer: The transformer model.
            vocab_size: The vocab size of the dataset.
        """
        if vocab_size != transformer.config.vocab_size:
            transformer.resize_token_embeddings(vocab_size)

    def _wrap_transformer(
        self, transformer: nn.Module, adapter: BaseAdapterConfig | dict | None, trainable: bool
    ) -> nn.Module:
        if adapter is not None:
            from peft import get_peft_model

            if isinstance(adapter, dict):
                adapter_cls = adapter_registry[adapter["type"]]
                adapter = adapter_cls.model_validate(adapter)
            peft_config = adapter.to_config()
            transformer = get_peft_model(transformer, peft_config)

            logger.info("==================================================")
            logger.info("Trainable Parameter Summary For Fine-Tuning:")
            transformer.print_trainable_parameters()
            logger.info("==================================================")
        return FreezeModule(transformer, frozen=not trainable)

    def get_embedding_layer(self) -> nn.Module:
        return next(self.transformer.module.children())


HFModelT = TypeVar("HFModelT", bound="PreTrainedModel")
HFConfigT = TypeVar("HFConfigT", bound="PretrainedConfig")
ConfigT = TypeVar("ConfigT", bound="HFEncoderConfig")


class HFTextEncoderImpl(HFTextEncoder):
    def __init__(
        self,
        model_cls: type[HFModelT],
        config_cls: type[HFConfigT],
        schema_cls: type[ConfigT],
        max_sequence_length: int,
        use_pretrained: bool,
        pretrained_model_name_or_path: str,
        saved_weights_in_checkpoint: bool,
        reduce_output: str,
        trainable: bool,
        adapter: BaseAdapterConfig | None,
        pretrained_kwargs: dict,
        encoder_config: ConfigT | None,
        **kwargs,
    ):
        super().__init__()

        vocab_size = kwargs["vocab_size"]
        hf_config_params = {k: v for k, v in kwargs.items() if k in schema_cls.get_hf_config_param_names()}
        if use_pretrained and not is_in_checkpoint(
            saved_weights_in_checkpoint, pretrained_model_name_or_path, getattr(encoder_config, "architecture", None)
        ):
            pretrained_kwargs = pretrained_kwargs or {}
            transformer, _ = load_pretrained_hf_model_with_hub_fallback(
                model_cls, pretrained_model_name_or_path, **pretrained_kwargs
            )
        else:
            transformer = self._init_transformer_from_scratch(
                model_cls, config_cls, hf_config_params, vocab_size, encoder_config
            )

        if encoder_config is not None:
            self.config = self._init_config(transformer, hf_config_params.keys(), encoder_config)
        else:
            self.config = None

        self.reduce_output = reduce_output
        if not self.reduce_output == "cls_pooled":
            self.reduce_sequence = SequenceReducer(
                reduce_mode=reduce_output, encoding_size=transformer.config.hidden_size
            )
        self.transformer = self._wrap_transformer(transformer, adapter, trainable)
        self.max_sequence_length = max_sequence_length

    def forward(self, inputs: torch.Tensor, mask: torch.Tensor | None = None) -> EncoderOutputDict:
        if mask is not None:
            mask = mask.to(torch.int32)
        transformer_outputs = self.transformer.module(
            input_ids=inputs,
            attention_mask=mask,
            token_type_ids=torch.zeros_like(inputs),
        )
        if self.reduce_output == "cls_pooled":
            hidden = _get_pooled_output(transformer_outputs)
        else:
            hidden = transformer_outputs["last_hidden_state"][:, 1:-1, :]  # bos + [sent] + sep
            hidden = self.reduce_sequence(hidden, mask=_get_text_mask(mask))
        return {ENCODER_OUTPUT: hidden}

    @property
    def input_shape(self) -> torch.Size:
        return torch.Size([self.max_sequence_length])

    @property
    def output_shape(self) -> torch.Size:
        if self.reduce_output is None:
            return torch.Size([self.max_sequence_length - 2, self.transformer.module.config.hidden_size])
        if self.reduce_output == "concat":
            return torch.Size(
                [
                    (self.max_sequence_length - 2) * self.transformer.module.config.hidden_size,
                ]
            )
        elif self.reduce_output == "concat":
            # add the -2 to account of start and end tokens.
            return torch.Size([self.transformer.module.config.hidden_size * (self.max_sequence_length - 2)])
        return torch.Size([self.transformer.module.config.hidden_size])

    @property
    def input_dtype(self) -> torch.dtype:
        return torch.int32


@DeveloperAPI
@register_encoder("albert", TEXT)
class ALBERTEncoder(HFTextEncoder):
    """ALBERT encoder (Lan et al., ICLR 2020).

    A Lite BERT architecture that uses parameter-sharing across layers and factorized embedding
    parameterization to drastically reduce model size while maintaining competitive performance.

    Use when: you need a smaller, faster model with comparable quality to BERT. Good for
    resource-constrained environments.

    Alternatives: DistilBERT (different compression approach), BERT (full-size baseline),
    AutoTransformer (flexible, any HF model).

    Default model: ``albert-base-v2``
    """

    DEFAULT_MODEL_NAME = "albert-base-v2"

    def __init__(
        self,
        max_sequence_length,
        use_pretrained: bool = True,
        pretrained_model_name_or_path: str = DEFAULT_MODEL_NAME,
        saved_weights_in_checkpoint: bool = False,
        trainable: bool = False,
        adapter: BaseAdapterConfig | None = None,
        reduce_output: str = "cls_pooled",
        vocab_size: int = 30000,
        embedding_size: int = 128,
        hidden_size: int = 4096,
        num_hidden_layers: int = 12,
        num_hidden_groups: int = 1,
        num_attention_heads: int = 64,
        intermediate_size: int = 16384,
        inner_group_num: int = 1,
        hidden_act: str = "gelu_new",
        hidden_dropout_prob: float = 0,
        attention_probs_dropout_prob: float = 0,
        max_position_embeddings: int = 512,
        type_vocab_size: int = 2,
        initializer_range: float = 0.02,
        layer_norm_eps: float = 1e-12,
        classifier_dropout_prob: float = 0.1,
        position_embedding_type: str = "absolute",
        pad_token_id: int = 0,
        bos_token_id: int = 2,
        eos_token_id: int = 3,
        pretrained_kwargs: dict | None = None,
        encoder_config=None,
        **kwargs,
    ):
        super().__init__()

        from transformers import AlbertConfig, AlbertModel

        hf_config_params = {
            "vocab_size": vocab_size,
            "embedding_size": embedding_size,
            "hidden_size": hidden_size,
            "num_hidden_layers": num_hidden_layers,
            "num_hidden_groups": num_hidden_groups,
            "num_attention_heads": num_attention_heads,
            "intermediate_size": intermediate_size,
            "inner_group_num": inner_group_num,
            "hidden_act": hidden_act,
            "hidden_dropout_prob": hidden_dropout_prob,
            "attention_probs_dropout_prob": attention_probs_dropout_prob,
            "max_position_embeddings": max_position_embeddings,
            "type_vocab_size": type_vocab_size,
            "initializer_range": initializer_range,
            "layer_norm_eps": layer_norm_eps,
            "classifier_dropout_prob": classifier_dropout_prob,
            "position_embedding_type": position_embedding_type,
            "pad_token_id": pad_token_id,
            "bos_token_id": bos_token_id,
            "eos_token_id": eos_token_id,
        }

        if use_pretrained and not is_in_checkpoint(
            saved_weights_in_checkpoint, pretrained_model_name_or_path, getattr(encoder_config, "architecture", None)
        ):
            pretrained_kwargs = pretrained_kwargs or {}
            transformer, _ = load_pretrained_hf_model_with_hub_fallback(
                AlbertModel, pretrained_model_name_or_path, **pretrained_kwargs
            )
        else:
            transformer = self._init_transformer_from_scratch(
                AlbertModel, AlbertConfig, hf_config_params, vocab_size, encoder_config
            )

        if encoder_config is not None:
            self.config = self._init_config(transformer, hf_config_params.keys(), encoder_config)
        else:
            self.config = None

        self.reduce_output = reduce_output
        if not self.reduce_output == "cls_pooled":
            self.reduce_sequence = SequenceReducer(
                reduce_mode=reduce_output, encoding_size=transformer.config.hidden_size
            )
        self.transformer = self._wrap_transformer(transformer, adapter, trainable)
        self.max_sequence_length = max_sequence_length

    def forward(self, inputs: torch.Tensor, mask: torch.Tensor | None = None) -> EncoderOutputDict:
        if mask is not None:
            mask = mask.to(torch.int32)
        transformer_outputs = self.transformer.module(
            input_ids=inputs,
            attention_mask=mask,
            token_type_ids=torch.zeros_like(inputs),
        )
        if self.reduce_output == "cls_pooled":
            hidden = transformer_outputs[1]
        else:
            hidden = transformer_outputs[0][:, 1:-1, :]
            hidden = self.reduce_sequence(hidden, mask=_get_text_mask(mask))

        return {ENCODER_OUTPUT: hidden}

    @staticmethod
    def get_schema_cls() -> type[BaseEncoderConfig]:
        return ALBERTConfig

    @property
    def input_shape(self) -> torch.Size:
        return torch.Size([self.max_sequence_length])

    @property
    def output_shape(self) -> torch.Size:
        if self.reduce_output is None:
            # Subtract 2 to remove CLS and PAD tokens added by BERT tokenizer.
            return torch.Size(
                [
                    self.max_sequence_length - 2,
                    self.transformer.module.config.hidden_size,
                ]
            )
        elif self.reduce_output == "concat":
            # add the -2 to account of start and end tokens.
            return torch.Size([self.transformer.module.config.hidden_size * (self.max_sequence_length - 2)])
        return torch.Size([self.transformer.module.config.hidden_size])

    @property
    def input_dtype(self) -> torch.dtype:
        return torch.int32


@DeveloperAPI
@register_encoder("mt5", TEXT)
class MT5Encoder(HFTextEncoder):
    """MT5 encoder (Xue et al., NAACL 2021).

    Multilingual variant of T5 pre-trained on the mC4 corpus covering 101 languages.
    Uses the encoder portion of the T5 architecture with relative position embeddings.

    Use when: multilingual text understanding tasks. Supports 101 languages out of the box.

    Alternatives: XLM-RoBERTa (multilingual, BERT-style), T5 (English only, same architecture),
    AutoTransformer (flexible, any HF model).

    Default model: ``google/mt5-base``
    """

    DEFAULT_MODEL_NAME = "google/mt5-base"

    def __init__(
        self,
        max_sequence_length: int,
        use_pretrained: bool = True,
        pretrained_model_name_or_path: str = DEFAULT_MODEL_NAME,
        saved_weights_in_checkpoint: bool = False,
        trainable: bool = False,
        adapter: BaseAdapterConfig | None = None,
        reduce_output: str = "sum",
        vocab_size: int = 250112,
        d_model: int = 512,
        d_kv: int = 64,
        d_ff: int = 1024,
        num_layers: int = 8,
        num_decoder_layers: int | None = None,
        num_heads: int = 6,
        relative_attention_num_buckets: int = 32,
        dropout_rate: float = 0.1,
        layer_norm_epsilon: float = 1e-06,
        initializer_factor: float = 1.0,
        feed_forward_proj: str = "gated-gelu",
        is_encoder_decoder: bool = True,
        use_cache: bool = True,
        tokenizer_class: str = "T5Tokenizer",
        tie_word_embeddings: bool = False,
        pad_token_id: int = 0,
        eos_token_id: int = 1,
        decoder_start_token_id: int = 0,
        pretrained_kwargs: dict | None = None,
        encoder_config=None,
        **kwargs,
    ):
        super().__init__()

        from transformers import MT5Config, MT5EncoderModel

        hf_config_params = {
            "vocab_size": vocab_size,
            "d_model": d_model,
            "d_kv": d_kv,
            "d_ff": d_ff,
            "num_layers": num_layers,
            "num_decoder_layers": num_decoder_layers,
            "num_heads": num_heads,
            "relative_attention_num_buckets": relative_attention_num_buckets,
            "dropout_rate": dropout_rate,
            "layer_norm_epsilon": layer_norm_epsilon,
            "initializer_factor": float(initializer_factor),
            "feed_forward_proj": feed_forward_proj,
            "is_encoder_decoder": is_encoder_decoder,
            "use_cache": use_cache,
            "tokenizer_class": tokenizer_class,
            "tie_word_embeddings": tie_word_embeddings,
            "pad_token_id": pad_token_id,
            "eos_token_id": eos_token_id,
            "decoder_start_token_id": decoder_start_token_id,
        }

        if use_pretrained and not is_in_checkpoint(
            saved_weights_in_checkpoint, pretrained_model_name_or_path, getattr(encoder_config, "architecture", None)
        ):
            pretrained_kwargs = pretrained_kwargs or {}
            transformer, _ = load_pretrained_hf_model_with_hub_fallback(
                MT5EncoderModel, pretrained_model_name_or_path, **pretrained_kwargs
            )
        else:
            transformer = self._init_transformer_from_scratch(
                MT5EncoderModel, MT5Config, hf_config_params, vocab_size, encoder_config
            )

        if encoder_config is not None:
            self.config = self._init_config(transformer, hf_config_params.keys(), encoder_config)
        else:
            self.config = None

        self.reduce_output = reduce_output
        self.reduce_sequence = SequenceReducer(reduce_mode=reduce_output, encoding_size=transformer.config.hidden_size)
        self.transformer = self._wrap_transformer(transformer, adapter, trainable)
        self.max_sequence_length = max_sequence_length

    def forward(self, inputs: torch.Tensor, mask: torch.Tensor | None = None) -> EncoderOutputDict:
        if mask is not None:
            mask = mask.to(torch.int32)
        transformer_outputs = self.transformer.module(
            input_ids=inputs,
            attention_mask=mask,
        )
        hidden = transformer_outputs[0][:, 1:-1, :]
        hidden = self.reduce_sequence(hidden, mask=_get_text_mask(mask))
        return {ENCODER_OUTPUT: hidden}

    @staticmethod
    def get_schema_cls() -> type[BaseEncoderConfig]:
        return MT5Config

    @property
    def input_shape(self) -> torch.Size:
        return torch.Size([self.max_sequence_length])

    @property
    def output_shape(self) -> torch.Size:
        if self.reduce_output is None:
            # Subtract 2 to remove CLS and PAD tokens added by MT5 tokenizer.
            return torch.Size(
                [
                    self.max_sequence_length - 2,
                    self.transformer.module.config.hidden_size,
                ]
            )
        elif self.reduce_output == "concat":
            # add the -2 to account of start and end tokens.
            return torch.Size([self.transformer.module.config.hidden_size * (self.max_sequence_length - 2)])
        return torch.Size([self.transformer.module.config.hidden_size])

    @property
    def input_dtype(self) -> torch.dtype:
        return torch.int32


@DeveloperAPI
@register_encoder("xlmroberta", TEXT)
class XLMRoBERTaEncoder(HFTextEncoder):
    """XLM-RoBERTa encoder (Conneau et al., ACL 2020).

    Cross-lingual language model pre-trained on 2.5TB of filtered CommonCrawl data in 100
    languages using masked language modeling. Based on the RoBERTa architecture.

    Use when: cross-lingual transfer learning or multilingual text classification. Strong
    zero-shot cross-lingual performance.

    Alternatives: mT5 (multilingual seq2seq), CamemBERT (French-specific), BERT (English only),
    AutoTransformer (flexible, any HF model).

    Default model: ``xlm-roberta-base``
    """

    DEFAULT_MODEL_NAME = "xlm-roberta-base"

    def __init__(
        self,
        max_sequence_length: int,
        use_pretrained: bool = True,
        pretrained_model_name_or_path: str = DEFAULT_MODEL_NAME,
        saved_weights_in_checkpoint: bool = False,
        reduce_output: str = "cls_pooled",
        trainable: bool = False,
        adapter: BaseAdapterConfig | None = None,
        vocab_size: int | None = None,
        pad_token_id: int = 1,
        bos_token_id: int = 0,
        eos_token_id: int = 2,
        max_position_embeddings: int = 514,
        type_vocab_size: int = 1,
        add_pooling_layer: bool = True,
        pretrained_kwargs: dict | None = None,
        encoder_config=None,
        **kwargs,
    ):
        super().__init__()

        from transformers import XLMRobertaConfig, XLMRobertaModel

        hf_config_params = {
            "pad_token_id": pad_token_id,
            "bos_token_id": bos_token_id,
            "eos_token_id": eos_token_id,
            "max_position_embeddings": max_position_embeddings,
            "type_vocab_size": type_vocab_size,
        }

        if use_pretrained and not is_in_checkpoint(
            saved_weights_in_checkpoint, pretrained_model_name_or_path, getattr(encoder_config, "architecture", None)
        ):
            pretrained_kwargs = pretrained_kwargs or {}
            transformer, _ = load_pretrained_hf_model_with_hub_fallback(
                XLMRobertaModel, pretrained_model_name_or_path, **pretrained_kwargs
            )
        else:
            transformer = self._init_transformer_from_scratch(
                XLMRobertaModel, XLMRobertaConfig, hf_config_params, vocab_size, encoder_config
            )

        if encoder_config is not None:
            self.config = self._init_config(transformer, hf_config_params.keys(), encoder_config)
        else:
            self.config = None

        self.reduce_output = reduce_output
        if not self.reduce_output == "cls_pooled":
            self.reduce_sequence = SequenceReducer(
                reduce_mode=reduce_output, encoding_size=transformer.config.hidden_size
            )
        self.transformer = self._wrap_transformer(transformer, adapter, trainable)
        self.max_sequence_length = max_sequence_length

    def forward(self, inputs: torch.Tensor, mask: torch.Tensor | None = None) -> EncoderOutputDict:
        if mask is not None:
            mask = mask.to(torch.int32)
        transformer_outputs = self.transformer.module(
            input_ids=inputs,
            attention_mask=mask,
            token_type_ids=torch.zeros_like(inputs),
        )
        if self.reduce_output == "cls_pooled":
            hidden = transformer_outputs[1]
        else:
            hidden = transformer_outputs[0][:, 1:-1, :]
            hidden = self.reduce_sequence(hidden, mask=_get_text_mask(mask))

        return {ENCODER_OUTPUT: hidden}

    @staticmethod
    def get_schema_cls() -> type[BaseEncoderConfig]:
        return XLMRoBERTaConfig

    @property
    def input_shape(self) -> torch.Size:
        return torch.Size([self.max_sequence_length])

    @property
    def output_shape(self) -> torch.Size:
        if self.reduce_output is None:
            # Subtract 2 to remove CLS and PAD tokens added by XLMRoberta tokenizer.
            return torch.Size(
                [
                    self.max_sequence_length - 2,
                    self.transformer.module.config.hidden_size,
                ]
            )
        elif self.reduce_output == "concat":
            # add the -2 to account of start and end tokens.
            return torch.Size([self.transformer.module.config.hidden_size * (self.max_sequence_length - 2)])
        return torch.Size([self.transformer.module.config.hidden_size])

    @property
    def input_dtype(self) -> torch.dtype:
        return torch.int32


@DeveloperAPI
@register_encoder("bert", TEXT)
class BERTEncoder(HFTextEncoder):
    """BERT encoder (Devlin et al., NAACL 2019).

    Bidirectional transformer pre-trained on masked language modeling and next sentence
    prediction. Produces contextual word embeddings.

    Use when: general NLU tasks (classification, NER, QA). Good default for English text
    up to 512 tokens. For longer text, consider Longformer.

    Alternatives: DistilBERT (6x faster, 97% of BERT quality), RoBERTa (better pretraining),
    DeBERTa (SOTA on many benchmarks), AutoTransformer (flexible, any HF model).

    Default model: ``bert-base-uncased``
    """

    DEFAULT_MODEL_NAME = "bert-base-uncased"

    def __init__(
        self,
        max_sequence_length: int,
        use_pretrained: bool = True,
        pretrained_model_name_or_path: str = DEFAULT_MODEL_NAME,
        saved_weights_in_checkpoint: bool = False,
        trainable: bool = False,
        adapter: BaseAdapterConfig | None = None,
        reduce_output: str = "cls_pooled",
        vocab_size: int = 30522,
        hidden_size: int = 768,
        num_hidden_layers: int = 12,
        num_attention_heads: int = 12,
        intermediate_size: int = 3072,
        hidden_act: str | Callable = "gelu",
        hidden_dropout_prob: float = 0.1,
        attention_probs_dropout_prob: float = 0.1,
        max_position_embeddings: int = 512,
        type_vocab_size: int = 2,
        initializer_range: float = 0.02,
        layer_norm_eps: float = 1e-12,
        pad_token_id: int = 0,
        gradient_checkpointing: bool = False,
        position_embedding_type: str = "absolute",
        classifier_dropout: float | None = None,
        pretrained_kwargs: dict | None = None,
        encoder_config=None,
        **kwargs,
    ):
        super().__init__()

        from transformers import BertConfig, BertModel

        hf_config_params = {
            "vocab_size": vocab_size,
            "hidden_size": hidden_size,
            "num_hidden_layers": num_hidden_layers,
            "num_attention_heads": num_attention_heads,
            "intermediate_size": intermediate_size,
            "hidden_act": hidden_act,
            "hidden_dropout_prob": hidden_dropout_prob,
            "attention_probs_dropout_prob": attention_probs_dropout_prob,
            "max_position_embeddings": max_position_embeddings,
            "type_vocab_size": type_vocab_size,
            "initializer_range": initializer_range,
            "layer_norm_eps": layer_norm_eps,
            "pad_token_id": pad_token_id,
            "gradient_checkpointing": gradient_checkpointing,
            "position_embedding_type": position_embedding_type,
            "classifier_dropout": classifier_dropout,
        }

        if use_pretrained and not is_in_checkpoint(
            saved_weights_in_checkpoint, pretrained_model_name_or_path, getattr(encoder_config, "architecture", None)
        ):
            pretrained_kwargs = pretrained_kwargs or {}
            transformer, _ = load_pretrained_hf_model_with_hub_fallback(
                BertModel, pretrained_model_name_or_path, **pretrained_kwargs
            )
        else:
            transformer = self._init_transformer_from_scratch(
                BertModel, BertConfig, hf_config_params, vocab_size, encoder_config
            )

        if encoder_config is not None:
            self.config = self._init_config(transformer, hf_config_params.keys(), encoder_config)
        else:
            self.config = None

        self.reduce_output = reduce_output
        if not self.reduce_output == "cls_pooled":
            self.reduce_sequence = SequenceReducer(
                reduce_mode=reduce_output, encoding_size=transformer.config.hidden_size
            )

        self.transformer = self._wrap_transformer(transformer, adapter, trainable)

        self.max_sequence_length = max_sequence_length

    def forward(self, inputs: torch.Tensor, mask: torch.Tensor | None = None) -> EncoderOutputDict:
        if mask is not None:
            mask = mask.to(torch.int32)
        transformer_outputs = self.transformer.module(
            input_ids=inputs,
            attention_mask=mask,
            token_type_ids=torch.zeros_like(inputs),
        )
        if self.reduce_output == "cls_pooled":
            hidden = transformer_outputs[1]
        else:
            hidden = transformer_outputs[0][:, 1:-1, :]
            hidden = self.reduce_sequence(hidden, mask=_get_text_mask(mask))

        return {ENCODER_OUTPUT: hidden}

    @staticmethod
    def get_schema_cls() -> type[BaseEncoderConfig]:
        return BERTConfig

    @property
    def input_shape(self) -> torch.Size:
        return torch.Size([self.max_sequence_length])

    # TODO(shreya): Confirm that this is it
    @property
    def output_shape(self) -> torch.Size:
        if self.reduce_output is None:
            # Subtract 2 to remove CLS and PAD tokens added by BERT tokenizer.
            return torch.Size(
                [
                    self.max_sequence_length - 2,
                    self.transformer.module.config.hidden_size,
                ]
            )
        elif self.reduce_output == "concat":
            # add the -2 to account of start and end tokens.
            return torch.Size([self.transformer.module.config.hidden_size * (self.max_sequence_length - 2)])
        return torch.Size([self.transformer.module.config.hidden_size])

    @property
    def input_dtype(self) -> torch.dtype:
        return torch.int32


@DeveloperAPI
@register_encoder("xlm", TEXT)
class XLMEncoder(HFTextEncoder):
    """XLM encoder (Lample & Conneau, NeurIPS 2019).

    Cross-lingual language model pre-trained with masked language modeling and translation
    language modeling objectives. Supports multiple languages.

    Use when: legacy multilingual tasks. Largely superseded by XLM-RoBERTa.

    Alternatives: XLM-RoBERTa (stronger cross-lingual transfer), mT5 (multilingual seq2seq),
    AutoTransformer (flexible, any HF model).

    Default model: ``xlm-mlm-en-2048``
    """

    DEFAULT_MODEL_NAME = "xlm-mlm-en-2048"

    def __init__(
        self,
        max_sequence_length: int,
        use_pretrained: bool = True,
        pretrained_model_name_or_path: str = DEFAULT_MODEL_NAME,
        saved_weights_in_checkpoint: bool = False,
        trainable: bool = False,
        adapter: BaseAdapterConfig | None = None,
        reduce_output: str = "sum",
        vocab_size: int = 30145,
        emb_dim: int = 2048,
        n_layers: int = 12,
        n_heads: int = 16,
        dropout: float = 0.1,
        attention_dropout: float = 0.1,
        gelu_activation: bool = True,
        sinusoidal_embeddings: bool = False,
        causal: bool = False,
        asm: bool = False,
        n_langs: int = 1,
        use_lang_emb: bool = True,
        max_position_embeddings: int = 512,
        embed_init_std: float = 2048**-0.5,
        layer_norm_eps: float = 1e-12,
        init_std: float = 0.02,
        bos_index: int = 0,
        eos_index: int = 1,
        pad_index: int = 2,
        unk_index: int = 3,
        mask_index: int = 5,
        is_encoder: bool = True,
        start_n_top: int = 5,
        end_n_top: int = 5,
        mask_token_id: int = 0,
        lang_id: int = 0,
        pad_token_id: int = 2,
        bos_token_id: int = 0,
        pretrained_kwargs: dict | None = None,
        encoder_config=None,
        **kwargs,
    ):
        super().__init__()

        from transformers import XLMConfig, XLMModel

        hf_config_params = {
            "vocab_size": vocab_size,
            "emb_dim": emb_dim,
            "n_layers": n_layers,
            "n_heads": n_heads,
            "dropout": dropout,
            "attention_dropout": attention_dropout,
            "gelu_activation": gelu_activation,
            "sinusoidal_embeddings": sinusoidal_embeddings,
            "causal": causal,
            "asm": asm,
            "n_langs": n_langs,
            "use_lang_emb": use_lang_emb,
            "max_position_embeddings": max_position_embeddings,
            "embed_init_std": embed_init_std,
            "layer_norm_eps": layer_norm_eps,
            "init_std": init_std,
            "bos_index": bos_index,
            "eos_index": eos_index,
            "pad_index": pad_index,
            "unk_index": unk_index,
            "mask_index": mask_index,
            "is_encoder": is_encoder,
            "start_n_top": start_n_top,
            "end_n_top": end_n_top,
            "mask_token_id": mask_token_id,
            "lang_id": lang_id,
            "pad_token_id": pad_token_id,
            "bos_token_id": bos_token_id,
        }

        if use_pretrained and not is_in_checkpoint(
            saved_weights_in_checkpoint, pretrained_model_name_or_path, getattr(encoder_config, "architecture", None)
        ):
            pretrained_kwargs = pretrained_kwargs or {}
            transformer, _ = load_pretrained_hf_model_with_hub_fallback(
                XLMModel, pretrained_model_name_or_path, **pretrained_kwargs
            )
        else:
            transformer = self._init_transformer_from_scratch(
                XLMModel, XLMConfig, hf_config_params, vocab_size, encoder_config
            )

        self.config = self._init_config(transformer, hf_config_params, encoder_config)

        self.transformer = self._wrap_transformer(transformer, adapter, trainable)
        self.reduce_output = reduce_output
        self.reduce_sequence = SequenceReducer(reduce_mode=reduce_output, encoding_size=transformer.config.hidden_size)
        self.max_sequence_length = max_sequence_length

    def forward(self, inputs: torch.Tensor, mask: torch.Tensor | None = None) -> EncoderOutputDict:
        if mask is not None:
            mask = mask.to(torch.int32)
        transformer_outputs = self.transformer.module(
            input_ids=inputs,
            attention_mask=mask,
            token_type_ids=torch.zeros_like(inputs),
        )
        hidden = transformer_outputs[0]
        hidden = self.reduce_sequence(hidden, mask=mask)
        return {ENCODER_OUTPUT: hidden}

    @staticmethod
    def get_schema_cls() -> type[BaseEncoderConfig]:
        return XLMConfig

    @property
    def input_shape(self) -> torch.Size:
        return torch.Size([self.max_sequence_length])

    # TODO(shreya): Confirm that this is it
    @property
    def output_shape(self) -> torch.Size:
        if self.reduce_output is None:
            # Subtract 2 to remove CLS and PAD tokens added by BERT tokenizer.
            return torch.Size(
                [
                    self.max_sequence_length - 2,
                    self.transformer.module.config.hidden_size,
                ]
            )
        elif self.reduce_output == "concat":
            # add the -2 to account of start and end tokens.
            return torch.Size([self.transformer.module.config.hidden_size * (self.max_sequence_length - 2)])
        return torch.Size([self.transformer.module.config.hidden_size])

    @property
    def input_dtype(self) -> torch.dtype:
        return torch.int32


@DeveloperAPI
@register_encoder("gpt", TEXT)
class GPTEncoder(HFTextEncoder):
    """GPT encoder (Radford et al., 2018).

    Original unidirectional (left-to-right) transformer language model from OpenAI.
    Pre-trained on BookCorpus with causal language modeling.

    Use when: legacy compatibility. Largely superseded by GPT-2 and later models.

    Alternatives: GPT2 (larger, better quality), LLMEncoder (modern LLMs with adapter support),
    AutoTransformer (flexible, any HF model).

    Default model: ``openai-gpt``
    """

    DEFAULT_MODEL_NAME = "openai-gpt"

    def __init__(
        self,
        max_sequence_length: int,
        reduce_output: str = "sum",
        use_pretrained: bool = True,
        pretrained_model_name_or_path: str = DEFAULT_MODEL_NAME,
        saved_weights_in_checkpoint: bool = False,
        trainable: bool = False,
        adapter: BaseAdapterConfig | None = None,
        vocab_size: int = 30522,
        n_positions: int = 40478,
        n_ctx: int = 512,
        n_embd: int = 768,
        n_layer: int = 12,
        n_head: int = 12,
        afn: str = "gelu",
        resid_pdrop: float = 0.1,
        embd_pdrop: float = 0.1,
        attn_pdrop: float = 0.1,
        layer_norm_epsilon: float = 1e-5,
        initializer_range: float = 0.02,
        pretrained_kwargs: dict | None = None,
        encoder_config=None,
        **kwargs,
    ):
        super().__init__()

        from transformers import OpenAIGPTConfig, OpenAIGPTModel

        hf_config_params = {
            "vocab_size": vocab_size,
            "n_positions": n_positions,
            "n_ctx": n_ctx,
            "n_embd": n_embd,
            "n_layer": n_layer,
            "n_head": n_head,
            "afn": afn,
            "resid_pdrop": resid_pdrop,
            "embd_pdrop": embd_pdrop,
            "attn_pdrop": attn_pdrop,
            "layer_norm_epsilon": layer_norm_epsilon,
            "initializer_range": initializer_range,
        }

        if use_pretrained and not is_in_checkpoint(
            saved_weights_in_checkpoint, pretrained_model_name_or_path, getattr(encoder_config, "architecture", None)
        ):
            pretrained_kwargs = pretrained_kwargs or {}
            transformer, _ = load_pretrained_hf_model_with_hub_fallback(
                OpenAIGPTModel, pretrained_model_name_or_path, **pretrained_kwargs
            )
        else:
            transformer = self._init_transformer_from_scratch(
                OpenAIGPTModel, OpenAIGPTConfig, hf_config_params, vocab_size, encoder_config
            )

        if encoder_config is not None:
            self.config = self._init_config(transformer, hf_config_params.keys(), encoder_config)
        else:
            self.config = None

        self.reduce_output = reduce_output
        self.reduce_sequence = SequenceReducer(reduce_mode=reduce_output, encoding_size=transformer.config.hidden_size)
        self.transformer = self._wrap_transformer(transformer, adapter, trainable)
        self.max_sequence_length = max_sequence_length

    def forward(self, inputs: torch.Tensor, mask: torch.Tensor | None = None) -> EncoderOutputDict:
        if mask is not None:
            mask = mask.to(torch.int32)
        transformer_outputs = self.transformer.module(
            input_ids=inputs,
            attention_mask=mask,
            token_type_ids=torch.zeros_like(inputs),
        )
        hidden = transformer_outputs[0]
        hidden = self.reduce_sequence(hidden, mask=mask)
        return {ENCODER_OUTPUT: hidden}

    @staticmethod
    def get_schema_cls() -> type[BaseEncoderConfig]:
        return GPTConfig

    @property
    def input_shape(self) -> torch.Size:
        return torch.Size([self.max_sequence_length])

    @property
    def output_shape(self) -> torch.Size:
        if self.reduce_output is None:
            return torch.Size([self.max_sequence_length, self.transformer.module.config.hidden_size])
        elif self.reduce_output == "concat":
            return torch.Size([self.transformer.module.config.hidden_size * self.max_sequence_length])
        return torch.Size([self.transformer.module.config.hidden_size])

    @property
    def input_dtype(self) -> torch.dtype:
        return torch.int32


@DeveloperAPI
@register_encoder("gpt2", TEXT)
class GPT2Encoder(HFTextEncoder):
    """GPT-2 encoder (Radford et al., 2019).

    Unidirectional (left-to-right) transformer language model. Produces contextual embeddings
    using causal attention. Supports sequences up to 1024 tokens.

    Use when: you need causal (left-to-right) text representations, or when the downstream task
    benefits from autoregressive pre-training (e.g., text generation features).

    Alternatives: LLMEncoder (modern LLMs with adapter/quantization support), BERT (bidirectional),
    AutoTransformer (flexible, any HF model).

    Default model: ``gpt2``
    """

    DEFAULT_MODEL_NAME = "gpt2"

    def __init__(
        self,
        max_sequence_length: int,
        use_pretrained: bool = True,
        pretrained_model_name_or_path: str = DEFAULT_MODEL_NAME,
        reduce_output: str = "sum",
        trainable: bool = False,
        adapter: BaseAdapterConfig | None = None,
        vocab_size: int = 50257,
        n_positions: int = 1024,
        n_ctx: int = 1024,
        n_embd: int = 768,
        n_layer: int = 12,
        n_head: int = 12,
        n_inner: int | None = None,
        activation_function: str = "gelu",
        resid_pdrop: float = 0.1,
        embd_pdrop: float = 0.1,
        attn_pdrop: float = 0.1,
        layer_norm_epsilon: float = 1e-5,
        initializer_range: float = 0.02,
        scale_attn_weights: bool = True,
        pretrained_kwargs: dict | None = None,
        saved_weights_in_checkpoint: bool = False,
        encoder_config=None,
        **kwargs,
    ):
        super().__init__()

        from transformers import GPT2Config, GPT2Model

        hf_config_params = {
            "vocab_size": vocab_size,
            "n_positions": n_positions,
            "n_ctx": n_ctx,
            "n_embd": n_embd,
            "n_layer": n_layer,
            "n_head": n_head,
            "n_inner": n_inner,
            "activation_function": activation_function,
            "resid_pdrop": resid_pdrop,
            "embd_pdrop": embd_pdrop,
            "attn_pdrop": attn_pdrop,
            "layer_norm_epsilon": layer_norm_epsilon,
            "initializer_range": initializer_range,
            "scale_attn_weights": scale_attn_weights,
        }

        if use_pretrained and not is_in_checkpoint(
            saved_weights_in_checkpoint, pretrained_model_name_or_path, getattr(encoder_config, "architecture", None)
        ):
            pretrained_kwargs = pretrained_kwargs or {}
            transformer, _ = load_pretrained_hf_model_with_hub_fallback(
                GPT2Model, pretrained_model_name_or_path, **pretrained_kwargs
            )
        else:
            transformer = self._init_transformer_from_scratch(
                GPT2Model, GPT2Config, hf_config_params, vocab_size, encoder_config
            )

        if encoder_config is not None:
            self.config = self._init_config(transformer, hf_config_params.keys(), encoder_config)
        else:
            self.config = None

        self.transformer = self._wrap_transformer(transformer, adapter, trainable)
        self.max_sequence_length = max_sequence_length
        self.reduce_output = reduce_output
        self.reduce_sequence = SequenceReducer(reduce_mode=reduce_output, encoding_size=transformer.config.hidden_size)

    def forward(self, inputs: torch.Tensor, mask: torch.Tensor | None = None) -> EncoderOutputDict:
        if mask is not None:
            mask = mask.to(torch.int32)
        transformer_outputs = self.transformer.module(
            input_ids=inputs,
            attention_mask=mask,
            token_type_ids=torch.zeros_like(inputs),
        )
        hidden = transformer_outputs[0]
        hidden = self.reduce_sequence(hidden, mask=mask)
        return {ENCODER_OUTPUT: hidden}

    @staticmethod
    def get_schema_cls() -> type[BaseEncoderConfig]:
        return GPT2Config

    @property
    def input_shape(self) -> torch.Size:
        return torch.Size([self.max_sequence_length])

    @property
    def output_shape(self) -> torch.Size:
        if self.reduce_output is None:
            return torch.Size([self.max_sequence_length, self.transformer.module.config.hidden_size])
        elif self.reduce_output == "concat":
            return torch.Size([self.transformer.module.config.hidden_size * (self.max_sequence_length)])
        return torch.Size([self.transformer.module.config.hidden_size])

    @property
    def input_dtype(self) -> torch.dtype:
        return torch.int32


@DeveloperAPI
@register_encoder("deberta", TEXT)
class DeBERTaEncoder(HFTextEncoderImpl):
    """DeBERTa v2/v3 encoder (He et al., ICLR 2021).

    Disentangled attention mechanism with enhanced mask decoder. DeBERTa v3 uses ELECTRA-style
    pre-training for improved efficiency. Achieves state-of-the-art on many NLU benchmarks.

    Use when: you want the best quality on NLU tasks and can afford slightly higher compute
    than BERT. Excellent for classification, NER, and QA.

    Alternatives: BERT (simpler, faster), RoBERTa (strong baseline), ELECTRA (efficient pre-training),
    AutoTransformer (flexible, any HF model).

    Default model: ``microsoft/deberta-v3-base``
    """

    def __init__(self, *args, **kwargs):
        from transformers import DebertaV2Config as _DebertaV2Config
        from transformers import DebertaV2Model

        super().__init__(DebertaV2Model, _DebertaV2Config, DebertaV2Config, *args, **kwargs)

    @staticmethod
    def get_schema_cls() -> type[BaseEncoderConfig]:
        return DebertaV2Config


@DeveloperAPI
@register_encoder("roberta", TEXT)
class RoBERTaEncoder(HFTextEncoder):
    """RoBERTa encoder (Liu et al., 2019).

    Robustly optimized BERT with dynamic masking, larger batches, and no next sentence
    prediction objective. Consistently outperforms BERT on downstream tasks.

    Use when: you want better-than-BERT quality with the same architecture. Strong general-purpose
    encoder for English text.

    Alternatives: DeBERTa (even better quality), BERT (simpler baseline), DistilBERT (faster),
    AutoTransformer (flexible, any HF model).

    Default model: ``roberta-base``
    """

    DEFAULT_MODEL_NAME = "roberta-base"

    def __init__(
        self,
        max_sequence_length,
        use_pretrained: bool = True,
        pretrained_model_name_or_path: str = DEFAULT_MODEL_NAME,
        saved_weights_in_checkpoint: bool = False,
        reduce_output: str = "cls_pooled",
        trainable: bool = False,
        adapter: BaseAdapterConfig | None = None,
        vocab_size: int | None = None,
        pad_token_id: int = 1,
        bos_token_id: int = 0,
        eos_token_id: int = 2,
        max_position_embeddings: int = 514,
        hidden_size: int = 768,
        num_hidden_layers: int = 12,
        num_attention_heads: int = 12,
        intermediate_size: int = 3072,
        type_vocab_size: int = 1,
        pretrained_kwargs: dict | None = None,
        encoder_config=None,
        **kwargs,
    ):
        super().__init__()

        from transformers import RobertaConfig, RobertaModel

        hf_config_params = {
            "pad_token_id": pad_token_id,
            "bos_token_id": bos_token_id,
            "eos_token_id": eos_token_id,
            "max_position_embeddings": max_position_embeddings,
            "hidden_size": hidden_size,
            "num_hidden_layers": num_hidden_layers,
            "num_attention_heads": num_attention_heads,
            "intermediate_size": intermediate_size,
            "type_vocab_size": type_vocab_size,
        }

        if use_pretrained and not is_in_checkpoint(
            saved_weights_in_checkpoint, pretrained_model_name_or_path, getattr(encoder_config, "architecture", None)
        ):
            pretrained_kwargs = pretrained_kwargs or {}
            transformer, _ = load_pretrained_hf_model_with_hub_fallback(
                RobertaModel, pretrained_model_name_or_path, **pretrained_kwargs
            )
        else:
            transformer = self._init_transformer_from_scratch(
                RobertaModel, RobertaConfig, hf_config_params, vocab_size, encoder_config
            )

        if encoder_config is not None:
            self.config = self._init_config(transformer, hf_config_params.keys(), encoder_config)
        else:
            self.config = None

        self.transformer = self._wrap_transformer(transformer, adapter, trainable)
        self.max_sequence_length = max_sequence_length
        self.reduce_output = reduce_output
        if not self.reduce_output == "cls_pooled":
            self.reduce_sequence = SequenceReducer(
                reduce_mode=reduce_output, encoding_size=transformer.config.hidden_size
            )

    def forward(self, inputs: torch.Tensor, mask: torch.Tensor | None = None) -> EncoderOutputDict:
        if mask is not None:
            mask = mask.to(torch.int32)
        transformer_outputs = self.transformer.module(
            input_ids=inputs,
            attention_mask=mask,
            token_type_ids=torch.zeros_like(inputs),
        )
        if self.reduce_output == "cls_pooled":
            hidden = transformer_outputs[1]
        else:
            hidden = transformer_outputs[0][:, 1:-1, :]  # bos + [sent] + sep
            hidden = self.reduce_sequence(hidden, mask=_get_text_mask(mask))
        return {ENCODER_OUTPUT: hidden}

    @staticmethod
    def get_schema_cls() -> type[BaseEncoderConfig]:
        return RoBERTaConfig

    @property
    def input_shape(self) -> torch.Size:
        return torch.Size([self.max_sequence_length])

    @property
    def output_shape(self) -> torch.Size:
        if self.reduce_output is None:
            return torch.Size([self.max_sequence_length - 2, self.transformer.module.config.hidden_size])
        elif self.reduce_output == "concat":
            # add the -2 to account of start and end tokens.
            return torch.Size([self.transformer.module.config.hidden_size * (self.max_sequence_length - 2)])
        return torch.Size([self.transformer.module.config.hidden_size])

    @property
    def input_dtype(self) -> torch.dtype:
        return torch.int32


@DeveloperAPI
@register_encoder("xlnet", TEXT)
class XLNetEncoder(HFTextEncoder):
    """XLNet encoder (Yang et al., NeurIPS 2019).

    Generalized autoregressive pre-training with permutation language modeling. Captures
    bidirectional context without the [MASK] token discrepancy between pre-training and
    fine-tuning. Uses Transformer-XL's segment recurrence for longer context.

    Use when: tasks requiring long-range dependencies or when permutation-based pre-training
    is beneficial.

    Alternatives: BERT (simpler bidirectional), RoBERTa (often comparable quality),
    Longformer (explicit long-context support), AutoTransformer (flexible, any HF model).

    Default model: ``xlnet-base-cased``
    """

    DEFAULT_MODEL_NAME = "xlnet-base-cased"

    def __init__(
        self,
        max_sequence_length: int,
        use_pretrained: bool = True,
        pretrained_model_name_or_path: str = DEFAULT_MODEL_NAME,
        saved_weights_in_checkpoint: bool = False,
        reduce_output: str = "sum",
        trainable: bool = False,
        adapter: BaseAdapterConfig | None = None,
        vocab_size: int = 32000,
        d_model: int = 1024,
        n_layer: int = 24,
        n_head: int = 16,
        d_inner: int = 4096,
        ff_activation: str = "gelu",
        untie_r: bool = True,
        attn_type: str = "bi",
        initializer_range: float = 0.02,
        layer_norm_eps: float = 1e-12,
        dropout: float = 0.1,
        mem_len: int | None = 512,
        reuse_len: int | None = None,
        use_mems_eval: bool = True,
        use_mems_train: bool = False,
        bi_data: bool = False,
        clamp_len: int = -1,
        same_length: bool = False,
        summary_type: str = "last",
        summary_use_proj: bool = True,
        summary_activation: str = "tanh",
        summary_last_dropout: float = 0.1,
        start_n_top: int = 5,
        end_n_top: int = 5,
        pad_token_id: int = 5,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        pretrained_kwargs: dict | None = None,
        encoder_config=None,
        **kwargs,
    ):
        super().__init__()

        from transformers import XLNetConfig, XLNetModel

        hf_config_params = {
            "vocab_size": vocab_size,
            "d_model": d_model,
            "n_layer": n_layer,
            "n_head": n_head,
            "d_inner": d_inner,
            "ff_activation": ff_activation,
            "untie_r": untie_r,
            "attn_type": attn_type,
            "initializer_range": initializer_range,
            "layer_norm_eps": layer_norm_eps,
            "dropout": dropout,
            "mem_len": mem_len,
            "reuse_len": reuse_len,
            "use_mems_eval": use_mems_eval,
            "use_mems_train": use_mems_train,
            "bi_data": bi_data,
            "clamp_len": clamp_len,
            "same_length": same_length,
            "summary_type": summary_type,
            "summary_use_proj": summary_use_proj,
            "summary_activation": summary_activation,
            "summary_last_dropout": summary_last_dropout,
            "start_n_top": start_n_top,
            "end_n_top": end_n_top,
            "pad_token_id": pad_token_id,
            "bos_token_id": bos_token_id,
            "eos_token_id": eos_token_id,
        }

        if use_pretrained and not is_in_checkpoint(
            saved_weights_in_checkpoint, pretrained_model_name_or_path, getattr(encoder_config, "architecture", None)
        ):
            pretrained_kwargs = pretrained_kwargs or {}
            transformer, _ = load_pretrained_hf_model_with_hub_fallback(
                XLNetModel, pretrained_model_name_or_path, **pretrained_kwargs
            )
        else:
            transformer = self._init_transformer_from_scratch(
                XLNetModel, XLNetConfig, hf_config_params, vocab_size, encoder_config
            )

        if encoder_config is not None:
            self.config = self._init_config(transformer, hf_config_params.keys(), encoder_config)
        else:
            self.config = None

        self.max_sequence_length = max_sequence_length
        self.reduce_output = reduce_output
        self.reduce_sequence = SequenceReducer(reduce_mode=reduce_output, encoding_size=transformer.config.hidden_size)
        self.transformer = self._wrap_transformer(transformer, adapter, trainable)

    def forward(self, inputs: torch.Tensor, mask: torch.Tensor | None = None) -> EncoderOutputDict:
        if mask is not None:
            mask = mask.to(torch.int32)
        transformer_outputs = self.transformer.module(
            input_ids=inputs,
            attention_mask=mask,
            token_type_ids=torch.zeros_like(inputs),
        )
        hidden = transformer_outputs[0]
        hidden = self.reduce_sequence(hidden, mask=mask)
        return {ENCODER_OUTPUT: hidden}

    @staticmethod
    def get_schema_cls() -> type[BaseEncoderConfig]:
        return XLNetConfig

    @property
    def input_shape(self) -> torch.Size:
        return torch.Size([self.max_sequence_length])

    @property
    def output_shape(self) -> torch.Size:
        if self.reduce_output is None:
            return torch.Size([self.max_sequence_length, self.transformer.module.config.d_model])
        elif self.reduce_output == "concat":
            return torch.Size([self.transformer.module.config.d_model * self.max_sequence_length])
        return torch.Size([self.transformer.module.config.d_model])

    @property
    def input_dtype(self) -> torch.dtype:
        return torch.int32


@DeveloperAPI
@register_encoder("distilbert", TEXT)
class DistilBERTEncoder(HFTextEncoder):
    """DistilBERT encoder (Sanh et al., NeurIPS 2019 Workshop).

    Knowledge-distilled version of BERT that is 60% faster and 40% smaller while retaining
    97% of BERT's language understanding. Uses 6 transformer layers instead of 12.

    Use when: you need fast inference or have limited compute/memory. Excellent trade-off
    between speed and quality.

    Alternatives: BERT (full quality), ALBERT (parameter-efficient), RoBERTa (better quality),
    AutoTransformer (flexible, any HF model).

    Default model: ``distilbert-base-uncased``
    """

    DEFAULT_MODEL_NAME = "distilbert-base-uncased"

    def __init__(
        self,
        max_sequence_length: int,
        pretrained_model_name_or_path: str = DEFAULT_MODEL_NAME,
        saved_weights_in_checkpoint: bool = False,
        reduce_output: str = "sum",
        trainable: bool = False,
        adapter: BaseAdapterConfig | None = None,
        use_pretrained: bool = True,
        vocab_size: int = 30522,
        max_position_embeddings: int = 512,
        sinusoidal_pos_embds: bool = False,
        n_layers: int = 6,
        n_heads: int = 12,
        dim: int = 768,
        hidden_dim: int = 3072,
        dropout: float = 0.1,
        attention_dropout: float = 0.1,
        activation: str | Callable = "gelu",
        initializer_range: float = 0.02,
        qa_dropout: float = 0.1,
        seq_classif_dropout: float = 0.2,
        pretrained_kwargs: dict | None = None,
        encoder_config=None,
        **kwargs,
    ):
        super().__init__()

        from transformers import DistilBertConfig, DistilBertModel

        hf_config_params = {
            "vocab_size": vocab_size,
            "max_position_embeddings": max_position_embeddings,
            "sinusoidal_pos_embds": sinusoidal_pos_embds,
            "n_layers": n_layers,
            "n_heads": n_heads,
            "dim": dim,
            "hidden_dim": hidden_dim,
            "dropout": dropout,
            "attention_dropout": attention_dropout,
            "activation": activation,
            "initializer_range": initializer_range,
            "qa_dropout": qa_dropout,
            "seq_classif_dropout": seq_classif_dropout,
        }

        if use_pretrained and not is_in_checkpoint(
            saved_weights_in_checkpoint, pretrained_model_name_or_path, getattr(encoder_config, "architecture", None)
        ):
            pretrained_kwargs = pretrained_kwargs or {}
            transformer, _ = load_pretrained_hf_model_with_hub_fallback(
                DistilBertModel, pretrained_model_name_or_path, **pretrained_kwargs
            )
        else:
            transformer = self._init_transformer_from_scratch(
                DistilBertModel, DistilBertConfig, hf_config_params, vocab_size, encoder_config
            )

        if encoder_config is not None:
            self.config = self._init_config(transformer, hf_config_params.keys(), encoder_config)
        else:
            self.config = None

        self.transformer = self._wrap_transformer(transformer, adapter, trainable)
        self.reduce_output = reduce_output
        self.max_sequence_length = max_sequence_length
        self.reduce_sequence = SequenceReducer(reduce_mode=reduce_output, encoding_size=transformer.config.hidden_size)
        self.last_inputs = None
        self.last_hidden = None

    def forward(self, inputs: torch.Tensor, mask: torch.Tensor | None = None) -> EncoderOutputDict:
        if mask is not None:
            mask = mask.to(torch.int32)

        transformer_outputs = self.transformer.module(
            input_ids=inputs,
            attention_mask=mask,
        )
        hidden = transformer_outputs[0][:, 1:-1, :]
        self.last_inputs = inputs
        self.last_hidden = hidden
        hidden = self.reduce_sequence(hidden, mask=_get_text_mask(mask))
        return {ENCODER_OUTPUT: hidden}

    @staticmethod
    def get_schema_cls() -> type[BaseEncoderConfig]:
        return DistilBERTConfig

    @property
    def input_shape(self) -> torch.Size:
        return torch.Size([self.max_sequence_length])

    @property
    def output_shape(self) -> torch.Size:
        if self.reduce_output is None:
            # Subtract 2 to remove CLS and PAD tokens added by BERT tokenizer.
            return torch.Size([self.max_sequence_length - 2, self.transformer.module.config.dim])
        elif self.reduce_output == "concat":
            # add the -2 to account of start and end tokens.
            return torch.Size([self.transformer.module.config.dim * (self.max_sequence_length - 2)])
        return torch.Size([self.transformer.module.config.dim])

    @property
    def input_dtype(self) -> torch.dtype:
        return torch.int32


@DeveloperAPI
@register_encoder("camembert", TEXT)
class CamemBERTEncoder(HFTextEncoder):
    """CamemBERT encoder (Martin et al., ACL 2020).

    French language model based on the RoBERTa architecture, pre-trained on 138GB of French
    text from the OSCAR corpus. State-of-the-art for French NLP tasks.

    Use when: French text understanding tasks. Preferred over multilingual models for
    French-specific applications.

    Alternatives: XLM-RoBERTa (multilingual including French), BERT (English),
    AutoTransformer (flexible, any HF model).

    Default model: ``camembert-base``
    """

    DEFAULT_MODEL_NAME = "camembert-base"

    def __init__(
        self,
        max_sequence_length: int,
        use_pretrained: bool = True,
        pretrained_model_name_or_path: str = DEFAULT_MODEL_NAME,
        saved_weights_in_checkpoint: bool = False,
        reduce_output: str = "cls-pooled",
        trainable: bool = False,
        adapter: BaseAdapterConfig | None = None,
        vocab_size: int = 30522,
        hidden_size: int = 768,
        num_hidden_layers: int = 12,
        num_attention_heads: int = 12,
        intermediate_size: int = 3072,
        hidden_act: str | Callable = "gelu",
        hidden_dropout_prob: float = 0.1,
        attention_probs_dropout_prob: float = 0.1,
        max_position_embeddings: int = 512,
        type_vocab_size: int = 2,
        initializer_range: float = 0.02,
        layer_norm_eps: float = 1e-12,
        pad_token_id: int = 0,
        gradient_checkpointing: bool = False,
        position_embedding_type: str = "absolute",
        classifier_dropout: float | None = None,
        pretrained_kwargs: dict | None = None,
        encoder_config=None,
        **kwargs,
    ):
        super().__init__()

        from transformers import CamembertConfig, CamembertModel

        hf_config_params = {
            "vocab_size": vocab_size,
            "hidden_size": hidden_size,
            "num_hidden_layers": num_hidden_layers,
            "num_attention_heads": num_attention_heads,
            "intermediate_size": intermediate_size,
            "hidden_act": hidden_act,
            "hidden_dropout_prob": hidden_dropout_prob,
            "attention_probs_dropout_prob": attention_probs_dropout_prob,
            "max_position_embeddings": max_position_embeddings,
            "type_vocab_size": type_vocab_size,
            "initializer_range": initializer_range,
            "layer_norm_eps": layer_norm_eps,
            "pad_token_id": pad_token_id,
            "gradient_checkpointing": gradient_checkpointing,
            "position_embedding_type": position_embedding_type,
            "classifier_dropout": classifier_dropout,
        }

        if use_pretrained and not is_in_checkpoint(
            saved_weights_in_checkpoint, pretrained_model_name_or_path, getattr(encoder_config, "architecture", None)
        ):
            pretrained_kwargs = pretrained_kwargs or {}
            transformer, _ = load_pretrained_hf_model_with_hub_fallback(
                CamembertModel, pretrained_model_name_or_path, **pretrained_kwargs
            )
        else:
            transformer = self._init_transformer_from_scratch(
                CamembertModel, CamembertConfig, hf_config_params, vocab_size, encoder_config
            )

        if encoder_config is not None:
            self.config = self._init_config(transformer, hf_config_params.keys(), encoder_config)
        else:
            self.config = None

        self.transformer = self._wrap_transformer(transformer, adapter, trainable)
        self.reduce_output = reduce_output
        if not self.reduce_output == "cls_pooled":
            self.reduce_sequence = SequenceReducer(
                reduce_mode=reduce_output, encoding_size=transformer.config.hidden_size
            )
        self.max_sequence_length = max_sequence_length

    def forward(self, inputs: torch.Tensor, mask: torch.Tensor | None = None) -> EncoderOutputDict:
        if mask is not None:
            mask = mask.to(torch.int32)
        transformer_outputs = self.transformer.module(
            input_ids=inputs,
            attention_mask=mask,
            token_type_ids=torch.zeros_like(inputs),
        )
        if self.reduce_output == "cls_pooled":
            hidden = transformer_outputs[1]
        else:
            hidden = transformer_outputs[0][:, 1:-1, :]
            hidden = self.reduce_sequence(hidden, mask=_get_text_mask(mask))

        return {ENCODER_OUTPUT: hidden}

    @staticmethod
    def get_schema_cls() -> type[BaseEncoderConfig]:
        return CamemBERTConfig

    @property
    def input_shape(self) -> torch.Size:
        return torch.Size([self.max_sequence_length])

    @property
    def output_shape(self) -> torch.Size:
        if self.reduce_output is None:
            # Subtract 2 to remove CLS and PAD tokens added by BERT tokenizer.
            return torch.Size(
                [
                    self.max_sequence_length - 2,
                    self.transformer.module.config.hidden_size,
                ]
            )
        elif self.reduce_output == "concat":
            # add the -2 to account of start and end tokens.
            return torch.Size([self.transformer.module.config.hidden_size * (self.max_sequence_length - 2)])
        return torch.Size([self.transformer.module.config.hidden_size])

    @property
    def input_dtype(self) -> torch.dtype:
        return torch.int32


@DeveloperAPI
@register_encoder("t5", TEXT)
class T5Encoder(HFTextEncoder):
    """T5 encoder (Raffel et al., JMLR 2020).

    Text-to-Text Transfer Transformer pre-trained on the C4 corpus. Uses the encoder portion
    of the encoder-decoder architecture with relative position embeddings. Treats every NLP
    task as a text-to-text problem.

    Use when: tasks that benefit from the T5 pre-training approach, or when you need the
    encoder half of a T5 model for representation learning.

    Alternatives: mT5 (multilingual variant), BERT (classification-oriented), LLMEncoder
    (full decoder-based LLMs), AutoTransformer (flexible, any HF model).

    Default model: ``t5-small``
    """

    DEFAULT_MODEL_NAME = "t5-small"

    def __init__(
        self,
        max_sequence_length: int,
        use_pretrained: bool = True,
        pretrained_model_name_or_path: str = DEFAULT_MODEL_NAME,
        saved_weights_in_checkpoint: bool = False,
        reduce_output: str = "sum",
        trainable: bool = False,
        adapter: BaseAdapterConfig | None = None,
        vocab_size: int = 32128,
        d_model: int = 512,
        d_kv: int = 64,
        d_ff: int = 2048,
        num_layers: int = 6,
        num_decoder_layers: int | None = None,
        num_heads: int = 8,
        relative_attention_num_buckets: int = 32,
        dropout_rate: float = 0.1,
        layer_norm_eps: float = 1e-6,
        initializer_factor: float = 1.0,
        feed_forward_proj: str = "relu",
        pretrained_kwargs: dict | None = None,
        encoder_config=None,
        **kwargs,
    ):
        super().__init__()

        from transformers import T5Config, T5Model

        hf_config_params = {
            "vocab_size": vocab_size,
            "d_model": d_model,
            "d_kv": d_kv,
            "d_ff": d_ff,
            "num_layers": num_layers,
            "num_decoder_layers": num_decoder_layers,
            "num_heads": num_heads,
            "relative_attention_num_buckets": relative_attention_num_buckets,
            "dropout_rate": dropout_rate,
            "layer_norm_eps": layer_norm_eps,
            "initializer_factor": float(initializer_factor),
            "feed_forward_proj": feed_forward_proj,
        }

        if use_pretrained and not is_in_checkpoint(
            saved_weights_in_checkpoint, pretrained_model_name_or_path, getattr(encoder_config, "architecture", None)
        ):
            pretrained_kwargs = pretrained_kwargs or {}
            transformer, _ = load_pretrained_hf_model_with_hub_fallback(
                T5Model, pretrained_model_name_or_path, **pretrained_kwargs
            )
        else:
            transformer = self._init_transformer_from_scratch(
                T5Model, T5Config, hf_config_params, vocab_size, encoder_config
            )

        if encoder_config is not None:
            self.config = self._init_config(transformer, hf_config_params.keys(), encoder_config)
        else:
            self.config = None

        self.max_sequence_length = max_sequence_length
        self.reduce_output = reduce_output
        self.reduce_sequence = SequenceReducer(reduce_mode=reduce_output, encoding_size=transformer.config.hidden_size)
        self.transformer = self._wrap_transformer(transformer, adapter, trainable)

    def forward(self, inputs: torch.Tensor, mask: torch.Tensor | None = None) -> EncoderOutputDict:
        if mask is not None:
            mask = mask.to(torch.int32)
        transformer_outputs = self.transformer.module(
            inputs,
            decoder_input_ids=inputs,
            attention_mask=mask,
        )
        hidden = transformer_outputs[0][:, 0:-1, :]  # [eos token]
        hidden = self.reduce_sequence(hidden, mask=_get_text_mask(mask, num_first=0))
        return {ENCODER_OUTPUT: hidden}

    @staticmethod
    def get_schema_cls() -> type[BaseEncoderConfig]:
        return T5Config

    @property
    def input_shape(self) -> torch.Size:
        return torch.Size([self.max_sequence_length])

    @property
    def output_shape(self) -> torch.Size:
        if self.reduce_output is None:
            # Subtract 1 to remove EOS token added by T5 tokenizer.
            return torch.Size(
                [
                    self.max_sequence_length - 1,
                    self.transformer.module.config.hidden_size,
                ]
            )
        elif self.reduce_output == "concat":
            # add the -1 to account of start and end tokens.
            return torch.Size([self.transformer.module.config.hidden_size * (self.max_sequence_length - 1)])
        return torch.Size([self.transformer.module.config.d_model])

    @property
    def input_dtype(self) -> torch.dtype:
        return torch.int32


@DeveloperAPI
@register_encoder("electra", TEXT)
class ELECTRAEncoder(HFTextEncoder):
    """ELECTRA encoder (Clark et al., ICLR 2020).

    Uses a replaced token detection pre-training objective instead of masked language modeling.
    A small generator produces plausible replacements and the discriminator (this encoder)
    learns to detect them, making pre-training much more sample-efficient than BERT.

    Use when: you want BERT-level quality with significantly less pre-training compute, or
    when using smaller model sizes (ELECTRA-small outperforms similarly-sized BERT variants).

    Alternatives: DeBERTa (highest quality), BERT (simpler), ALBERT (parameter-efficient),
    AutoTransformer (flexible, any HF model).

    Default model: ``google/electra-small-discriminator``
    """

    DEFAULT_MODEL_NAME = "google/electra-small-discriminator"

    def __init__(
        self,
        max_sequence_length: int,
        use_pretrained: bool = True,
        pretrained_model_name_or_path: str = DEFAULT_MODEL_NAME,
        saved_weights_in_checkpoint: bool = False,
        reduce_output: str = "sum",
        trainable: bool = False,
        adapter: BaseAdapterConfig | None = None,
        vocab_size: int = 30522,
        embedding_size: int = 128,
        hidden_size: int = 256,
        num_hidden_layers: int = 12,
        num_attention_heads: int = 4,
        intermediate_size: int = 1024,
        hidden_act: str | Callable = "gelu",
        hidden_dropout_prob: float = 0.1,
        attention_probs_dropout_prob: float = 0.1,
        max_position_embeddings: int = 512,
        type_vocab_size: int = 2,
        initializer_range: float = 0.02,
        layer_norm_eps: float = 1e-12,
        position_embedding_type: str = "absolute",
        classifier_dropout: float | None = None,
        pretrained_kwargs: dict | None = None,
        encoder_config=None,
        **kwargs,
    ):
        super().__init__()

        from transformers import ElectraConfig, ElectraModel

        hf_config_params = {
            "vocab_size": vocab_size,
            "embedding_size": embedding_size,
            "hidden_size": hidden_size,
            "num_hidden_layers": num_hidden_layers,
            "num_attention_heads": num_attention_heads,
            "intermediate_size": intermediate_size,
            "hidden_act": hidden_act,
            "hidden_dropout_prob": hidden_dropout_prob,
            "attention_probs_dropout_prob": attention_probs_dropout_prob,
            "max_position_embeddings": max_position_embeddings,
            "type_vocab_size": type_vocab_size,
            "initializer_range": initializer_range,
            "layer_norm_eps": layer_norm_eps,
            "position_embedding_type": position_embedding_type,
            "classifier_dropout": classifier_dropout,
        }

        if use_pretrained and not is_in_checkpoint(
            saved_weights_in_checkpoint, pretrained_model_name_or_path, getattr(encoder_config, "architecture", None)
        ):
            pretrained_kwargs = pretrained_kwargs or {}
            transformer, _ = load_pretrained_hf_model_with_hub_fallback(
                ElectraModel, pretrained_model_name_or_path, **pretrained_kwargs
            )
        else:
            transformer = self._init_transformer_from_scratch(
                ElectraModel, ElectraConfig, hf_config_params, vocab_size, encoder_config
            )

        if encoder_config is not None:
            self.config = self._init_config(transformer, hf_config_params.keys(), encoder_config)
        else:
            self.config = None

        self.max_sequence_length = max_sequence_length
        self.reduce_output = reduce_output
        self.reduce_sequence = SequenceReducer(reduce_mode=reduce_output, encoding_size=transformer.config.hidden_size)
        self.transformer = self._wrap_transformer(transformer, adapter, trainable)

    def forward(self, inputs: torch.Tensor, mask: torch.Tensor | None = None) -> EncoderOutputDict:
        if mask is not None:
            mask = mask.to(torch.int32)
        transformer_outputs = self.transformer.module(
            input_ids=inputs,
            attention_mask=mask,
            token_type_ids=torch.zeros_like(inputs),
        )
        hidden = transformer_outputs[0][:, 1:-1, :]
        hidden = self.reduce_sequence(hidden, mask=_get_text_mask(mask))
        return {ENCODER_OUTPUT: hidden}

    @staticmethod
    def get_schema_cls() -> type[BaseEncoderConfig]:
        return ELECTRAConfig

    @property
    def input_shape(self) -> torch.Size:
        return torch.Size([self.max_sequence_length])

    @property
    def output_shape(self) -> torch.Size:
        if self.reduce_output is None:
            # Subtract 2 to remove CLS and PAD tokens added by tokenizer.
            return torch.Size(
                [
                    self.max_sequence_length - 2,
                    self.transformer.module.config.hidden_size,
                ]
            )
        elif self.reduce_output == "concat":
            # add the -2 to account of start and end tokens.
            return torch.Size([self.transformer.module.config.hidden_size * (self.max_sequence_length - 2)])
        return torch.Size([self.transformer.module.config.hidden_size])

    @property
    def input_dtype(self) -> torch.dtype:
        return torch.int32


@DeveloperAPI
@register_encoder("longformer", TEXT)
class LongformerEncoder(HFTextEncoder):
    """Longformer encoder (Beltagy et al., 2020).

    Transformer with a sliding-window local attention pattern combined with task-motivated
    global attention, enabling efficient processing of documents up to 4096 tokens.

    Use when: text exceeds BERT's 512-token limit. Ideal for document classification,
    long-form QA, and summarization features.

    Alternatives: BERT (shorter text, up to 512 tokens), RoBERTa (shorter text),
    AutoTransformer (flexible, any HF model).

    Default model: ``allenai/longformer-base-4096``
    """

    DEFAULT_MODEL_NAME = "allenai/longformer-base-4096"

    def __init__(
        self,
        max_sequence_length: int,
        use_pretrained: bool = True,
        attention_window: list[int] | int = 512,
        sep_token_id: int = 2,
        pretrained_model_name_or_path: str = DEFAULT_MODEL_NAME,
        saved_weights_in_checkpoint: bool = False,
        reduce_output: str | None = "cls_pooled",
        trainable: bool = False,
        adapter: BaseAdapterConfig | None = None,
        vocab_size: int = 50265,
        architecture: dict | None = None,
        num_tokens: int | None = None,
        pretrained_kwargs: dict | None = None,
        encoder_config=None,
        **kwargs,
    ):
        super().__init__()

        from transformers import LongformerConfig, LongformerModel

        hf_config_params = dict(
            attention_window=attention_window,
            sep_token_id=sep_token_id,
            vocab_size=vocab_size,
            **kwargs,
        )

        if use_pretrained and not is_in_checkpoint(
            saved_weights_in_checkpoint, pretrained_model_name_or_path, getattr(encoder_config, "architecture", None)
        ):
            pretrained_kwargs = pretrained_kwargs or {}
            transformer, _ = load_pretrained_hf_model_with_hub_fallback(
                LongformerModel, pretrained_model_name_or_path, **pretrained_kwargs
            )
        else:
            transformer = self._init_transformer_from_scratch(
                LongformerModel, LongformerConfig, hf_config_params, vocab_size, encoder_config
            )

        if encoder_config is not None:
            self.config = self._init_config(transformer, hf_config_params.keys(), encoder_config)
        else:
            self.config = None

        self.reduce_output = reduce_output
        if not self.reduce_output == "cls_pooled":
            self.reduce_sequence = SequenceReducer(
                reduce_mode=reduce_output, encoding_size=transformer.config.hidden_size
            )
        self.transformer = self._wrap_transformer(transformer, adapter, trainable)
        self.max_sequence_length = max_sequence_length

    def forward(self, inputs: torch.Tensor, mask: torch.Tensor | None = None) -> EncoderOutputDict:
        if mask is not None:
            mask = mask.to(torch.int32)
        transformer_outputs = self.transformer.module(
            input_ids=inputs,
            attention_mask=mask,
            token_type_ids=torch.zeros_like(inputs),
        )
        if self.reduce_output == "cls_pooled":
            hidden = transformer_outputs[1]
        else:
            hidden = transformer_outputs[0][:, 1:-1, :]  # bos + [sent] + sep
            hidden = self.reduce_sequence(hidden, mask=_get_text_mask(mask))
        return {ENCODER_OUTPUT: hidden}

    @staticmethod
    def get_schema_cls() -> type[BaseEncoderConfig]:
        return LongformerConfig

    @property
    def input_shape(self) -> torch.Size:
        return torch.Size([self.max_sequence_length])

    @property
    def output_shape(self) -> torch.Size:
        if self.reduce_output is None:
            # Subtract 2 to remove CLS and PAD tokens added by Longformer (== Roberta) tokenizer.
            return torch.Size(
                [
                    self.max_sequence_length - 2,
                    self.transformer.module.config.hidden_size,
                ]
            )
        elif self.reduce_output == "concat":
            # add the -2 to account of start and end tokens.
            return torch.Size([self.transformer.module.config.hidden_size * (self.max_sequence_length - 2)])
        return torch.Size([self.transformer.module.config.hidden_size])

    @property
    def input_dtype(self) -> torch.dtype:
        return torch.int32


@DeveloperAPI
@register_encoder("modernbert", TEXT)
class ModernBERTEncoder(HFTextEncoder):
    """ModernBERT encoder (Warner et al., December 2024).

    First major architectural upgrade to BERT, incorporating modern transformer
    improvements: Flash Attention 2, Rotary Position Embeddings (RoPE), GeGLU
    activations, unpadding for efficiency, and alternating local/global attention.
    Supports up to 8192 tokens (vs BERT's 512).

    Use when: general NLU tasks where you would use BERT or RoBERTa. Faster
    and more accurate than both, especially on longer texts. Best for
    classification, NER, and embedding tasks.

    Alternatives: BERT (legacy baseline), RoBERTa (established alternative),
    DeBERTa (strong on benchmarks but slower), AutoTransformer (for any HF model).

    Default model: ``answerdotai/ModernBERT-base``
    """

    DEFAULT_MODEL_NAME = "answerdotai/ModernBERT-base"

    def __init__(
        self,
        max_sequence_length: int,
        use_pretrained: bool = True,
        pretrained_model_name_or_path: str = DEFAULT_MODEL_NAME,
        saved_weights_in_checkpoint: bool = False,
        trainable: bool = False,
        adapter: BaseAdapterConfig | None = None,
        reduce_output: str = "cls_pooled",
        vocab_size: int = 50368,
        hidden_size: int = 768,
        num_hidden_layers: int = 22,
        num_attention_heads: int = 12,
        intermediate_size: int = 1152,
        hidden_act: str | Callable = "gelu",
        hidden_dropout_prob: float = 0.0,
        max_position_embeddings: int = 8192,
        initializer_range: float = 0.02,
        layer_norm_eps: float = 1e-5,
        pad_token_id: int = 50283,
        pretrained_kwargs: dict | None = None,
        encoder_config=None,
        **kwargs,
    ):
        super().__init__()

        from transformers import ModernBertConfig, ModernBertModel

        # The vocabulary size is not among these, because the padding token of ModernBERT would be outside of a small
        # vocabulary. The embeddings are resized to it afterwards.
        hf_config_params = {
            "hidden_size": hidden_size,
            "num_hidden_layers": num_hidden_layers,
            "num_attention_heads": num_attention_heads,
            "intermediate_size": intermediate_size,
            "hidden_act": hidden_act,
            "hidden_dropout_prob": hidden_dropout_prob,
            "max_position_embeddings": max_position_embeddings,
            "initializer_range": initializer_range,
            "layer_norm_eps": layer_norm_eps,
            "pad_token_id": pad_token_id,
        }

        if use_pretrained and not is_in_checkpoint(
            saved_weights_in_checkpoint, pretrained_model_name_or_path, getattr(encoder_config, "architecture", None)
        ):
            pretrained_kwargs = pretrained_kwargs or {}
            transformer, _ = load_pretrained_hf_model_with_hub_fallback(
                ModernBertModel, pretrained_model_name_or_path, **pretrained_kwargs
            )
        else:
            transformer = self._init_transformer_from_scratch(
                ModernBertModel, ModernBertConfig, hf_config_params, vocab_size, encoder_config
            )

        if encoder_config is not None:
            self.config = self._init_config(transformer, hf_config_params.keys(), encoder_config)
        else:
            self.config = None

        self.reduce_output = reduce_output
        if not self.reduce_output == "cls_pooled":
            self.reduce_sequence = SequenceReducer(
                reduce_mode=reduce_output, encoding_size=transformer.config.hidden_size
            )

        self.transformer = self._wrap_transformer(transformer, adapter, trainable)

        self.max_sequence_length = max_sequence_length

    def forward(self, inputs: torch.Tensor, mask: torch.Tensor | None = None) -> EncoderOutputDict:
        if mask is not None:
            mask = mask.to(torch.int32)
        transformer_outputs = self.transformer.module(
            input_ids=inputs,
            attention_mask=mask,
        )
        if self.reduce_output == "cls_pooled":
            # ModernBERT does not have a pooler layer, so use CLS token hidden state
            hidden = transformer_outputs[0][:, 0, :]
        else:
            hidden = transformer_outputs[0][:, 1:-1, :]
            hidden = self.reduce_sequence(hidden, mask=_get_text_mask(mask))

        return {ENCODER_OUTPUT: hidden}

    @staticmethod
    def get_schema_cls() -> type[BaseEncoderConfig]:
        return ModernBERTConfig

    @property
    def input_shape(self) -> torch.Size:
        return torch.Size([self.max_sequence_length])

    @property
    def output_shape(self) -> torch.Size:
        if self.reduce_output is None:
            return torch.Size(
                [
                    self.max_sequence_length - 2,
                    self.transformer.module.config.hidden_size,
                ]
            )
        elif self.reduce_output == "concat":
            return torch.Size([self.transformer.module.config.hidden_size * (self.max_sequence_length - 2)])
        return torch.Size([self.transformer.module.config.hidden_size])

    @property
    def input_dtype(self) -> torch.dtype:
        return torch.int32


@DeveloperAPI
@register_encoder("auto_transformer", TEXT)
class AutoTransformerEncoder(HFTextEncoder):
    """Generic HuggingFace AutoModel encoder.

    Loads any HuggingFace model using ``AutoModel.from_pretrained()``. This is the most
    flexible text encoder -- it works with any model on the HuggingFace Hub without
    requiring a dedicated Ludwig encoder class.

    Use when: you want to use a model not covered by the named encoders (e.g., ModernBERT,
    Mistral, custom fine-tuned models), or when you want a single configuration entry point
    for any HuggingFace model.

    Note: ``pretrained_model_name_or_path`` is required (no default model). The encoder
    auto-detects the model's forward signature to avoid passing unsupported arguments.

    Alternatives: Named encoders (BERT, RoBERTa, etc.) for model-specific parameter control,
    LLMEncoder (for decoder-based LLMs with adapter/quantization support).
    """

    DEFAULT_MODEL_NAME = None

    def __init__(
        self,
        pretrained_model_name_or_path: str,
        max_sequence_length: int,
        saved_weights_in_checkpoint: bool = False,
        reduce_output: str = "sum",
        trainable: bool = False,
        adapter: BaseAdapterConfig | None = None,
        vocab_size: int | None = None,
        pretrained_kwargs: dict | None = None,
        encoder_config=None,
        **kwargs,
    ):
        super().__init__()

        from transformers import AutoConfig, AutoModel, CONFIG_MAPPING

        architecture = getattr(encoder_config, "architecture", None)
        # The architecture is not enough for models with their own code or with arguments for loading them.
        can_build_model = (
            architecture
            and architecture["config"].get("model_type") in CONFIG_MAPPING
            and "auto_map" not in architecture["config"]
            and not pretrained_kwargs
        )
        if can_build_model and is_in_checkpoint(
            saved_weights_in_checkpoint, pretrained_model_name_or_path, architecture
        ):
            transformer = AutoModel.from_config(AutoConfig.for_model(**architecture["config"]))
        else:
            pretrained_kwargs = pretrained_kwargs or {}
            transformer, _ = load_pretrained_hf_model_with_hub_fallback(
                AutoModel, pretrained_model_name_or_path, **pretrained_kwargs
            )
        self._maybe_resize_token_embeddings(transformer, vocab_size)

        self.config = self._init_config(transformer, [], encoder_config)

        # Precompute the set of params that are included in the forward signature of the AutoModel implementation so
        # we can filter out unused params during the `forward` call.
        self.forward_kwargs = set(inspect.signature(transformer.forward).parameters.keys())

        self.transformer = self._wrap_transformer(transformer, adapter, trainable)
        self.reduce_output = reduce_output
        if self.reduce_output != "cls_pooled":
            self.reduce_sequence = SequenceReducer(
                reduce_mode=reduce_output, encoding_size=self.transformer.module.config.hidden_size
            )
        self.max_sequence_length = max_sequence_length

    def _maybe_resize_token_embeddings(self, transformer, vocab_size: int | None = None):
        """Overridden because AutoModel should use its own vocab size unless vocab size is explicitly specified."""
        if vocab_size is not None:
            transformer.resize_token_embeddings(vocab_size)
            self.vocab_size = vocab_size
        else:
            self.vocab_size = transformer.config.vocab_size

    def forward(self, inputs: torch.Tensor, mask: torch.Tensor | None = None) -> EncoderOutputDict:
        if mask is not None:
            mask = mask.to(torch.int32)

        # The forward signature of AutoModel is not consistent across implementations, so we need to make sure we're
        # only passing in params included in the forward signature.
        kwargs = {
            "input_ids": inputs,
            "attention_mask": mask,
            "token_type_ids": torch.zeros_like(inputs),
        }
        kwargs = {k: v for k, v in kwargs.items() if k in self.forward_kwargs}

        transformer_outputs = self.transformer.module(**kwargs)
        if self.reduce_output == "cls_pooled":
            hidden = _get_pooled_output(transformer_outputs)
        else:
            hidden = transformer_outputs["last_hidden_state"]
            hidden = self.reduce_sequence(hidden, mask=mask)
        return {ENCODER_OUTPUT: hidden}

    @staticmethod
    def get_schema_cls() -> type[BaseEncoderConfig]:
        return AutoTransformerConfig

    @property
    def input_shape(self) -> torch.Size:
        return torch.Size([self.max_sequence_length])

    @property
    def output_shape(self) -> torch.Size:
        if self.reduce_output is None:
            # TODO(justin): This may need to be conditioned on which AutoModel gets chosen.
            return torch.Size([self.max_sequence_length, self.transformer.module.config.hidden_size])
        if self.reduce_output == "concat":
            return torch.Size(
                [
                    self.max_sequence_length * self.transformer.module.config.hidden_size,
                ]
            )
        elif self.reduce_output == "concat":
            # add the -2 to account of start and end tokens.
            return torch.Size([self.transformer.module.config.hidden_size * (self.max_sequence_length - 2)])
        return torch.Size([self.transformer.module.config.hidden_size])

    @property
    def input_dtype(self) -> torch.dtype:
        return torch.int32


@DeveloperAPI
@register_encoder("tf_idf", [TEXT])
class TfIdfEncoder(Encoder):
    """TF-IDF (Term Frequency - Inverse Document Frequency) encoder.

    Classical sparse text representation that weights each token by its frequency in the
    document (TF) multiplied by its rarity across the corpus (IDF). Produces a fixed-size
    dense vector of size ``vocab_size``.

    Supports n-gram ranges via ``ngram_range`` (e.g., (1,2) for unigrams+bigrams) and
    document-frequency pruning via ``max_df`` / ``min_df``. These parameters are applied
    during preprocessing to build the vocabulary; at encoding time, this module uses the
    pre-computed IDF weights over the final vocabulary.

    Use when: you want a simple, non-neural baseline, or when training data is very small
    and pretrained transformers are overkill. No GPU required.

    Alternatives: Any HF encoder (BERT, DistilBERT, etc.) for contextual embeddings,
    AutoTransformer for pretrained representations.
    """

    def __init__(
        self,
        max_sequence_length: int,
        encoder_config=None,
        str2idf=None,
        vocab=None,
        vocab_size: int | None = None,
        ngram_range: tuple[int, int] = (1, 1),
        max_df: float = 1.0,
        min_df: int = 1,
        **kwargs,
    ):
        super().__init__()
        self.config = encoder_config
        self.max_sequence_length = max_sequence_length
        self.vocab_size = vocab_size
        self.ngram_range = tuple(ngram_range) if ngram_range is not None else (1, 1)
        self.max_df = max_df
        self.min_df = min_df

        logger.debug(f" {self.name}")

        # Convert mapping of token -> frequency to a dense array
        idf = np.zeros(vocab_size)
        for i, s in enumerate(vocab):
            idf[i] = str2idf[s]
        self.register_buffer("idf", torch.from_numpy(idf).float().unsqueeze(0))

    def forward(self, t: torch.Tensor, mask: torch.Tensor | None = None) -> EncoderOutputDict:
        # Compute the term frequency within each row
        tf = torch.stack([t_i.bincount(minlength=self.vocab_size) for t_i in torch.unbind(t.long())])

        # Normalize the term frequency by the number of tokens in each row
        tf = tf / tf.sum(dim=1).unsqueeze(-1)

        # Multiply the term frequency by the inverse document frequency
        tfidf = tf * self.idf

        return {ENCODER_OUTPUT: tfidf}

    @staticmethod
    def get_schema_cls() -> type[BaseEncoderConfig]:
        return TfIdfEncoderConfig

    @property
    def input_shape(self) -> torch.Size:
        return torch.Size([self.max_sequence_length])

    @property
    def output_shape(self) -> torch.Size:
        return torch.Size([self.vocab_size])

    def get_embedding_layer(self) -> nn.Module:
        return self


@DeveloperAPI
@register_encoder("llm", [TEXT])
class LLMEncoder(Encoder):
    """Large Language Model encoder for ECD (Encoder-Combiner-Decoder) architectures.

    Loads a causal language model (e.g., Llama, Mistral, Phi) and uses its last hidden state
    as text representations. Supports PEFT adapters (LoRA, IA3, AdaLoRA) for parameter-efficient
    fine-tuning and quantization (4-bit, 8-bit) for reduced memory usage.

    Use when: you want to use a modern decoder-only LLM as a text encoder within Ludwig's ECD
    framework, especially with adapter-based fine-tuning.

    Alternatives: AutoTransformer (encoder-only HF models), named encoders (BERT, RoBERTa, etc.)
    for smaller, bidirectional models.
    """

    # Per-adapter type prefixes for parameter names in the state dict, taken from
    # https://github.com/huggingface/peft/blob/0f1e9091cc975eb5458cc163bf1843a34fb42b76/src/peft/utils/save_and_load.py#L173C9-L180
    ADAPTER_PARAM_NAME_PREFIX = {
        "adalora": "lora_",
        "ia3": "ia3_",
        "lora": "lora_",
    }

    def __init__(self, encoder_config: LLMEncoderConfig = None, **kwargs):
        super().__init__()
        self.register_load_state_dict_post_hook(self.remove_missing_non_adapter_keys)

        self.config = encoder_config

        self.adapter_is_initialized = False

        self.model_name = self.config.base_model
        self.model_config = AutoConfig.from_pretrained(self.config.base_model)

        self.model = load_pretrained_from_config(self.config, model_config=self.model_config)
        self.curr_device = next(self.model.parameters()).device
        logger.info("Done.")

        self.context_len = get_context_len(self.model_config)

        # When merging input IDs and target IDs for LLM fine-tuning, we want to make sure that the merged tensor is
        # not longer than the global maximum sequence length. This is provided in the preprocessing config. We never
        # want to exceed the maximum possible context length so we also check for that.
        #
        # If the model uses RoPE scaling (e.g., YaRN, Linear, Dynamic NTK), adjust the effective context length
        # by the scaling factor so we can use the extended context window.
        effective_context_len = self.context_len
        rope_scaling = getattr(self.model_config, "rope_scaling", None)
        if rope_scaling and isinstance(rope_scaling, dict):
            scaling_factor = rope_scaling.get("factor", 1.0)
            effective_context_len = int(effective_context_len * scaling_factor)
            logger.info(
                f"Adjusted effective context length to {effective_context_len} "
                f"using RoPE scaling factor {scaling_factor} (base context_len={self.context_len})"
            )

        if self.config.max_sequence_length:
            max_sequence_length = self.config.max_sequence_length
            self.max_sequence_length = (
                max_sequence_length if max_sequence_length <= effective_context_len else effective_context_len
            )
        else:
            self.max_sequence_length = effective_context_len

        # Initialize tokenizer
        self.tokenizer = HFTokenizer(self.config.base_model).tokenizer

        self.attention_masks = None

        clear_data_cache()

        # Because we use the last hidden state as encoder output rather than the logits, the final module of the model
        # has input pass through but no gradient update in the backward pass. This can lead to a distributed training
        # error. Freezing the module prevents this. This is done at initialization to prevent "unused parameters" errors
        # from happening when the encoder is used before `prepare_for_training` is called, for example during batch
        # size tuning.
        out_module = list(self.model.modules())[-1]
        out_module.requires_grad_(requires_grad=False)

    @staticmethod
    def get_schema_cls() -> type[BaseEncoderConfig]:
        return LLMEncoderConfig

    @property
    def input_shape(self) -> torch.Size:
        return torch.Size([self.max_sequence_length])

    @property
    def output_shape(self) -> torch.Size:
        return torch.Size([self.max_sequence_length, self.model_config.hidden_size])

    def get_embedding_layer(self) -> nn.Module:
        return self

    def initialize_adapter(self):
        """If an adapter config is provided, we want to wrap the model with a PEFT model for fine-tuning."""
        if self.config.adapter:
            self.model = initialize_adapter(self.model, self.config)

            logger.info("==================================================")
            logger.info("Trainable Parameter Summary For LLM Encoder Fine-Tuning")
            logger.info(f"Fine-tuning with adapter: {self.config.adapter.type}")
            self.model.print_trainable_parameters()
            logger.info("==================================================")

            self.adapter_is_initialized = True

    def prepare_for_training(self):
        if self.config.quantization:
            self.prepare_for_quantized_training()
        self.initialize_adapter()

    def resume_from_checkpoint(self, checkpoint_path: str):
        """Resume training from a checkpoint, handling quantized + adapter models correctly.

        When resuming a quantized model with adapters, we cannot simply load the full state dict
        because quantization changes parameter dtypes/shapes. Instead, the correct flow is:
        1. The base model is already loaded with quantization (done in __init__).
        2. Prepare for quantized training (cast non-quantized layers to float32, freeze base).
        3. Re-initialize the PEFT adapter on top of the quantized base.
        4. Load only the adapter weights from the checkpoint.

        When resuming a quantized model without an adapter, the quantized base weights cannot be
        restored from a standard state dict (bitsandbytes quantization is applied at load time).
        The model is already correctly quantized from __init__; we only need to prepare it for
        training. No weights need loading from the checkpoint because the base model weights are
        always re-quantized from the pretrained HuggingFace checkpoint.

        For non-quantized models, standard state_dict loading works via Ludwig's default mechanism.
        """
        import os

        if self.config.quantization and self.config.adapter:
            logger.info("Resuming quantized adapter model from checkpoint.")

            # Step 1: Prepare quantized base model for training (freeze + cast).
            # prepare_for_quantized_training is idempotent, so safe to call on every resume.
            if not self.adapter_is_initialized:
                self.prepare_for_quantized_training()

            # Step 2: Initialize adapter on quantized base if not already done
            if not self.adapter_is_initialized:
                self.initialize_adapter()

            # Step 3: Load adapter weights from checkpoint
            adapter_type_prefix = self.ADAPTER_PARAM_NAME_PREFIX.get(self.config.adapter.type, "")
            checkpoint_file = os.path.join(checkpoint_path, "model", "model_weights")
            if os.path.exists(checkpoint_file):
                checkpoint_sd = torch.load(checkpoint_file, map_location="cpu", weights_only=True)
                adapter_sd = {k: v for k, v in checkpoint_sd.items() if adapter_type_prefix in k}
                if adapter_sd:
                    from peft.utils.save_and_load import set_peft_model_state_dict

                    set_peft_model_state_dict(self.model, adapter_sd)
                    logger.info(f"Loaded {len(adapter_sd)} adapter weight tensors from checkpoint.")
                else:
                    logger.warning(
                        "No adapter weights found in checkpoint. The model will start with freshly initialized "
                        "adapter weights on top of the quantized base model."
                    )
            else:
                logger.warning(f"Checkpoint file not found at {checkpoint_file}. Starting with fresh adapter weights.")
        elif self.config.quantization and not self.config.adapter:
            # Quantized model without adapter: bitsandbytes quantization is applied at load time
            # in __init__, so the base weights cannot be restored from a standard state dict.
            # The model is already correctly quantized; we only need to prepare it for training.
            logger.info(
                "Resuming quantized model (no adapter) from checkpoint. "
                "Base model weights are always loaded fresh from the pretrained HuggingFace checkpoint; "
                "no weight restoration from Ludwig checkpoint is needed."
            )
            self.prepare_for_quantized_training()
        else:
            # Non-quantized case: standard state_dict loading is handled by Ludwig's trainer
            logger.info("Resuming from checkpoint (non-quantized path).")
            if not self.adapter_is_initialized:
                self.prepare_for_training()

    def prepare_for_quantized_training(self):
        from peft import prepare_model_for_kbit_training

        self.model = prepare_model_for_kbit_training(self.model, use_gradient_checkpointing=False)

    def forward(self, inputs: torch.Tensor, mask: torch.Tensor | None = None):
        # Get the hidden state of the last layer and return it as the text encoding
        model_outputs = self.model(input_ids=inputs, output_hidden_states=True).hidden_states[-1]

        return {ENCODER_OUTPUT: model_outputs.type(torch.float32)}

    def _save_to_state_dict(self, destination: dict, prefix: str, keep_vars: bool):
        # This is called by `torch.nn.Module.state_dict()` under the hood. `state_dict()` does additional work to
        # prep the dictionary, get submodule state, and run hooks. Overriding this method only impacts the
        # contents of the state_dict.
        # The three args to this method are supplied by Module.state_dict
        # https://github.com/pytorch/pytorch/blob/8739d1e3f9b08f4282fe79fc8dacd781d16913ff/torch/nn/modules/module.py#L1824
        if self.config.adapter and self.adapter_is_initialized:
            # get_peft_model_state_dict geneates a state dict that only contains the adapter weights
            from peft.utils.save_and_load import get_peft_model_state_dict

            sd = get_peft_model_state_dict(self.model)
            destination.update(sd)

        else:
            super()._save_to_state_dict(destination, prefix=prefix, keep_vars=keep_vars)

    def state_dict(self, *args, destination=None, prefix="", keep_vars=False):
        destination = super().state_dict(destination=destination, prefix=prefix, keep_vars=keep_vars)

        if self.config.adapter and self.adapter_is_initialized:
            adapter_type_prefix = self.ADAPTER_PARAM_NAME_PREFIX[self.config.adapter.type]
            exclude_model_keys = [k for k in destination if adapter_type_prefix not in k]

            for k in exclude_model_keys:
                del destination[k]

        return destination

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        # Call this first to make sure torch can do its usual load. In the adapter case, this should essentially be a
        # no-op, but the adapter weights will be collected in `unexpected_keys` because PEFT changes the parameter
        # names under the hood.

        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

        if self.config.adapter and self.adapter_is_initialized:
            # When using an adapter, only the adapter weights are saved, and so we only want to load those weights.
            # Under the hood, PEFT alters the names of the parameters, which leads to an "unexpected keys" error when
            # using strict mode. This block uses PEFT's version of `load_state_dict` to handle loading in weights.
            from peft.utils.save_and_load import set_peft_model_state_dict

            adapter_type_prefix = self.ADAPTER_PARAM_NAME_PREFIX[self.config.adapter.type]
            peft_model_state_dict = {k: v for k, v in state_dict.items() if adapter_type_prefix in k}
            set_peft_model_state_dict(self.model, peft_model_state_dict)

    def remove_missing_non_adapter_keys(self, module, incompatible_keys):
        """Update the missing and unexpected keys lists to reflect custom adapter state load logic.

        This method should never return anything unless the underlying torch hook logic is updated. Any changes to the
        lists in `incompatible_keys` must be made in-place.

        Args:
            module: The torch module with newly loaded state
            incompatible_keys: A tuple with the lists of missing and unexpected keys that were recorded while loading
        """
        # If no adapter was used, `LLMEncoder.load_state_dict` should use the default `torch.Module.load_state_dict`
        # code path to load weights and no modification should be necessary.
        if self.config.adapter and self.adapter_is_initialized:
            adapter_type_prefix = self.ADAPTER_PARAM_NAME_PREFIX[self.config.adapter.type]
            missing_keys, unexpected_keys = incompatible_keys

            # The state dict uses fully qualified parameter names, but this function does not have access to the
            # fully qualified names or a prefix to recreate them. Iterate over the missing keys and greedily select the
            # first non-adapter key that shares a suffix with a model parameter name.
            sample_missing_key = ""
            sample_model_key = ""
            for k in missing_keys:
                # Exclude any adapter weight--those should not be missing. Let torch handle that downstream.
                if adapter_type_prefix not in k:
                    sample_model_keys = [p for p, _ in self.named_parameters() if p in k]
                    if sample_model_keys:
                        sample_model_key = sample_model_keys[0]
                        sample_missing_key = k
                        break
            sd_prefix = sample_missing_key.replace(sample_model_key, "")

            # When loading the adapter weights in strict mode, torch will register the base model weights as missing
            # from the state dict and raise an exception. The base model weights are intended to be excluded, so the
            # missing_keys list is updated post-load to avoid the error.
            for k, _ in self.named_parameters():
                full_name = f"{sd_prefix}{k}"
                if full_name in missing_keys and adapter_type_prefix not in full_name:
                    missing_keys.remove(full_name)

            # peft changes the adapter parameter names under the hood to include the adapter name. When retreiving the
            # adapter state dict, however, the name is not included. This causes the adpater weights to be recorded as
            # unexpected parameters. `LLMEncoder._load_from_state_dict` loads the adapter parameters using a peft
            # utility that accounts for the updated names, so here we remove any adapter parameters from the unexpected
            # keys list to avoid errors.
            from peft.utils.save_and_load import get_peft_model_state_dict

            sd = get_peft_model_state_dict(self.model)
            for k in sd:
                if k in unexpected_keys:
                    unexpected_keys.remove(k)
