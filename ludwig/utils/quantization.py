"""PyTorch-native quantization via torchao.

Provides int4, int8, and float8 weight quantization without requiring
bitsandbytes. Exposes three operations:

* :func:`quantize_model` — post-training quantization (PTQ). Call on a trained
  fp16/bf16/fp32 model to produce a quantized model.
* :func:`prepare_qat_model` — insert fake-quant observers before training
  (quantization-aware training). Train as usual in the target low-precision
  regime.
* :func:`convert_qat_model` — after QAT training, convert the observed model
  to actually-quantized weights for inference.

Usage in Ludwig config (Post-training quantization / PTQ):

    quantization:
      backend: torchao
      mode: int4_weight_only    # or int8_weight_only, int8_dynamic, float8

Usage in Ludwig config (Quantization-aware training / QAT):

    quantization:
      backend: torchao
      mode: int4_weight_only
      qat: true
"""

import logging

import torch

logger = logging.getLogger(__name__)


# Canonical mode list. Keep in sync with ``_TORCHAO_MODES`` in ``ludwig/schema/llms/quantization.py``.
_VALID_MODES = ("int4_weight_only", "int8_weight_only", "int8_dynamic", "float8")


def _import_torchao_ptq():
    """Import torchao's PTQ API or raise a clear error if torchao is missing.

    Uses the ``*Config`` classes, which torchao has offered since 0.9 and which replaced the
    lowercase helpers (``int4_weight_only`` etc.) that later releases removed.
    """
    try:
        from torchao.quantization import (
            Float8WeightOnlyConfig,
            Int4WeightOnlyConfig,
            Int8DynamicActivationInt8WeightConfig,
            Int8WeightOnlyConfig,
            quantize_,
        )
    except ImportError as exc:
        raise ImportError(
            "torchao is required for the 'torchao' quantization backend. "
            "Install with: pip install 'ludwig[llm]' or pip install torchao."
        ) from exc

    return quantize_, {
        "int4_weight_only": Int4WeightOnlyConfig,
        "int8_weight_only": Int8WeightOnlyConfig,
        "int8_dynamic": Int8DynamicActivationInt8WeightConfig,
        "float8": Float8WeightOnlyConfig,
    }


def _import_torchao_qat():
    """Import torchao's QAT API or raise a clear error if torchao is missing."""
    try:
        from torchao.quantization.qat import IntxFakeQuantizeConfig, QATConfig
    except ImportError as exc:
        raise ImportError(
            "torchao QAT is required for `quantization.qat: true`. "
            "Install torchao >= 0.17 with: pip install 'ludwig[llm]'."
        ) from exc

    return QATConfig, IntxFakeQuantizeConfig


def _base_model_linear_filter(model: torch.nn.Module):
    """Build a torchao ``filter_fn`` that quantizes the base model's Linear layers but not PEFT adapter layers.

    torchao's default filter picks every ``nn.Linear``, which includes the adapter's own projections
    (``lora_A``, ``lora_B``, ...). Quantizing those turns the trainable adapter weights into quantized
    tensor subclasses that PEFT cannot save. The base layer a PEFT tuner layer wraps is still quantized.

    Args:
        model: The model about to be quantized, with or without PEFT adapters.

    Returns:
        A ``filter_fn(module, fully_qualified_name) -> bool`` for ``torchao.quantization.quantize_``.

    Example:
        >>> model = torch.nn.Sequential(torch.nn.Linear(4, 4))
        >>> _base_model_linear_filter(model)(model[0], "0")
        True
    """
    adapter_module_ids = set()
    try:
        from peft.tuners.tuners_utils import BaseTunerLayer
    except ImportError:
        # Without peft installed the model cannot contain PEFT adapter layers, so there is nothing to skip.
        BaseTunerLayer = None
    if BaseTunerLayer is not None:
        for module in model.modules():
            if isinstance(module, BaseTunerLayer):
                base_layer = module.get_base_layer()
                adapter_module_ids.update(
                    id(submodule)
                    for submodule in module.modules()
                    if submodule is not module and submodule is not base_layer
                )

    def filter_fn(module: torch.nn.Module, fully_qualified_name: str) -> bool:
        return isinstance(module, torch.nn.Linear) and id(module) not in adapter_module_ids

    return filter_fn


def _validate_mode(mode: str) -> None:
    if mode not in _VALID_MODES:
        raise ValueError(f"Unknown quantization mode '{mode}'. Options: {list(_VALID_MODES)}")


def quantize_model(model, quantization_type: str):
    """Apply torchao post-training quantization (PTQ) to ``model`` in-place.

    Args:
        model: PyTorch model to quantize.
        quantization_type: One of :data:`_VALID_MODES`.

    Returns:
        The quantized model (modified in-place).
    """
    _validate_mode(quantization_type)
    quantize_, config_map = _import_torchao_ptq()
    logger.info("Applying %s quantization via torchao (PTQ)", quantization_type)
    quantize_(model, config_map[quantization_type](), filter_fn=_base_model_linear_filter(model))
    logger.info("Quantization complete")
    return model


def _qat_bit_width(mode: str) -> int:
    if mode.startswith("int4"):
        return 4
    if mode.startswith("int8"):
        return 8
    # float8 isn't a standard IntXQAT path; reject explicitly rather than silently quantize wrong.
    raise ValueError(
        f"QAT is not supported for quantization mode '{mode}'. "
        f"Use PTQ (qat: false) for 'float8', or pick an int4/int8 mode for QAT."
    )


def prepare_qat_model(model, quantization_type: str, group_size: int = 32):
    """Insert fake-quant observers into ``model`` for quantization-aware training.

    Call this once on the unquantized model **before** training starts. Ludwig's
    ``LLM.prepare_for_training`` handles this automatically when
    ``quantization.qat: true`` is set in the user's config.

    After training completes, call :func:`convert_qat_model` to convert the
    observed model to actually-quantized weights for inference / export.

    Args:
        model: PyTorch model to prepare for QAT.
        quantization_type: One of :data:`_VALID_MODES` (int4/int8 only; float8
            is PTQ-only in torchao).
        group_size: Group size for per-group weight quantization. 32 is a sane
            default for small / medium LMs.

    Returns:
        The model modified in-place with fake-quant observers inserted.
    """
    _validate_mode(quantization_type)
    QATConfig, IntxFakeQuantizeConfig = _import_torchao_qat()
    quantize_, _ = _import_torchao_ptq()

    bit_width = _qat_bit_width(quantization_type)
    weight_config = IntxFakeQuantizeConfig(getattr(torch, f"int{bit_width}"), group_size=group_size)
    activation_config = None
    if quantization_type == "int8_dynamic":
        # Dynamic activation quantization computes a scale per token at runtime, matching the int8_dynamic PTQ mode.
        activation_config = IntxFakeQuantizeConfig(torch.int8, "per_token", is_symmetric=False)

    logger.info("Preparing model for QAT via torchao (%s, group_size=%d)", quantization_type, group_size)
    quantize_(
        model,
        QATConfig(activation_config=activation_config, weight_config=weight_config, step="prepare"),
        filter_fn=_base_model_linear_filter(model),
    )
    return model


def convert_qat_model(model, quantization_type: str):
    """Convert a QAT-prepared model to actually-quantized weights.

    Call after QAT training finishes — typically from the LLM save / export path.
    Undoes the fake-quant observers inserted by :func:`prepare_qat_model` and replaces
    them with real quantized tensors matching the original ``quantization_type``.

    Args:
        model: Model previously prepared via :func:`prepare_qat_model`.
        quantization_type: The same mode that was passed to ``prepare_qat_model``.

    Returns:
        The model modified in-place.
    """
    _validate_mode(quantization_type)
    QATConfig, _ = _import_torchao_qat()
    quantize_, config_map = _import_torchao_ptq()

    logger.info("Converting QAT-prepared model to %s quantized weights", quantization_type)
    # First strip the fake-quant observers back to plain Linear...
    quantize_(model, QATConfig(step="convert"))
    # ...then apply real PTQ to get the final quantized tensors, leaving any PEFT adapter layers trainable and saveable.
    quantize_(model, config_map[quantization_type](), filter_fn=_base_model_linear_filter(model))
    return model
