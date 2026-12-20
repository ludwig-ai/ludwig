"""Tests for torchao post-training quantization and quantization-aware training."""

import pytest
import torch

from ludwig.utils.quantization import convert_qat_model, prepare_qat_model, quantize_model

pytest.importorskip("torchao")

QAT_MODES = ["int4_weight_only", "int8_weight_only", "int8_dynamic"]


def _tiny_model() -> torch.nn.Sequential:
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(64, 64))


@pytest.mark.parametrize("quantization_type", ["int4_weight_only", "int8_weight_only", "int8_dynamic", "float8"])
def test_quantize_model_runs_forward(quantization_type):
    model = _tiny_model()
    inputs = torch.randn(2, 64)

    quantize_model(model, quantization_type)

    assert model(inputs).shape == (2, 64)


@pytest.mark.parametrize("quantization_type", QAT_MODES)
def test_prepare_qat_model_inserts_fake_quantization(quantization_type):
    model = _tiny_model()
    inputs = torch.randn(2, 64)
    unquantized_outputs = model(inputs)

    prepare_qat_model(model, quantization_type, group_size=32)

    assert type(model[0]) is not torch.nn.Linear, "the Linear layer should be swapped for a fake-quantized one"
    fake_quantized_outputs = model(inputs)
    assert fake_quantized_outputs.shape == unquantized_outputs.shape
    assert not torch.equal(fake_quantized_outputs, unquantized_outputs)


@pytest.mark.parametrize("quantization_type", QAT_MODES)
def test_convert_qat_model_removes_fake_quantization(quantization_type):
    model = _tiny_model()
    inputs = torch.randn(2, 64)
    prepare_qat_model(model, quantization_type, group_size=32)

    convert_qat_model(model, quantization_type)

    assert type(model[0]) is torch.nn.Linear
    assert model(inputs).shape == (2, 64)


def test_qat_rejects_float8():
    with pytest.raises(ValueError, match="QAT is not supported for quantization mode 'float8'"):
        prepare_qat_model(_tiny_model(), "float8")


class _TinyProjection(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(64, 64)

    def forward(self, inputs):
        return self.proj(inputs)


@pytest.mark.parametrize("quantization_type", ["int8_weight_only", "int8_dynamic"])
def test_quantization_leaves_peft_adapter_weights_saveable(tmp_path, quantization_type):
    """The base Linear is quantized, the LoRA projections stay plain tensors, and PEFT can save them."""
    peft = pytest.importorskip("peft")
    torch.manual_seed(0)
    model = peft.get_peft_model(_TinyProjection(), peft.LoraConfig(r=4, lora_alpha=8, target_modules=["proj"]))

    quantize_model(model, quantization_type)

    base_weight = model.base_model.model.proj.base_layer.weight
    assert type(base_weight) is not torch.nn.Parameter, "the base layer should hold a quantized tensor"
    for name, parameter in model.named_parameters():
        if "lora_" in name:
            assert type(parameter.data) is torch.Tensor, f"{name} should not be quantized"
    model.save_pretrained(tmp_path)
