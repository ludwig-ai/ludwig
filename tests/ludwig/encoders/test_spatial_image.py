import pytest
import torch

from ludwig.constants import ENCODER_OUTPUT, ENCODER_OUTPUT_STATE, SPATIAL_FEATURES
from ludwig.encoders.image.base import MLPMixerEncoder, UNetEncoder
from ludwig.encoders.image.pretrained import CLIPImageEncoder, DINOv2ImageEncoder, SigLIPImageEncoder
from ludwig.models.ecd import ECD
from ludwig.schema.model_types.ecd import ECDModelConfig


@pytest.mark.parametrize("multiple", [False, True])
def test_spatial_ecd(multiple):
    config = ECDModelConfig.from_dict(
        {
            "input_features": [
                {
                    "name": "photo",
                    "type": "image",
                    "encoder": {
                        "type": "stacked_cnn",
                        "height": 32,
                        "width": 48,
                        "num_channels": 3,
                        "reduce_output": None,
                    },
                }
            ],
            "output_features": [
                {
                    "name": "mask",
                    "type": "image",
                    "decoder": {"type": "segformer", "height": 32, "width": 48, "num_classes": 2, "hidden_size": 8},
                }
            ],
            "combiner": {"type": "concat", "num_fc_layers": 0},
        }
    )
    inputs = {}
    if multiple:
        data = config.to_dict()
        data["input_features"].append({**data["input_features"][0], "name": "other", "column": "other"})
        with pytest.raises(ValueError, match="spatial_input"):
            ECD(ECDModelConfig.from_dict(data))
        data["output_features"][0]["decoder"]["spatial_input"] = "photo"
        config = ECDModelConfig.from_dict(data)
        inputs["other"] = torch.randn(2, 3, 32, 48)
    model = ECD(config).eval()
    x = torch.randn(2, 3, 32, 48, requires_grad=True)
    inputs = {"photo": x, **inputs}
    y = model(inputs)["mask::logits"]
    assert y.shape == (2, 2, 32, 48)
    y.square().mean().backward()
    assert x.grad.abs().sum() > 0
    restored = ECD(ECDModelConfig.from_dict(config.to_dict())).eval()
    restored.load_state_dict(model.state_dict())
    torch.testing.assert_close(y, restored(inputs)["mask::logits"])


@pytest.mark.parametrize("cls", [DINOv2ImageEncoder, CLIPImageEncoder, SigLIPImageEncoder])
def test_patch_backbones(cls):
    name = "tiny-local-model"
    architecture = {
        "model_name": name,
        "config": dict(
            image_size=56,
            patch_size=14,
            hidden_size=24,
            intermediate_size=48,
            num_hidden_layers=1,
            num_attention_heads=3,
        ),
    }
    encoder = cls(
        pretrained_model_name_or_path=name, use_pretrained=False, architecture=architecture, reduce_output=None
    )
    pixels = torch.randn(2, 3, 56, 84, requires_grad=True)
    outputs = encoder(pixels)
    grid = outputs[SPATIAL_FEATURES]
    assert grid.shape == (2, 24, 4, 6 if cls == DINOv2ImageEncoder else 4)
    torch.testing.assert_close(outputs[ENCODER_OUTPUT], grid.mean((2, 3)))
    grid.square().mean().backward()
    assert pixels.grad.abs().sum() > 0


@pytest.mark.parametrize("cls", [MLPMixerEncoder, UNetEncoder])
def test_image_reductions(cls):
    model = cls(height=32, width=48, num_channels=3, reduce_output=None, num_layers=1, embed_size=16).eval()
    x = torch.rand(2, 3, 32, 48)
    outputs = model(x)
    grid = outputs[SPATIAL_FEATURES]
    assert grid.shape == (2, *model.output_shape, 2, 3)
    if cls == UNetEncoder:
        assert len(outputs[ENCODER_OUTPUT_STATE]) == 4
    for mode in ("mean", "max"):
        model.reduce_output = mode
        result = model(x)
        assert SPATIAL_FEATURES not in result
        expected = grid.mean((2, 3)) if mode == "mean" else grid.amax((2, 3))
        torch.testing.assert_close(result[ENCODER_OUTPUT], expected)


@pytest.mark.parametrize(
    "family,variant", [("resnet", 18), ("googlenet", "base"), ("inceptionv3", "base"), ("maxvit", "t")]
)
def test_torchvision_spatial(family, variant):
    from ludwig.encoders.registry import get_encoder_cls

    model = get_encoder_cls("image", family)(model_variant=variant, use_pretrained=False, reduce_output=None).eval()
    shape = model.input_shape if family == "maxvit" else (3, 96, 128)
    grid = model(torch.rand(2, *shape))[SPATIAL_FEATURES]
    assert grid.shape[:2] == (2, *model.output_shape)
    assert grid.size(3) >= grid.size(2) > 0


@pytest.mark.parametrize(
    "name,grid_size",
    [("resnet18", (2, 3)), ("vit_tiny_patch16_224", (14, 14)), ("swin_tiny_patch4_window7_224", (7, 7))],
)
def test_timm_spatial(name, grid_size):
    pytest.importorskip("timm")
    from ludwig.encoders.image.timm import TimmEncoder

    model = TimmEncoder(model_name=name, use_pretrained=False, reduce_output=None).eval()
    shape = (3, 64, 96) if name == "resnet18" else model.input_shape
    grid = model(torch.rand(2, *shape))[SPATIAL_FEATURES]
    assert grid.shape == (2, *model.output_shape, *grid_size)


def test_dinov2_segmentation_uses_patch_positions():
    config = ECDModelConfig.from_dict(
        {
            "input_features": [
                {
                    "name": "photo",
                    "type": "image",
                    "encoder": {
                        "type": "dinov2",
                        "use_pretrained": False,
                        "reduce_output": None,
                        "pretrained_model_name_or_path": "tiny",
                        "architecture": {
                            "model_name": "tiny",
                            "config": {
                                "image_size": 56,
                                "patch_size": 14,
                                "hidden_size": 24,
                                "intermediate_size": 48,
                                "num_hidden_layers": 1,
                                "num_attention_heads": 3,
                            },
                        },
                    },
                }
            ],
            "output_features": [
                {
                    "name": "mask",
                    "type": "image",
                    "decoder": {"type": "segformer", "height": 56, "width": 84, "num_classes": 2, "hidden_size": 8},
                }
            ],
            "combiner": {"type": "concat", "num_fc_layers": 0},
        }
    )
    saved = config.to_dict()
    assert saved["input_features"][0]["encoder"]["reduce_output"] is None
    legacy = config.to_dict()
    del legacy["input_features"][0]["encoder"]["reduce_output"]
    pooled = ECD(ECDModelConfig.from_dict(legacy)).eval()
    pixels = torch.rand(2, 3, 56, 84)
    assert SPATIAL_FEATURES not in pooled.encode({"photo": pixels})["photo"]
    assert pooled({"photo": pixels})["mask::logits"].shape == (2, 2, 56, 84)

    model = ECD(config).eval()
    encoded = model.encode({"photo": pixels})
    grid = encoded["photo"][SPATIAL_FEATURES]
    assert grid.shape == (2, 24, 4, 6)
    # Changing patch order while keeping the global vector fixed must move the predictions.
    scores = model.decode(model.combine(encoded), None, None)["mask::logits"]
    encoded["photo"][SPATIAL_FEATURES] = grid.flip(-1)
    flipped = model.decode(model.combine(encoded), None, None)["mask::logits"]
    assert not torch.allclose(scores, flipped)
    torch.testing.assert_close(scores.flip(-1), flipped, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("avg_pool", [False, True])
def test_mixer_legacy_pooling(avg_pool):
    encoder = MLPMixerEncoder(height=32, width=48, num_channels=3, num_layers=1, embed_size=16, avg_pool=avg_pool)
    result = encoder(torch.randn(2, 3, 32, 48))
    assert SPATIAL_FEATURES not in result
    assert result[ENCODER_OUTPUT].shape == ((2, 16) if avg_pool else (2, 6, 16))


def test_unet_spatial_bottleneck_preserves_batch():
    config = ECDModelConfig.from_dict(
        {
            "input_features": [
                {
                    "name": "photo",
                    "type": "image",
                    "encoder": {"type": "unet", "height": 32, "width": 48, "num_channels": 3, "reduce_output": None},
                }
            ],
            "output_features": [
                {
                    "name": "mask",
                    "type": "image",
                    "decoder": {"type": "unet", "height": 32, "width": 48, "num_classes": 2},
                }
            ],
            "combiner": {"type": "concat", "num_fc_layers": 0, "flatten_inputs": True},
        }
    )
    model = ECD(config).eval()
    with torch.no_grad():
        pixels = torch.rand(2, 3, 32, 48)
        batched = model({"photo": pixels})["mask::logits"]
        assert batched.shape == (2, 2, 32, 48)
        for i in range(2):
            single = model({"photo": pixels[i : i + 1]})["mask::logits"]
            torch.testing.assert_close(batched[i : i + 1], single)
