import pytest
import torch

from ludwig.constants import ENCODER_OUTPUT, ENCODER_OUTPUT_STATE, HIDDEN, LOGITS, PREDICTIONS
from ludwig.decoders.image_decoders import FPNDecoder, SegFormerDecoder, UNetDecoder
from ludwig.encoders.image.base import UNetEncoder
from ludwig.utils.misc_utils import set_random_seed
from tests.integration_tests.parameter_update_utils import check_module_parameters_updated

RANDOM_SEED = 1919


@pytest.mark.parametrize("height,width,num_channels,num_classes", [(224, 224, 1, 2), (224, 224, 3, 8)])
@pytest.mark.parametrize("batch_size", [4, 1])
def test_unet_decoder(height, width, num_channels, num_classes, batch_size):
    # make repeatable
    set_random_seed(RANDOM_SEED)

    unet_encoder = UNetEncoder(height=height, width=width, num_channels=num_channels)
    inputs = torch.rand(batch_size, num_channels, height, width)
    encoder_outputs = unet_encoder(inputs)
    assert encoder_outputs[ENCODER_OUTPUT].shape[1:] == unet_encoder.output_shape
    assert len(encoder_outputs[ENCODER_OUTPUT_STATE]) == 4

    hidden = torch.reshape(encoder_outputs[ENCODER_OUTPUT], [batch_size, -1])

    unet_decoder = UNetDecoder(hidden.size(dim=1), height, width, 1, num_classes)
    combiner_outputs = {
        HIDDEN: hidden,
        ENCODER_OUTPUT_STATE: encoder_outputs[ENCODER_OUTPUT_STATE].copy(),  # create a copy
    }

    output = unet_decoder(combiner_outputs, target=None)

    assert list(output[LOGITS].size()) == [batch_size, num_classes, height, width]

    # check for parameter updating
    target = torch.randn(output[LOGITS].shape)
    combiner_outputs[ENCODER_OUTPUT_STATE] = encoder_outputs[ENCODER_OUTPUT_STATE]  # restore state
    fpc, tpc, upc, not_updated = check_module_parameters_updated(unet_decoder, (combiner_outputs, None), target)
    assert upc == tpc, f"Failed to update parameters. Parameters not updated: {not_updated}"


@pytest.mark.parametrize("height,width", [(64, 64), (32, 48), (8, 20)])
@pytest.mark.parametrize("feature_map_size", [1, 4, 16])
@pytest.mark.parametrize("num_classes", [2, 5])
def test_segformer_decoder(height, width, feature_map_size, num_classes):
    set_random_seed(RANDOM_SEED)
    decoder = SegFormerDecoder(
        input_size=24,
        height=height,
        width=width,
        num_classes=num_classes,
        hidden_size=8,
        feature_map_size=feature_map_size,
    )
    combiner_outputs = {HIDDEN: torch.randn(4, 24)}

    output = decoder(combiner_outputs, target=None)

    assert output[LOGITS].shape == (4, num_classes, height, width)
    assert output[PREDICTIONS].shape == (4, *decoder.output_shape)
    target = torch.randn(output[LOGITS].shape)
    fpc, tpc, upc, not_updated = check_module_parameters_updated(decoder, (combiner_outputs, None), target)
    assert upc == tpc, f"Failed to update parameters. Parameters not updated: {not_updated}"


@pytest.mark.parametrize(
    "decoder_class,parameters", [(SegFormerDecoder, {"hidden_size": 16}), (FPNDecoder, {"num_channels": 16})]
)
def test_decoders_learn_where_the_segments_are(decoder_class, parameters):
    """A single fixed mask cannot match all four inputs."""
    set_random_seed(RANDOM_SEED)
    decoder = decoder_class(input_size=8, height=32, width=32, num_classes=2, **parameters)
    combiner_outputs = {HIDDEN: torch.randn(4, 8)}
    borders = torch.tensor([4, 12, 20, 28])
    target = (torch.arange(32) >= borders[:, None]).long()[:, None].expand(4, 32, 32)
    optimizer = torch.optim.Adam(decoder.parameters(), lr=0.01)
    for _ in range(100):
        optimizer.zero_grad()
        torch.nn.functional.cross_entropy(decoder(combiner_outputs, target=None)[LOGITS], target).backward()
        optimizer.step()

    predictions = decoder.eval()({HIDDEN: combiner_outputs[HIDDEN].flip(0)}, target=None)[PREDICTIONS]

    assert (predictions == target.flip(0)).float().mean() > 0.95


def test_segformer_classifies_before_upsampling():
    decoder = SegFormerDecoder(input_size=8, height=32, width=48, num_classes=2, hidden_size=16).eval()
    hidden = torch.randn(2, 8)
    grids = []
    decoder.classifier.register_forward_pre_hook(lambda module, args: grids.append(args[0].shape[-2:]))
    logits = decoder({HIDDEN: hidden}, target=None)[LOGITS]
    assert grids == [(8, 8)]
    features = decoder.mlp(hidden).reshape(2, 16, 8, 8)
    expanded = torch.nn.functional.interpolate(features, size=(32, 48), mode="bilinear", align_corners=False)
    torch.testing.assert_close(logits, decoder.classifier(expanded))
