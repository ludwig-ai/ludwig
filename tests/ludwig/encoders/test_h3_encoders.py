import logging

import pytest
import torch

from ludwig.constants import ENCODER_OUTPUT
from ludwig.encoders import h3_encoders
from ludwig.utils.misc_utils import set_random_seed
from ludwig.utils.torch_utils import get_torch_device
from tests.integration_tests.parameter_update_utils import check_module_parameters_updated

RANDOM_SEED = 1919
DEVICE = get_torch_device()

logger = logging.getLogger(__name__)


def test_h3_embed():
    # make repeatable
    set_random_seed(RANDOM_SEED)

    # setup encoder to test
    embed = h3_encoders.H3Embed().to(DEVICE)
    inputs = torch.tensor(
        [
            [2, 0, 14, 102, 7, 0, 3, 5, 0, 5, 5, 0, 5, 7, 7, 7, 7, 7, 7],
            [2, 0, 14, 102, 7, 0, 3, 5, 0, 5, 5, 0, 5, 7, 7, 7, 7, 7, 7],
        ],
        dtype=torch.int32,
    ).to(DEVICE)
    outputs = embed(inputs)
    assert outputs[ENCODER_OUTPUT].size()[1:] == embed.output_shape

    # check for parameter updating
    target = torch.randn(outputs[ENCODER_OUTPUT].shape)
    fpc, tpc, upc, not_updated = check_module_parameters_updated(embed, (inputs,), target)
    assert tpc == upc, f"Failed to update parameters. Parameters not updated: {not_updated}"


def test_h3_weighted_sum():
    # make repeatable
    set_random_seed(RANDOM_SEED)

    # setup encoder to test
    embed = h3_encoders.H3WeightedSum().to(DEVICE)
    inputs = torch.tensor(
        [
            [2, 0, 14, 102, 7, 0, 3, 5, 0, 5, 5, 0, 5, 7, 7, 7, 7, 7, 7],
            [2, 0, 14, 102, 7, 0, 3, 5, 0, 5, 5, 0, 5, 7, 7, 7, 7, 7, 7],
        ],
        dtype=torch.int32,
    ).to(DEVICE)
    outputs = embed(inputs)
    assert outputs[ENCODER_OUTPUT].size()[1:] == embed.output_shape

    # check for parameter updating
    target = torch.randn(outputs[ENCODER_OUTPUT].shape)
    fpc, tpc, upc, not_updated = check_module_parameters_updated(embed, (inputs,), target)
    assert tpc == upc, f"Failed to update parameters. Parameters not updated: {not_updated}"


@pytest.mark.parametrize("should_softmax", [False, True])
def test_h3_weighted_sum_learns_the_weights(should_softmax: bool):
    set_random_seed(RANDOM_SEED)
    encoder = h3_encoders.H3WeightedSum(should_softmax=should_softmax).to(DEVICE)
    inputs = torch.tensor([[2, 0, 14, 102, 7, 0, 3, 5, 0, 5, 5, 0, 5, 7, 7, 7, 7, 7, 7]], device=DEVICE)

    weights = dict(encoder.named_parameters())["aggregation_weights"]
    embedded = encoder.h3_embed(inputs)[ENCODER_OUTPUT]
    expected = (embedded * (weights.exp() / weights.exp().sum() if should_softmax else weights)).sum(dim=1)
    output = encoder(inputs)[ENCODER_OUTPUT]
    assert torch.allclose(output, expected, atol=1e-6)

    output.square().sum().backward()
    assert weights.grad.abs().sum() > 0


def test_h3_rnn_embed():
    # make repeatable
    set_random_seed(RANDOM_SEED)

    # setup encoder to test
    embed = h3_encoders.H3RNN().to(DEVICE)
    inputs = torch.tensor(
        [
            [2, 0, 14, 102, 7, 0, 3, 5, 0, 5, 5, 0, 5, 7, 7, 7, 7, 7, 7],
            [2, 0, 14, 102, 7, 0, 3, 5, 0, 5, 5, 0, 5, 7, 7, 7, 7, 7, 7],
        ],
        dtype=torch.int32,
    ).to(DEVICE)
    outputs = embed(inputs)
    assert outputs[ENCODER_OUTPUT].size()[1:] == embed.output_shape

    # check for parameter updating
    target = torch.randn(outputs[ENCODER_OUTPUT].shape)
    fpc, tpc, upc, not_updated = check_module_parameters_updated(embed, (inputs,), target)
    assert tpc == upc, f"Failed to update parameters. Parameters not updated: {not_updated}"


@pytest.mark.parametrize("num_fc_layers", [0, 1])
@pytest.mark.parametrize(
    "reduce_output, reduced_shape",
    [("last", ()), ("mean", ()), ("concat", ()), ("attention", ()), ("none", (19,)), (None, (19,))],
)
def test_reduce_output_of_h3_embed(reduce_output: str | None, reduced_shape: tuple, num_fc_layers: int):
    set_random_seed(RANDOM_SEED)
    encoder = h3_encoders.H3Embed(
        embedding_size=6, reduce_output=reduce_output, num_fc_layers=num_fc_layers, output_size=4
    ).to(DEVICE)
    inputs = torch.tensor([[2, 0, 14, 102, 7, 0, 3, 5, 0, 5, 5, 0, 5, 7, 7, 7, 7, 7, 7]] * 2, device=DEVICE)

    size = 4 if num_fc_layers else 6 * 19 if reduce_output == "concat" else 6
    assert encoder.output_shape == (*reduced_shape, size)
    assert encoder(inputs)[ENCODER_OUTPUT].shape == (2, *encoder.output_shape)


@pytest.mark.parametrize("cell_type", ["rnn", "gru", "lstm"])
@pytest.mark.parametrize("bidirectional", [False, True])
@pytest.mark.parametrize("reduce_output", ["last", "mean", "concat", "attention", None])
def test_reduce_output_of_h3_rnn(reduce_output: str | None, bidirectional: bool, cell_type: str):
    set_random_seed(RANDOM_SEED)
    parameters = {"hidden_size": 6, "bidirectional": bidirectional, "cell_type": cell_type}
    encoder = h3_encoders.H3RNN(reduce_output=reduce_output, **parameters).to(DEVICE)
    inputs = torch.tensor([[2, 0, 14, 102, 7, 0, 3, 5, 0, 5, 5, 0, 5, 7, 7, 7, 7, 7, 7]] * 2, device=DEVICE)

    size = 12 if bidirectional else 6
    expected_shapes = {"concat": (19 * size,), None: (19, size)}
    assert encoder.output_shape == expected_shapes.get(reduce_output, (size,))
    output = encoder(inputs)[ENCODER_OUTPUT]
    assert output.shape == (2, *encoder.output_shape)
    if reduce_output == "last":
        sequence = encoder.recurrent_stack(encoder.h3_embed(inputs)[ENCODER_OUTPUT])[0]
        assert torch.equal(output, sequence[:, -1])


def test_saved_weighted_sum_resumes_with_original_optimizer(monkeypatch):
    from ludwig.utils import backward_compatibility

    monkeypatch.setattr(backward_compatibility, "LUDWIG_VERSION", "0.18.20")
    config = {
        "ludwig_version": "0.18.19",
        "input_features": [{"name": "location", "type": "h3", "encoder": {"type": "weighted_sum"}}],
        "output_features": [{"name": "score", "type": "number"}],
    }
    upgraded = backward_compatibility.upgrade_config_dict_to_latest_version(config)
    options = upgraded["input_features"][0]["encoder"]
    original = h3_encoders.H3WeightedSum(trainable_weights=False)
    optimizer = torch.optim.Adam(original.parameters())
    restored = h3_encoders.H3WeightedSum(**options)
    restored.load_state_dict(original.state_dict())
    assert "aggregation_weights" in dict(restored.named_buffers())
    torch.optim.Adam(restored.parameters()).load_state_dict(optimizer.state_dict())
