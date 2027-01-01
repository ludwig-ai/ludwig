import logging
from collections import OrderedDict

import numpy as np
import pytest
import torch

from ludwig.combiners.combiners import (
    combiner_impl_registry,
    ComparatorCombiner,
    ConcatCombiner,
    CrossAttentionCombiner,
    FTTransformerCombiner,
    ProjectAggregateCombiner,
    SequenceCombiner,
    SequenceConcatCombiner,
    TabNetCombiner,
    TabTransformerCombiner,
    TransformerCombiner,
)
from ludwig.constants import ENCODER_OUTPUT, ENCODER_OUTPUT_STATE, TYPE
from ludwig.schema.combiners.comparator import ComparatorCombinerConfig
from ludwig.schema.combiners.concat import ConcatCombinerConfig
from ludwig.schema.combiners.cross_attention import CrossAttentionCombinerConfig
from ludwig.schema.combiners.ft_transformer import FTTransformerCombinerConfig
from ludwig.schema.combiners.project_aggregate import ProjectAggregateCombinerConfig
from ludwig.schema.combiners.sequence import SequenceCombinerConfig
from ludwig.schema.combiners.sequence_concat import SequenceConcatCombinerConfig
from ludwig.schema.combiners.tab_transformer import TabTransformerCombinerConfig
from ludwig.schema.combiners.tabnet import TabNetCombinerConfig
from ludwig.schema.combiners.transformer import TransformerCombinerConfig
from ludwig.schema.combiners.utils import get_combiner_registry
from ludwig.schema.utils import load_config
from ludwig.utils.misc_utils import set_random_seed
from ludwig.utils.torch_utils import get_torch_device
from tests.integration_tests.parameter_update_utils import check_module_parameters_updated

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logging.getLogger("ludwig").setLevel(logging.INFO)

DEVICE = get_torch_device()
BATCH_SIZE = 16
SEQ_SIZE = 12
HIDDEN_SIZE = 24
OTHER_HIDDEN_SIZE = 32
OUTPUT_SIZE = 8
BASE_OUTPUT_SIZE = 16
NUM_FILTERS = 20
RANDOM_SEED = 1919


# emulate Input Feature class.  Need to provide output_shape property to
# mimic what happens during ECD.forward() processing.
class PseudoInputFeature:
    def __init__(self, feature_name, output_shape, feature_type=None):
        self.name = feature_name
        self._output_shape = output_shape
        self.feature_type = feature_type

    def type(self):
        return self.feature_type

    @property
    def output_shape(self):
        return torch.Size(self._output_shape[1:])


# helper function to test correctness of combiner output
def check_combiner_output(combiner, combiner_output, batch_size):
    # check for required attributes
    assert hasattr(combiner, "input_dtype")
    assert hasattr(combiner, "output_shape")

    # check for correct data type
    assert isinstance(combiner_output, dict)

    # required key present
    assert "combiner_output" in combiner_output

    # check for correct output shape
    assert combiner_output["combiner_output"].shape == (batch_size, *combiner.output_shape)


# generates encoder outputs and minimal input feature objects for testing
@pytest.fixture
def features_to_test(feature_list: list[tuple[str, list]]) -> tuple[dict, dict]:
    # feature_list: list of tuples that define the output_shape and type
    #    of input features to generate.  tuple[0] is input feature type,
    #    tuple[1] is expected encoder output shape for the input feature

    # make repeatable
    set_random_seed(RANDOM_SEED)

    encoder_outputs = {}
    input_features = {}
    for i in range(len(feature_list)):
        feature_name = f"feature_{i:02d}"
        encoder_outputs[feature_name] = {
            ENCODER_OUTPUT: torch.randn(feature_list[i][1], dtype=torch.float32, device=DEVICE)
        }
        input_features[feature_name] = PseudoInputFeature(feature_name, feature_list[i][1], feature_list[i][0])

    return encoder_outputs, input_features


# set up simulated encoder outputs
@pytest.fixture
def encoder_outputs():
    # generates simulated encoder outputs dictionary:
    #   feature_1: shape [b, h1] tensor
    #   feature_2: shape [b, h2] tensor
    #   feature_3: shape [b, s, h1] tensor
    #   feature_4: shape [b, sh, h2] tensor

    # make repeatable
    set_random_seed(RANDOM_SEED)

    # setup synthetic encoder output for testing
    encoder_outputs = {}
    input_features = OrderedDict()
    shapes_list = [
        [BATCH_SIZE, HIDDEN_SIZE],
        [BATCH_SIZE, OTHER_HIDDEN_SIZE],
        [BATCH_SIZE, SEQ_SIZE, HIDDEN_SIZE],
        [BATCH_SIZE, SEQ_SIZE, OTHER_HIDDEN_SIZE],
    ]
    feature_names = ["feature_" + str(i + 1) for i in range(len(shapes_list))]

    for feature_name, batch_shape in zip(feature_names, shapes_list):
        encoder_outputs[feature_name] = {ENCODER_OUTPUT: torch.randn(batch_shape, dtype=torch.float32, device=DEVICE)}
        if len(batch_shape) > 2:
            encoder_outputs[feature_name][ENCODER_OUTPUT_STATE] = torch.randn(
                [batch_shape[0], batch_shape[2]], dtype=torch.float32, device=DEVICE
            )

        # create pseudo input feature object
        input_features[feature_name] = PseudoInputFeature(feature_name, batch_shape)

    return encoder_outputs, input_features


# setup encoder outputs for ComparatorCombiner
@pytest.fixture
def encoder_comparator_outputs():
    # generates simulated encoder outputs dictionary:
    #   feature_1: shape [b, h1] tensor
    #   feature_2: shape [b, h2] tensor
    #   feature_3: shape [b, s, h1] tensor
    #   feature_4: shape [b, sh, h2] tensor

    encoder_outputs = {}
    input_features = {}
    shapes_list = [
        [BATCH_SIZE, HIDDEN_SIZE],
        [BATCH_SIZE, OTHER_HIDDEN_SIZE],
        [BATCH_SIZE, SEQ_SIZE, HIDDEN_SIZE],
        [BATCH_SIZE, SEQ_SIZE, OTHER_HIDDEN_SIZE],
    ]
    text_feature_names = ["text_feature_" + str(i + 1) for i in range(len(shapes_list))]
    image_feature_names = ["image_feature_" + str(i + 1) for i in range(len(shapes_list))]
    for i, (feature_name, batch_shape) in enumerate(zip(text_feature_names, shapes_list)):
        # is there a better way to do this?
        if i == 0 or i == 3:
            dot_product_shape = [batch_shape[0], BASE_OUTPUT_SIZE]
            encoder_outputs[feature_name] = {
                ENCODER_OUTPUT: torch.randn(dot_product_shape, dtype=torch.float32, device=DEVICE)
            }
            input_features[feature_name] = PseudoInputFeature(feature_name, dot_product_shape)
        else:
            encoder_outputs[feature_name] = {
                ENCODER_OUTPUT: torch.randn(batch_shape, dtype=torch.float32, device=DEVICE)
            }
            input_features[feature_name] = PseudoInputFeature(feature_name, batch_shape)

    for i, (feature_name, batch_shape) in enumerate(zip(image_feature_names, shapes_list)):
        if i == 0 or i == 3:
            dot_product_shape = [batch_shape[0], BASE_OUTPUT_SIZE]
            encoder_outputs[feature_name] = {
                ENCODER_OUTPUT: torch.randn(dot_product_shape, dtype=torch.float32, device=DEVICE)
            }
            input_features[feature_name] = PseudoInputFeature(feature_name, dot_product_shape)
        else:
            encoder_outputs[feature_name] = {
                ENCODER_OUTPUT: torch.randn(batch_shape, dtype=torch.float32, device=DEVICE)
            }
            input_features[feature_name] = PseudoInputFeature(feature_name, batch_shape)

    return encoder_outputs, input_features


# test for simple concatenation combiner
@pytest.mark.parametrize("norm", [None, "batch", "layer"])
@pytest.mark.parametrize("number_inputs", [None, 1])
@pytest.mark.parametrize("flatten_inputs", [True, False])
@pytest.mark.parametrize("fc_layer", [None, [{"output_size": OUTPUT_SIZE}, {"output_size": OUTPUT_SIZE}]])
def test_concat_combiner(
    encoder_outputs: tuple,
    fc_layer: list[dict] | None,
    flatten_inputs: bool,
    number_inputs: int | None,
    norm: str,
) -> None:
    # make repeatable
    set_random_seed(RANDOM_SEED)

    encoder_outputs_dict, input_features_dict = encoder_outputs

    # setup encoder inputs to combiner based on test case
    if not flatten_inputs:
        # clean out rank-3 encoder outputs
        for feature in ["feature_3", "feature_4"]:
            del encoder_outputs_dict[feature]
            del input_features_dict[feature]
        if number_inputs == 1:
            # need only one encoder output for the test
            del encoder_outputs_dict["feature_2"]
            del input_features_dict["feature_2"]
    elif number_inputs == 1:
        # require only one rank-3 encoder output for testing
        for feature in ["feature_1", "feature_2", "feature_3"]:
            del encoder_outputs_dict[feature]
            del input_features_dict[feature]

    # setup combiner to test with pseudo input features
    combiner = ConcatCombiner(
        input_features_dict,
        config=load_config(ConcatCombinerConfig, fc_layers=fc_layer, flatten_inputs=flatten_inputs, norm=norm),
    ).to(DEVICE)

    # confirm correctness of input_shape property
    assert isinstance(combiner.input_shape, dict)
    for k in encoder_outputs_dict:
        assert k in combiner.input_shape
        assert encoder_outputs_dict[k][ENCODER_OUTPUT].shape[1:] == combiner.input_shape[k]

    # combine encoder outputs
    combiner_output = combiner(encoder_outputs_dict)

    # check for correctness of combiner output
    check_combiner_output(combiner, combiner_output, BATCH_SIZE)

    if fc_layer is not None:
        # check for parameter updating if fully connected layer is present
        target = torch.randn(combiner_output["combiner_output"].shape)
        fpc, tpc, upc, not_updated = check_module_parameters_updated(combiner, (encoder_outputs_dict,), target)
        assert tpc == upc, f"Failed to update parameters. Parameters not updated: {not_updated}"


# test for sequence concatenation combiner
@pytest.mark.parametrize("fc_layers", [None, [{"output_size": OUTPUT_SIZE}], [{"output_size": OUTPUT_SIZE}, {}]])
def test_concat_combiner_with_batch_ensemble(encoder_outputs: tuple, fc_layers: list[dict] | None) -> None:
    encoder_outputs_dict, input_features_dict = encoder_outputs
    combiner = ConcatCombiner(
        input_features_dict,
        config=load_config(ConcatCombinerConfig, flatten_inputs=True, fc_layers=fc_layers, batch_ensemble=True),
    ).to(DEVICE)

    combiner_output = combiner(encoder_outputs_dict)

    check_combiner_output(combiner, combiner_output, BATCH_SIZE)
    # The layer keeps the size of the vectors that it gets.
    assert combiner.output_shape == combiner.fc_stack.output_shape


@pytest.mark.parametrize("reduce_output", [None, "sum"])
@pytest.mark.parametrize("main_sequence_feature", [None, "feature_3"])
def test_sequence_concat_combiner(
    encoder_outputs: tuple, main_sequence_feature: str | None, reduce_output: str | None
) -> None:
    # extract encoder outputs and input feature dictionaries
    encoder_outputs_dict, input_feature_dict = encoder_outputs

    # setup combiner for testing
    combiner = SequenceConcatCombiner(
        input_feature_dict,
        config=load_config(
            SequenceConcatCombinerConfig, main_sequence_feature=main_sequence_feature, reduce_output=reduce_output
        ),
    ).to(DEVICE)

    # confirm correctness of input_shape property
    assert isinstance(combiner.input_shape, dict)
    for k in encoder_outputs_dict:
        assert k in combiner.input_shape
        assert encoder_outputs_dict[k][ENCODER_OUTPUT].shape[1:] == combiner.input_shape[k]

    # calculate expected hidden size for concatenated tensors
    hidden_size = 0
    for k in encoder_outputs_dict:
        hidden_size += encoder_outputs_dict[k][ENCODER_OUTPUT].shape[-1]

    # confirm correctness of concatenated_shape
    assert combiner.concatenated_shape[-1] == hidden_size

    # combine encoder outputs
    combiner_output = combiner(encoder_outputs_dict)

    # check for correctness of combiner output
    check_combiner_output(combiner, combiner_output, BATCH_SIZE)

    # This combiner does not contain any learnable parameters, bypassing parameter update testing


# test for sequence combiner
@pytest.mark.parametrize("reduce_output", [None, "sum"])
@pytest.mark.parametrize("encoder", ["rnn", "transformer"])
@pytest.mark.parametrize("main_sequence_feature", [None, "feature_3"])
def test_sequence_combiner(
    encoder_outputs: tuple, main_sequence_feature: str | None, encoder: str, reduce_output: str | None
) -> None:
    # make repeatable
    set_random_seed(RANDOM_SEED)

    encoder_outputs_dict, input_features_dict = encoder_outputs

    combiner = SequenceCombiner(
        input_features_dict,
        config=load_config(
            SequenceCombinerConfig,
            main_sequence_feature=main_sequence_feature,
            encoder={TYPE: encoder},
            reduce_output=reduce_output,
        ),
        # following emulates encoder parameters passed in from config file
        output_size=OUTPUT_SIZE,
        num_fc_layers=3,
    ).to(DEVICE)

    # confirm correctness of input_shape property
    assert isinstance(combiner.input_shape, dict)
    for k in encoder_outputs_dict:
        assert k in combiner.input_shape
        assert encoder_outputs_dict[k][ENCODER_OUTPUT].shape[1:] == combiner.input_shape[k]

    # calculate expected hidden size for concatenated tensors
    hidden_size = 0
    for k in encoder_outputs_dict:
        hidden_size += encoder_outputs_dict[k][ENCODER_OUTPUT].shape[-1]

    # confirm correctness of concatenated_shape
    assert combiner.concatenated_shape[-1] == hidden_size

    # combine encoder outputs
    combiner_output = combiner(encoder_outputs_dict)

    # check for correctness of combiner output
    check_combiner_output(combiner, combiner_output, BATCH_SIZE)

    # check for parameter updating
    target = torch.randn(combiner_output["combiner_output"].shape)
    fpc, tpc, upc, not_updated = check_module_parameters_updated(combiner, (encoder_outputs_dict,), target)
    assert tpc == upc, f"Failed to update parameters. Parameters not updated: {not_updated}"


@pytest.mark.parametrize("encoder_type", ["mamba", "mamba2", "jamba"])
@pytest.mark.parametrize("reduce_output", [None, "mean"])
def test_sequence_combiner_state_space_encoders(encoder_type: str, reduce_output: str | None):
    inputs = {"sequence": {ENCODER_OUTPUT: torch.randn(4, SEQ_SIZE, HIDDEN_SIZE)}}
    config = load_config(
        SequenceCombinerConfig,
        encoder={TYPE: encoder_type, "d_model": 16, "output_size": OUTPUT_SIZE},
        reduce_output=reduce_output,
    )
    combiner = SequenceCombiner(
        {"sequence": PseudoInputFeature("sequence", [BATCH_SIZE, SEQ_SIZE, HIDDEN_SIZE])}, config=config
    )
    output = combiner(inputs)["combiner_output"]
    assert output.shape[1:] == combiner.output_shape


def test_sequence_combiner_uses_encoder_parameters():
    config = load_config(
        SequenceCombinerConfig, encoder={TYPE: "rnn", "cell_type": "gru", "num_layers": 3, "state_size": 16}
    )
    combiner = SequenceCombiner(
        {"sequence": PseudoInputFeature("sequence", [BATCH_SIZE, SEQ_SIZE, HIDDEN_SIZE])}, config=config
    )
    (recurrent_layers,) = (module for module in combiner.modules() if isinstance(module, torch.nn.GRU))
    assert recurrent_layers.input_size == HIDDEN_SIZE  # that of the inputs, not the default embedding size
    assert recurrent_layers.num_layers == 3
    assert recurrent_layers.hidden_size == 16


@pytest.mark.parametrize(
    "feature_list",  # defines parameter for fixture features_to_test()
    [
        [  # only numeric features
            ("binary", [BATCH_SIZE, 1]),  # passthrough encoder
            ("number", [BATCH_SIZE, 1]),  # passthrough encoder
        ],
        [  # only numeric features
            ("binary", [BATCH_SIZE, 1]),  # passthrough encoder
            ("number", [BATCH_SIZE, 1]),  # passthrough encoder
            ("number", [BATCH_SIZE, 1]),  # passthrough encoder
        ],
        [  # numeric and categorical features
            ("binary", [BATCH_SIZE, 1]),  # passthrough encoder
            ("number", [BATCH_SIZE, 12]),  # dense encoder
            ("category", [BATCH_SIZE, 8]),  # dense encoder
        ],
    ],
)
@pytest.mark.parametrize("size", [4, 8])
@pytest.mark.parametrize("output_size", [6, 10])
def test_tabnet_combiner(features_to_test: dict, size: int, output_size: int) -> None:
    # make repeatable
    set_random_seed(RANDOM_SEED)

    encoder_outputs, input_features = features_to_test

    # setup combiner to test
    combiner = TabNetCombiner(
        input_features,
        config=load_config(
            TabNetCombinerConfig,
            size=size,
            output_size=output_size,
            num_steps=3,
            num_total_blocks=4,
            num_shared_blocks=2,
            dropout=0.1,
        ),
    ).to(DEVICE)

    # concatenate encoder outputs
    combiner_output = combiner(encoder_outputs)

    # required key present
    assert "combiner_output" in combiner_output
    assert "attention_masks" in combiner_output
    assert "aggregated_attention_masks" in combiner_output

    assert isinstance(combiner_output["combiner_output"], torch.Tensor)
    assert combiner_output["combiner_output"].shape == (BATCH_SIZE, output_size)

    # check for parameter updating
    target = torch.randn(combiner_output["combiner_output"].shape)
    fpc, tpc, upc, not_updated = check_module_parameters_updated(combiner, (encoder_outputs,), target)
    assert tpc == upc, f"Failed to update parameters. Parameters not updated: {not_updated}"


@pytest.mark.parametrize("fc_layer", [None, [{"output_size": 64}, {"output_size": 32}]])
@pytest.mark.parametrize("entity_1", [["text_feature_1", "text_feature_4"]])
@pytest.mark.parametrize("entity_2", [["image_feature_1", "image_feature_2"]])
def test_comparator_combiner(
    encoder_comparator_outputs: tuple, fc_layer: list[dict] | None, entity_1: str, entity_2: str
) -> None:
    # make repeatable
    set_random_seed(RANDOM_SEED)

    encoder_comparator_outputs_dict, input_features_dict = encoder_comparator_outputs
    # clean out unneeded encoder outputs since we only have 2 layers
    del encoder_comparator_outputs_dict["text_feature_2"]
    del encoder_comparator_outputs_dict["image_feature_3"]
    del encoder_comparator_outputs_dict["text_feature_3"]
    del encoder_comparator_outputs_dict["image_feature_4"]

    # setup combiner to test set to 256 for case when none as it's the default size
    output_size = fc_layer[0]["output_size"] if fc_layer else 256
    combiner = ComparatorCombiner(
        input_features_dict,
        config=load_config(
            ComparatorCombinerConfig, entity_1=entity_1, entity_2=entity_2, fc_layers=fc_layer, output_size=output_size
        ),
    ).to(DEVICE)

    # concatenate encoder outputs
    combiner_output = combiner(encoder_comparator_outputs_dict)

    # check for correctness of combiner output
    check_combiner_output(combiner, combiner_output, BATCH_SIZE)

    # check for parameter updating
    target = torch.randn(combiner_output["combiner_output"].shape)
    fpc, tpc, upc, not_updated = check_module_parameters_updated(combiner, (encoder_comparator_outputs_dict,), target)
    assert tpc == upc, f"Failed to update parameters. Parameters not updated: {not_updated}"


@pytest.mark.parametrize(
    "fc_layers, expected_size",
    [([{"activation": "tanh"}], 16), ([{"output_size": 64}, {}], 16), ([{}, {"output_size": 8}], 8)],
)
def test_comparator_combiner_with_default_output_size_of_fc_layers(
    encoder_comparator_outputs: tuple, fc_layers: list[dict], expected_size: int
) -> None:
    entities = {"entity_1": ["text_feature_1", "text_feature_4"], "entity_2": ["image_feature_1", "image_feature_2"]}
    names = [name for entity in entities.values() for name in entity]
    encoder_outputs, input_features = ({name: d[name] for name in names} for d in encoder_comparator_outputs)

    combiner = ComparatorCombiner(
        input_features, config=load_config(ComparatorCombinerConfig, **entities, fc_layers=fc_layers, output_size=16)
    ).to(DEVICE)
    combiner_output = combiner(encoder_outputs)

    check_combiner_output(combiner, combiner_output, BATCH_SIZE)
    assert combiner.output_shape == (2 * expected_size + 2,)


@pytest.mark.parametrize("output_size", [8, 16])
@pytest.mark.parametrize("transformer_output_size", [4, 12])
def test_transformer_combiner(encoder_outputs: tuple, transformer_output_size: int, output_size: int) -> None:
    # make repeatable
    set_random_seed(RANDOM_SEED)

    encoder_outputs_dict, input_feature_dict = encoder_outputs

    # setup combiner to test
    combiner = TransformerCombiner(input_features=input_feature_dict, config=load_config(TransformerCombinerConfig)).to(
        DEVICE
    )

    # confirm correctness of input_shape property
    assert isinstance(combiner.input_shape, dict)
    for k in encoder_outputs_dict:
        assert k in combiner.input_shape
        assert encoder_outputs_dict[k][ENCODER_OUTPUT].shape[1:] == combiner.input_shape[k]

    # calculate expected hidden size for concatenated tensors
    hidden_size = 0
    for k in encoder_outputs_dict:
        hidden_size += np.prod(encoder_outputs_dict[k][ENCODER_OUTPUT].shape[1:])

    # confirm correctness of effective_input_shape
    assert combiner.concatenated_shape[-1] == hidden_size

    # concatenate encoder outputs
    combiner_output = combiner(encoder_outputs_dict)

    # check for correctness of combiner output
    check_combiner_output(combiner, combiner_output, BATCH_SIZE)

    # check for parameter updating
    target = torch.randn(combiner_output["combiner_output"].shape)
    fpc, tpc, upc, not_updated = check_module_parameters_updated(combiner, (encoder_outputs_dict,), target)
    assert tpc == upc, f"Failed to update parameters. Parameters not updated: {not_updated}"


@pytest.mark.parametrize(
    "combiner_class, config_class",
    [
        (TransformerCombiner, TransformerCombinerConfig),
        (TabTransformerCombiner, TabTransformerCombinerConfig),
        (FTTransformerCombiner, FTTransformerCombinerConfig),
    ],
)
def test_fc_residual_of_transformer_combiners(encoder_outputs: tuple, combiner_class: type, config_class: type) -> None:
    encoder_outputs_dict, input_features_dict = encoder_outputs
    outputs = []
    for fc_residual in (False, True):
        set_random_seed(RANDOM_SEED)
        config = load_config(config_class, num_fc_layers=2, output_size=OUTPUT_SIZE, fc_residual=fc_residual)
        combiner = combiner_class(input_features_dict, config=config).to(DEVICE).eval()
        with torch.no_grad():
            outputs.append(combiner(encoder_outputs_dict)["combiner_output"])

    # Only the second layer keeps the size, so its input is added to its output.
    inputs_of_last_layer = []
    last_layer = combiner.fc_stack.stack[-1]
    last_layer.register_forward_hook(lambda module, args, output: inputs_of_last_layer.append(args[0]))
    with torch.no_grad():
        combiner(encoder_outputs_dict)
    assert not torch.allclose(outputs[0], outputs[1])
    assert torch.allclose(outputs[1], outputs[0] + inputs_of_last_layer[0], atol=1e-5)


@pytest.mark.parametrize("num_layers", [1, 2, 3])
def test_cross_attention_combiner(encoder_outputs: tuple, num_layers: int) -> None:
    set_random_seed(RANDOM_SEED)
    encoder_outputs_dict, input_features_dict = encoder_outputs
    config = load_config(CrossAttentionCombinerConfig, hidden_size=16, num_heads=2, num_layers=num_layers)
    combiner = CrossAttentionCombiner(input_features_dict, config=config).to(DEVICE)

    combiner_output = combiner(encoder_outputs_dict)

    check_combiner_output(combiner, combiner_output, BATCH_SIZE)
    assert len(combiner.cross_attn_layers) == num_layers * len(input_features_dict)
    target = torch.randn(combiner_output["combiner_output"].shape)
    fpc, tpc, upc, not_updated = check_module_parameters_updated(combiner, (encoder_outputs_dict,), target)
    assert tpc == upc, f"Failed to update parameters. Parameters not updated: {not_updated}"


def test_cross_attention_layers_are_stacked(encoder_outputs: tuple) -> None:
    """Two layers give the same output as two combiners with one layer each, one after the other."""
    set_random_seed(RANDOM_SEED)
    encoder_outputs_dict, input_features_dict = encoder_outputs
    config = {"hidden_size": 16, "num_heads": 2, "num_fc_layers": 0, "dropout": 0.0}
    two_layers = CrossAttentionCombiner(
        input_features_dict, config=load_config(CrossAttentionCombinerConfig, num_layers=2, **config)
    ).to(DEVICE)
    first, second = (
        CrossAttentionCombiner(input_features, config=load_config(CrossAttentionCombinerConfig, **config)).to(DEVICE)
        for input_features in (
            input_features_dict,
            {name: PseudoInputFeature(name, [BATCH_SIZE, 16]) for name in input_features_dict},
        )
    )
    num_features = len(input_features_dict)
    first.projectors.load_state_dict(two_layers.projectors.state_dict())
    for i, projector in enumerate(second.projectors):  # the second combiner gets the output of the first one as it is
        torch.nn.init.eye_(projector.weight)
        torch.nn.init.zeros_(projector.bias)
    for combiner, offset in ((first, 0), (second, num_features)):
        for i in range(num_features):
            combiner.cross_attn_layers[i].load_state_dict(two_layers.cross_attn_layers[offset + i].state_dict())
            combiner.layer_norms[i].load_state_dict(two_layers.layer_norms[offset + i].state_dict())

    hidden = first(encoder_outputs_dict)["combiner_output"].chunk(num_features, dim=-1)
    expected = second({name: {ENCODER_OUTPUT: h} for name, h in zip(input_features_dict, hidden)})["combiner_output"]

    assert torch.allclose(two_layers(encoder_outputs_dict)["combiner_output"], expected, atol=1e-5)


@pytest.mark.parametrize("projection_size", [8, 16])
@pytest.mark.parametrize("output_size", [8, 16])
def test_project_aggregate_combiner(encoder_outputs: tuple, projection_size: int, output_size: int) -> None:
    # make repeatable
    set_random_seed(RANDOM_SEED)

    encoder_outputs_dict, input_feature_dict = encoder_outputs

    # setup combiner to test
    combiner = ProjectAggregateCombiner(
        input_features=input_feature_dict,
        config=load_config(
            ProjectAggregateCombinerConfig,
            projection_size=projection_size,
            output_size=output_size,
        ),
    ).to(DEVICE)

    # confirm correctness of input_shape property
    assert isinstance(combiner.input_shape, dict)
    for k in encoder_outputs_dict:
        assert k in combiner.input_shape
        assert encoder_outputs_dict[k][ENCODER_OUTPUT].shape[1:] == combiner.input_shape[k]

    # calculate expected hidden size for concatenated tensors
    hidden_size = 0
    for k in encoder_outputs_dict:
        hidden_size += np.prod(encoder_outputs_dict[k][ENCODER_OUTPUT].shape[1:])

    # confirm correctness of effective_input_shape
    assert combiner.concatenated_shape[-1] == hidden_size

    # concatenate encoder outputs
    combiner_output = combiner(encoder_outputs_dict)

    # check for correctness of combiner output
    check_combiner_output(combiner, combiner_output, BATCH_SIZE)

    # check for parameter updating
    target = torch.randn(combiner_output["combiner_output"].shape)
    fpc, tpc, upc, not_updated = check_module_parameters_updated(combiner, (encoder_outputs_dict,), target)
    assert tpc == upc, f"Failed to update parameters. Parameters not updated: {not_updated}"


# Magic values for the TabTransformerCombiner test
PARAMETERS_IN_SELF_ATTENTION = 4
PARAMETERS_IN_TRANSFORMER_BLOCK = 16
UNEMBEDDABLE_LAYER_NORM_PARAMETERS = 2


@pytest.mark.parametrize(
    "feature_list",  # defines parameter for fixture features_to_test()
    [
        [
            ("binary", [BATCH_SIZE, 1]),  # passthrough encoder
            ("number", [BATCH_SIZE, 1]),  # passthrough encoder
        ],
        [
            ("number", [BATCH_SIZE, 1]),
            ("binary", [BATCH_SIZE, 1]),
            ("number", [BATCH_SIZE, 1]),
        ],
        [
            ("binary", [BATCH_SIZE, 1]),
            ("number", [BATCH_SIZE, 1]),
            ("binary", [BATCH_SIZE, 1]),
        ],
    ],
)
@pytest.mark.parametrize(
    "num_layers,reduce_output,fc_layers,embed_input_feature_name",
    [
        (1, "concat", None, None),
        (2, "sum", [{"output_size": 256}], 64),
        (1, "sum", None, "add"),
    ],
    ids=["simple", "full", "add_embed"],
)
def test_tabtransformer_combiner_binary_and_number_without_category(
    features_to_test: tuple,
    embed_input_feature_name: int | str | None,
    fc_layers: list | None,
    reduce_output: str,
    num_layers: int,
) -> None:
    # make repeatable
    set_random_seed(RANDOM_SEED)

    # retrieve simulated encoder outputs and input features for the test
    encoder_outputs, input_features = features_to_test

    # setup combiner to test
    combiner = TabTransformerCombiner(
        input_features=input_features,
        config=load_config(
            TabTransformerCombinerConfig,
            embed_input_feature_name=embed_input_feature_name,
            # emulates parameters passed from combiner def
            num_layers=num_layers,  # number of transformer layers
            fc_layers=fc_layers,  # fully_connected layer definition
            reduce_output=reduce_output,  # sequence reducer
        ),
    ).to(DEVICE)

    # concatenate encoder outputs
    combiner_output = combiner(encoder_outputs)

    check_combiner_output(combiner, combiner_output, BATCH_SIZE)

    # check for parameter updating
    target = torch.randn(combiner_output["combiner_output"].shape)
    fpc, tpc, upc, not_updated = check_module_parameters_updated(
        combiner,
        (encoder_outputs,),
        target,
    )

    # Adjustments to the trainable parameter count (tpc) in the following assertion checks is needed
    # to account for the different code paths taken in the TabTransformerCombiner forward() method due to the
    # combination of input feature types (NUMBER, BINARY, CATEGORY) in the dataset and parameters used to
    # instantiate the TabTransformerCombiner object.

    # The entire transformer stack is by-passed because there is no categorical input features.  Subtract the
    # number for parameters in the transformer stack to account for this situation.

    assert upc == (
        tpc - num_layers * PARAMETERS_IN_TRANSFORMER_BLOCK - (1 if embed_input_feature_name is not None else 0)
    ), f"Failed to update parameters. Parameters not updated: {not_updated}"


@pytest.mark.parametrize(
    "feature_list",  # defines parameter for fixture features_to_test()
    [
        [
            ("number", [BATCH_SIZE, 1]),  # passthrough encoder
            ("category", [BATCH_SIZE, 64]),
            ("binary", [BATCH_SIZE, 1]),  # passthrough encoder
        ],
        [
            ("binary", [BATCH_SIZE, 1]),  # passthrough encoder
            ("category", [BATCH_SIZE, 16]),
            ("number", [BATCH_SIZE, 1]),  # passthrough encoder
            ("category", [BATCH_SIZE, 48]),
            ("number", [BATCH_SIZE, 32]),
            ("binary", [BATCH_SIZE, 1]),
        ],
    ],
)
@pytest.mark.parametrize(
    "num_layers,reduce_output,fc_layers,embed_input_feature_name",
    [
        (1, "concat", None, None),
        (2, "sum", [{"output_size": 256}], 64),
        (1, "sum", None, "add"),
    ],
    ids=["simple", "full", "add_embed"],
)
def test_tabtransformer_combiner_number_and_binary_with_category(
    features_to_test: tuple,
    embed_input_feature_name: int | str | None,
    fc_layers: list | None,
    reduce_output: str,
    num_layers: int,
) -> None:
    # make repeatable
    set_random_seed(RANDOM_SEED)

    # retrieve simulated encoder outputs and input features for the test
    encoder_outputs, input_features = features_to_test

    # setup combiner to test
    combiner = TabTransformerCombiner(
        input_features=input_features,
        config=load_config(
            TabTransformerCombinerConfig,
            embed_input_feature_name=embed_input_feature_name,
            # emulates parameters passed from combiner def
            num_layers=num_layers,  # number of transformer layers
            fc_layers=fc_layers,  # fully_connected layer definition
            reduce_output=reduce_output,  # sequence reducer
        ),
    ).to(DEVICE)

    # concatenate encoder outputs
    combiner_output = combiner(encoder_outputs)

    check_combiner_output(combiner, combiner_output, BATCH_SIZE)

    # check for parameter updating
    target = torch.randn(combiner_output["combiner_output"].shape)
    fpc, tpc, upc, not_updated = check_module_parameters_updated(
        combiner,
        (encoder_outputs,),
        target,
    )

    # Adjustments to the trainable parameter count (tpc) in the following assertion checks is needed
    # to account for the different code paths taken in the TabTransformerCombiner forward() method due to the
    # combination of input feature types (NUMBER, BINARY, CATEGORY) in the dataset and parameters used to
    # instantiate the TabTransformerCombiner object.

    # With F.scaled_dot_product_attention, all parameters receive gradients even with a single category feature.
    assert upc == tpc, f"Failed to update parameters. Parameters not updated: {not_updated}"


@pytest.mark.parametrize(
    "feature_list",  # defines parameter for fixture features_to_test()
    [
        [
            ("binary", [BATCH_SIZE, 1]),
            ("binary", [BATCH_SIZE, 1]),
        ],
        [
            ("number", [BATCH_SIZE, 1]),
            ("number", [BATCH_SIZE, 1]),
        ],
        [
            ("number", [BATCH_SIZE, 1]),
            ("binary", [BATCH_SIZE, 1]),
        ],
    ],
)
@pytest.mark.parametrize(
    "num_layers,reduce_output,fc_layers,embed_input_feature_name",
    [
        (1, "concat", None, None),
        (2, "sum", [{"output_size": 256}], 64),
        (1, "sum", None, "add"),
    ],
    ids=["simple", "full", "add_embed"],
)
def test_tabtransformer_combiner_number_or_binary_without_category(
    features_to_test: tuple,
    embed_input_feature_name: int | str | None,
    fc_layers: list | None,
    reduce_output: str,
    num_layers: int,
) -> None:
    # make repeatable
    set_random_seed(RANDOM_SEED)

    # retrieve simulated encoder outputs and input features for the test
    encoder_outputs, input_features = features_to_test

    # setup combiner to test
    combiner = TabTransformerCombiner(
        input_features=input_features,
        config=load_config(
            TabTransformerCombinerConfig,
            embed_input_feature_name=embed_input_feature_name,
            # emulates parameters passed from combiner def
            num_layers=num_layers,  # number of transformer layers
            fc_layers=fc_layers,  # fully_connected layer definition
            reduce_output=reduce_output,  # sequence reducer
        ),
    ).to(DEVICE)

    # concatenate encoder outputs
    combiner_output = combiner(encoder_outputs)

    check_combiner_output(combiner, combiner_output, BATCH_SIZE)

    # check for parameter updating
    target = torch.randn(combiner_output["combiner_output"].shape)
    fpc, tpc, upc, not_updated = check_module_parameters_updated(
        combiner,
        (encoder_outputs,),
        target,
    )

    # Adjustments to the trainable parameter count (tpc) in the following assertion checks is needed
    # to account for the different code paths taken in the TabTransformerCombiner forward() method due to the
    # combination of input feature types (NUMBER, BINARY, CATEGORY) in the dataset and parameters used to
    # instantiate the TabTransformerCombiner object.

    # The entire transformer stack is by-passed because there is no categorical input features.  Subtract the
    # number for parameters in the transformer stack to account for this situation.

    assert upc == (
        tpc - num_layers * PARAMETERS_IN_TRANSFORMER_BLOCK - (1 if embed_input_feature_name is not None else 0)
    ), f"Failed to update parameters. Parameters not updated: {not_updated}"


@pytest.mark.parametrize(
    "feature_list",  # defines parameter for fixture features_to_test()
    [
        [
            ("binary", [BATCH_SIZE, 1]),
            ("category", [BATCH_SIZE, 16]),
            ("binary", [BATCH_SIZE, 1]),
            ("category", [BATCH_SIZE, 32]),
        ],
        [
            ("number", [BATCH_SIZE, 1]),
            ("category", [BATCH_SIZE, 16]),
            ("number", [BATCH_SIZE, 1]),
            ("category", [BATCH_SIZE, 32]),
        ],
        [
            ("number", [BATCH_SIZE, 1]),
            ("category", [BATCH_SIZE, 16]),
            ("binary", [BATCH_SIZE, 1]),
            ("category", [BATCH_SIZE, 32]),
        ],
    ],
)
@pytest.mark.parametrize(
    "num_layers,reduce_output,fc_layers,embed_input_feature_name",
    [
        (1, "concat", None, None),
        (2, "sum", [{"output_size": 256}], 64),
        (1, "sum", None, "add"),
    ],
    ids=["simple", "full", "add_embed"],
)
def test_tabtransformer_combiner_number_or_binary_with_category(
    features_to_test: tuple,
    embed_input_feature_name: int | str | None,
    fc_layers: list | None,
    reduce_output: str,
    num_layers: int,
) -> None:
    # make repeatable
    set_random_seed(RANDOM_SEED)

    # retrieve simulated encoder outputs and input features for the test
    encoder_outputs, input_features = features_to_test

    # setup combiner to test
    combiner = TabTransformerCombiner(
        input_features=input_features,
        config=load_config(
            TabTransformerCombinerConfig,
            embed_input_feature_name=embed_input_feature_name,
            # emulates parameters passed from combiner def
            num_layers=num_layers,  # number of transformer layers
            fc_layers=fc_layers,  # fully_connected layer definition
            reduce_output=reduce_output,  # sequence reducer
        ),
    ).to(DEVICE)

    # concatenate encoder outputs
    combiner_output = combiner(encoder_outputs)

    check_combiner_output(combiner, combiner_output, BATCH_SIZE)

    # check for parameter updating
    target = torch.randn(combiner_output["combiner_output"].shape)
    fpc, tpc, upc, not_updated = check_module_parameters_updated(
        combiner,
        (encoder_outputs,),
        target,
    )

    # Adjustments to the trainable parameter count (tpc) in the following assertion checks is needed
    # to account for the different code paths taken in the TabTransformerCombiner forward() method due to the
    # combination of input feature types (NUMBER, BINARY, CATEGORY) in the dataset and parameters used to
    # instantiate the TabTransformerCombiner object.

    # This test does not explicity test for a single categorical input feature
    # in this situation of a one categorical input feature, the query and key parameters are not updated

    assert upc == tpc, f"Failed to update parameters. Parameters not updated: {not_updated}"


@pytest.mark.parametrize("num_fc_layers", [0, 2])
@pytest.mark.parametrize("reduce_output", ["last", "mean", "concat", "attention", "none", None])
@pytest.mark.parametrize(
    "combiner_type, size_parameters, length",
    [("transformer", {"hidden_size": 16}, 4), ("perceiver", {"latent_dim": 16, "num_latents": 3}, 3)],
)
def test_reduce_output_before_fc_layers(
    encoder_outputs: tuple,
    combiner_type: str,
    size_parameters: dict,
    length: int,
    reduce_output: str | None,
    num_fc_layers: int,
) -> None:
    encoder_outputs_dict, input_features_dict = encoder_outputs
    parameters = {"reduce_output": reduce_output, "num_fc_layers": num_fc_layers, "output_size": OUTPUT_SIZE}
    config = load_config(get_combiner_registry()[combiner_type], num_heads=2, **size_parameters, **parameters)
    combiner = combiner_impl_registry[type(config)](input_features_dict, config=config).to(DEVICE)

    combiner_output = combiner(encoder_outputs_dict)

    check_combiner_output(combiner, combiner_output, BATCH_SIZE)
    # There are no fully connected layers without reduction.
    size = OUTPUT_SIZE if num_fc_layers and reduce_output is not None else 16
    if reduce_output == "concat" and not num_fc_layers:
        size *= length
    keeps_sequence = reduce_output in {"none", None}
    assert combiner.output_shape == ((length, size) if keeps_sequence else (size,))
