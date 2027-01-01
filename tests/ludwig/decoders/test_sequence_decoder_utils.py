import pytest
import torch

from ludwig.constants import ENCODER_OUTPUT_STATE, HIDDEN
from ludwig.decoders import sequence_decoder_utils
from ludwig.modules.reduction_modules import SequenceReducer


@pytest.mark.parametrize("num_layers", [1, 2])
def test_get_rnn_init_state_uses_hidden(num_layers):
    batch_size = 16
    sequence_length = 32
    state_size = 64
    combiner_outputs = {}
    combiner_outputs[HIDDEN] = torch.rand([batch_size, sequence_length, state_size])

    # With sequence reduction.
    result = sequence_decoder_utils.get_rnn_init_state(combiner_outputs, SequenceReducer(reduce_mode="sum"), num_layers)
    assert list(result.size()) == [num_layers, batch_size, state_size]

    # Without sequence reduction.
    with pytest.raises(ValueError):
        sequence_decoder_utils.get_rnn_init_state(combiner_outputs, SequenceReducer(reduce_mode="none"), num_layers)


@pytest.mark.parametrize("num_layers", [1, 2])
def test_get_rnn_init_state_prefers_encoder_output_state(num_layers):
    batch_size = 16
    state_size = 64
    combiner_outputs = {}
    combiner_outputs[HIDDEN] = torch.rand([batch_size, state_size])
    combiner_outputs[ENCODER_OUTPUT_STATE] = torch.rand([batch_size, state_size * 2])

    result = sequence_decoder_utils.get_rnn_init_state(combiner_outputs, SequenceReducer(reduce_mode="sum"), num_layers)

    assert list(result.size()) == [num_layers, batch_size, state_size * 2]


@pytest.mark.parametrize("num_layers", [1, 2])
def test_get_lstm_init_state_uses_hidden(num_layers):
    batch_size = 16
    sequence_length = 32
    state_size = 64
    combiner_outputs = {}
    combiner_outputs[HIDDEN] = torch.rand([batch_size, sequence_length, state_size])

    # With sequence reduction.
    decoder_hidden_state, decoder_cell_state = sequence_decoder_utils.get_lstm_init_state(
        combiner_outputs, SequenceReducer(reduce_mode="sum"), num_layers
    )
    assert list(decoder_hidden_state.size()) == [num_layers, batch_size, state_size]
    assert list(decoder_cell_state.size()) == [num_layers, batch_size, state_size]

    # Without sequence reduction.
    with pytest.raises(ValueError):
        sequence_decoder_utils.get_lstm_init_state(combiner_outputs, SequenceReducer(reduce_mode="none"), num_layers)


@pytest.mark.parametrize("num_layers", [1, 2])
def test_get_lstm_init_state_prefers_encoder_output_state(num_layers):
    batch_size = 16
    state_size = 64
    combiner_outputs = {}
    combiner_outputs[HIDDEN] = torch.rand([batch_size, state_size])
    combiner_outputs[ENCODER_OUTPUT_STATE] = torch.rand([batch_size, state_size * 2])

    decoder_hidden_state, decoder_cell_state = sequence_decoder_utils.get_lstm_init_state(
        combiner_outputs, SequenceReducer(reduce_mode="sum"), num_layers
    )

    assert list(decoder_hidden_state.size()) == [num_layers, batch_size, state_size * 2]
    assert list(decoder_cell_state.size()) == [num_layers, batch_size, state_size * 2]


@pytest.mark.parametrize("sequence_length", [None, 5])
@pytest.mark.parametrize("state_size", [4, 8, 16])
def test_init_state_has_the_size_of_the_decoder(state_size: int, sequence_length: int | None):
    """The state of the encoder is only used if the decoder can start with it."""
    hidden = torch.rand([2, sequence_length, 8] if sequence_length else [2, 8])
    h, c = torch.rand([2, state_size]), torch.rand([2, state_size])
    reducer = SequenceReducer(reduce_mode="sum")
    reduced_hidden = reducer(hidden) if sequence_length else hidden

    for encoder_state in (h, (h, c)):
        combiner_outputs = {HIDDEN: hidden, ENCODER_OUTPUT_STATE: encoder_state}
        rnn_state = sequence_decoder_utils.get_rnn_init_state(combiner_outputs, reducer, 1, hidden_size=8)
        lstm_states = sequence_decoder_utils.get_lstm_init_state(combiner_outputs, reducer, 1, hidden_size=8)

        cell_state = c if isinstance(encoder_state, tuple) else h
        expected = (h, h, cell_state) if state_size == 8 else (reduced_hidden,) * 3
        for state, expected_state in zip((rnn_state, *lstm_states), expected):
            assert torch.equal(state, expected_state[None])
