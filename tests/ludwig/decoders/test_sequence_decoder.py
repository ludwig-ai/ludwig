import pytest
import torch

from ludwig.constants import ENCODER_OUTPUT, ENCODER_OUTPUT_STATE, HIDDEN, LOGITS
from ludwig.decoders.sequence_decoders import (
    LSTMDecoder,
    RNNDecoder,
    SequenceGeneratorDecoder,
    SequenceLSTMDecoder,
    SequenceRNNDecoder,
    SequenceTransformerDecoder,
)
from ludwig.encoders.sequence_encoders import StackedRNN
from ludwig.utils.misc_utils import set_random_seed
from tests.integration_tests.parameter_update_utils import check_module_parameters_updated

RANDOM_SEED = 1919


@pytest.mark.parametrize("cell_type", ["rnn", "gru"])
@pytest.mark.parametrize("num_layers", [1, 2])
@pytest.mark.parametrize("batch_size", [20, 1])
def test_rnn_decoder(cell_type, num_layers, batch_size):
    hidden_size = 256
    vocab_size = 50

    input = torch.randint(vocab_size, size=(batch_size,))
    initial_hidden = torch.zeros(num_layers, batch_size, hidden_size)
    rnn_decoder = RNNDecoder(hidden_size, vocab_size, cell_type, num_layers=num_layers)

    output = rnn_decoder(input, initial_hidden)

    assert len(output) == 2
    assert list(output[0].size()) == [batch_size, 1, vocab_size]
    assert list(output[1].size()) == [num_layers, batch_size, hidden_size]


@pytest.mark.parametrize("num_layers", [1, 2])
@pytest.mark.parametrize("batch_size", [20, 1])
def test_lstm_decoder(num_layers, batch_size):
    hidden_size = 256
    vocab_size = 50

    input = torch.randint(vocab_size, size=(batch_size,))
    initial_hidden = torch.zeros(num_layers, batch_size, hidden_size)
    initial_cell_state = torch.zeros(num_layers, batch_size, hidden_size)
    lstm_decoder = LSTMDecoder(hidden_size, vocab_size, num_layers=num_layers)

    output = lstm_decoder(input, initial_hidden, initial_cell_state)

    assert len(output) == 3
    assert list(output[0].size()) == [batch_size, 1, vocab_size]
    assert list(output[1].size()) == [num_layers, batch_size, hidden_size]
    assert list(output[2].size()) == [num_layers, batch_size, hidden_size]


@pytest.mark.parametrize("cell_type", ["rnn", "gru"])
@pytest.mark.parametrize("num_layers", [1, 2])
@pytest.mark.parametrize("batch_size", [20, 1])
def test_sequence_rnn_decoder(cell_type, num_layers, batch_size):
    hidden_size = 256
    vocab_size = 50
    max_sequence_length = 10

    # make repeatable
    set_random_seed(RANDOM_SEED)

    combiner_outputs = {HIDDEN: torch.rand([batch_size, hidden_size])}
    sequence_rnn_decoder = SequenceRNNDecoder(
        hidden_size, vocab_size, max_sequence_length, cell_type, num_layers=num_layers
    )

    output = sequence_rnn_decoder(combiner_outputs, target=None)

    assert list(output.size()) == [batch_size, max_sequence_length, vocab_size]

    # check for parameter updating
    target = torch.randn(output.shape)
    fpc, tpc, upc, not_updated = check_module_parameters_updated(sequence_rnn_decoder, (combiner_outputs, None), target)
    assert upc == tpc, f"Failed to update parameters. Parameters not updated: {not_updated}"


@pytest.mark.parametrize("num_layers", [1, 2])
@pytest.mark.parametrize("batch_size", [20, 1])
def test_sequence_lstm_decoder(num_layers, batch_size):
    hidden_size = 256
    vocab_size = 50
    max_sequence_length = 10

    # make repeatable
    set_random_seed(RANDOM_SEED)

    combiner_outputs = {HIDDEN: torch.rand([batch_size, hidden_size])}
    sequence_lstm_decoder = SequenceLSTMDecoder(hidden_size, vocab_size, max_sequence_length, num_layers=num_layers)

    output = sequence_lstm_decoder(combiner_outputs, target=None)

    assert list(output.size()) == [batch_size, max_sequence_length, vocab_size]

    # check for parameter updating
    target = torch.randn(output.shape)
    fpc, tpc, upc, not_updated = check_module_parameters_updated(
        sequence_lstm_decoder, (combiner_outputs, None), target
    )
    assert upc == tpc, f"Failed to update parameters. Parameters not updated: {not_updated}"


@pytest.mark.parametrize("beam_width", [1, 2])
@pytest.mark.parametrize("cell_type", ["gru", "lstm"])
@pytest.mark.parametrize("encoder_cell_type", ["gru", "lstm"])
@pytest.mark.parametrize(
    "encoder_parameters",
    [{"bidirectional": True}, {"reduce_output": None, "bidirectional": True}, {"num_fc_layers": 1}],
)
def test_sequence_generator_decoder_after_rnn_encoder(encoder_parameters, encoder_cell_type, cell_type, beam_width):
    """The state of these encoders does not have the size of their output, which is the one of the decoder."""
    set_random_seed(RANDOM_SEED)
    encoder = StackedRNN(
        vocab=list("abcd"),
        max_sequence_length=6,
        cell_type=encoder_cell_type,
        embedding_size=8,
        state_size=8,
        hidden_size=8,
        output_size=12,
        **encoder_parameters,
    )
    encoder_outputs = encoder(torch.randint(4, size=(3, 6)))
    combiner_outputs = {
        HIDDEN: encoder_outputs[ENCODER_OUTPUT],
        ENCODER_OUTPUT_STATE: encoder_outputs[ENCODER_OUTPUT_STATE],
    }
    decoder = SequenceGeneratorDecoder(
        vocab_size=5,
        max_sequence_length=4,
        cell_type=cell_type,
        input_size=encoder.output_shape[-1],
        beam_width=beam_width,
    )

    assert decoder(combiner_outputs, target=torch.randint(5, size=(3, 4)))[LOGITS].shape == (3, 4, 5)
    if beam_width == 1:
        assert decoder(combiner_outputs)[LOGITS].shape == (3, 4, 5)


@pytest.mark.parametrize("cell_type", ["rnn", "gru", "lstm"])
@pytest.mark.parametrize("num_layers", [1, 2])
@pytest.mark.parametrize("batch_size", [20, 1])
def test_sequence_generator_decoder(cell_type, num_layers, batch_size):
    hidden_size = 256
    vocab_size = 50
    max_sequence_length = 10

    # make repeatable
    set_random_seed(RANDOM_SEED)

    combiner_outputs = {HIDDEN: torch.rand([batch_size, hidden_size])}
    sequence_rnn_decoder = SequenceGeneratorDecoder(
        input_size=hidden_size,
        vocab_size=vocab_size,
        max_sequence_length=max_sequence_length,
        cell_type=cell_type,
        num_layers=num_layers,
    )

    output = sequence_rnn_decoder(combiner_outputs, target=None)

    assert list(output[LOGITS].size()) == [batch_size, max_sequence_length, vocab_size]

    # check for parameter updating
    target = torch.randn(output[LOGITS].shape)
    fpc, tpc, upc, not_updated = check_module_parameters_updated(sequence_rnn_decoder, (combiner_outputs, None), target)
    assert upc == tpc, f"Failed to update parameters. Parameters not updated: {not_updated}"


def _get_log_probabilities(decoder, hidden, sequences):
    """Returns the log probabilities of sequences [num_sequences, length] for one example, from teacher forcing."""
    logits = decoder({HIDDEN: hidden.expand(len(sequences), -1)}, target=sequences)[LOGITS]
    return torch.log_softmax(logits, -1).gather(2, sequences.unsqueeze(-1)).sum(dim=(1, 2))


@pytest.mark.parametrize(
    "decoder_class, parameters",
    [
        (SequenceGeneratorDecoder, {"cell_type": "rnn"}),
        (SequenceGeneratorDecoder, {"cell_type": "gru", "num_layers": 2}),
        (SequenceGeneratorDecoder, {"cell_type": "lstm"}),
        (SequenceGeneratorDecoder, {"cell_type": "lstm", "num_layers": 2}),
        (SequenceTransformerDecoder, {"d_model": 16, "num_heads": 2}),
    ],
)
@torch.no_grad()
def test_beam_search(decoder_class, parameters):
    """A beam that is wide enough for all sequences finds the most likely one, unlike greedy decoding."""
    vocab_size, length = 4, 4
    all_sequences = torch.cartesian_prod(*[torch.arange(vocab_size)] * length)
    num_better_than_greedy = 0
    for seed in range(8):
        set_random_seed(seed)
        decoder = decoder_class(
            vocab_size=vocab_size,
            max_sequence_length=length,
            input_size=16,
            beam_width=vocab_size**length,
            **parameters,
        ).eval()
        hidden = torch.randn(3, 16)

        predictions = decoder({HIDDEN: hidden})[LOGITS].argmax(-1)

        decoder.beam_width = 1
        greedy_predictions = decoder({HIDDEN: hidden})[LOGITS].argmax(-1)
        for example in range(3):
            log_probabilities = _get_log_probabilities(decoder, hidden[example : example + 1], all_sequences)
            assert predictions[example].tolist() == all_sequences[log_probabilities.argmax()].tolist()
            num_better_than_greedy += predictions[example].tolist() != greedy_predictions[example].tolist()
    assert num_better_than_greedy > 0


@pytest.mark.parametrize("beam_width", [2, 3, 10])
@torch.no_grad()
def test_beam_search_finds_better_sequences_than_greedy_decoding(beam_width):
    set_random_seed(RANDOM_SEED)
    decoder = SequenceGeneratorDecoder(vocab_size=6, max_sequence_length=5, input_size=16, beam_width=beam_width).eval()
    hidden = torch.randn(20, 16)
    predictions = decoder({HIDDEN: hidden})[LOGITS].argmax(-1)
    decoder.beam_width = 1
    greedy_predictions = decoder({HIDDEN: hidden})[LOGITS].argmax(-1)

    def get_mean_log_probability(sequences):
        return torch.cat([_get_log_probabilities(decoder, h[None], s[None]) for h, s in zip(hidden, sequences)]).mean()

    assert get_mean_log_probability(predictions) > get_mean_log_probability(greedy_predictions)
