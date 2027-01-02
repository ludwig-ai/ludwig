"""Sequence packing for efficient LLM training.

Puts several short sequences into each row of a batch, instead of padding every sequence to the longest one. Position ids
that restart with each sequence keep them independent of each other: transformers derives the attention mask from them.

Config:
    trainer:
      type: finetune
      packing: true
      packing_max_sequences_per_pack: 8

Based on: Krell et al., "Efficient Sequence Packing without Cross-contamination", 2021
"""

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch

from ludwig.constants import IGNORE_INDEX_TOKEN_ID

logger = logging.getLogger(__name__)


@dataclass
class PackedSequences:
    """Sequences packed into rows of the same length.

    All tensors are [num_packs, length].
    """

    input_ids: torch.Tensor
    target_ids: torch.Tensor
    position_ids: torch.Tensor
    num_tokens: int  # After truncation, before padding the packs.


def _assign_to_packs(lengths: list[int], max_length: int, max_sequences_per_pack: int) -> list[list[int]]:
    """Returns the indices of the sequences of each pack: the longest sequences first, each in the first that fits."""
    packs: list[list[int]] = []
    remaining: list[int] = []
    for index in sorted(range(len(lengths)), key=lambda i: lengths[i], reverse=True):
        for pack, space in enumerate(remaining):
            if space >= lengths[index] and len(packs[pack]) < max_sequences_per_pack:
                packs[pack].append(index)
                remaining[pack] -= lengths[index]
                break
        else:
            packs.append([index])
            remaining.append(max_length - lengths[index])
    return packs


def pack_sequences(
    input_ids: Sequence[torch.Tensor],
    target_ids: Sequence[torch.Tensor],
    max_length: int,
    pad_token_id: int = 0,
    max_sequences_per_pack: int = 8,
) -> PackedSequences:
    """Packs sequences of different lengths into rows.

    Args:
        input_ids: Token ids of each sequence, without padding.
        target_ids: Targets of each sequence, as long as its token ids.
        max_length: Maximum length of a row. Rows are only as long as the fullest one.
        pad_token_id: Token id at the end of rows that are not full.
        max_sequences_per_pack: Maximum number of sequences in a row.

    Returns:
        The packed sequences.

    Example:
        >>> packed = pack_sequences([torch.tensor([5, 6]), torch.tensor([7])], [torch.tensor([-100, 6]),
        ...                         torch.tensor([7])], max_length=8)
        >>> packed.input_ids, packed.position_ids
        (tensor([[5, 6, 7]]), tensor([[0, 1, 0]]))
    """
    lengths = [sequence.shape[0] for sequence in input_ids]
    if max(lengths) > max_length:
        raise ValueError(f"Cannot pack a sequence of {max(lengths)} tokens into rows of at most {max_length} tokens.")

    packs = _assign_to_packs(lengths, max_length, max_sequences_per_pack)
    row_length = max(sum(lengths[index] for index in pack) for pack in packs)
    shape, device = (len(packs), row_length), input_ids[0].device
    packed_ids = torch.full(shape, pad_token_id, dtype=torch.long, device=device)
    packed_targets = torch.full(shape, IGNORE_INDEX_TOKEN_ID, dtype=torch.long, device=device)
    # Every padding token is a sequence of its own, so nothing attends to it.
    position_ids = torch.zeros(shape, dtype=torch.long, device=device)

    for row, pack in enumerate(packs):
        start = 0
        for index in pack:
            end = start + lengths[index]
            packed_ids[row, start:end] = input_ids[index]
            packed_targets[row, start:end] = target_ids[index]
            packed_targets[row, start] = IGNORE_INDEX_TOKEN_ID  # what comes before belongs to another sequence
            position_ids[row, start:end] = torch.arange(lengths[index], device=device)
            start = end

    logger.debug(f"Packed {len(lengths)} sequences into {len(packs)} rows of {row_length} tokens.")
    return PackedSequences(packed_ids, packed_targets, position_ids, sum(lengths))


def unpack_sequences(packed: torch.Tensor, position_ids: torch.Tensor, padding_value: int) -> torch.Tensor:
    """Puts each sequence of packed rows into a row of its own.

    Args:
        packed: [num_packs, length] values of the tokens.
        position_ids: [num_packs, length] position ids of the packed sequences.
        padding_value: Value after the end of the shorter sequences.

    Returns:
        [num_sequences, longest sequence] values. Every padding token of the packed rows is a sequence too.

    Example:
        >>> unpack_sequences(torch.tensor([[5, 6, 7]]), torch.tensor([[0, 1, 0]]), padding_value=-100)
        tensor([[   5,    6],
                [   7, -100]])
    """
    is_start = position_ids.flatten() == 0
    lengths = torch.bincount(is_start.cumsum(0) - 1).tolist()
    return torch.nn.utils.rnn.pad_sequence(
        packed.flatten().split(lengths), batch_first=True, padding_value=padding_value
    )


def keeps_packed_sequences_apart(
    compute_logits: Callable[[torch.Tensor, torch.Tensor], torch.Tensor], device: torch.device
) -> bool:
    """Checks that a model does not mix the sequences of a row, by changing one and looking at the output of another.

    Models with recurrent layers mix them, for example, because these layers do not use an attention mask.

    Args:
        compute_logits: Returns the [batch, length, vocabulary] logits for token ids and position ids.
        device: Device of the model.

    Returns:
        Whether the logits of the second of two sequences are the same for two different first ones.

    Example:
        >>> keeps_packed_sequences_apart(lambda ids, positions: model(ids, position_ids=positions).logits, device)
        True
    """
    token_ids = torch.tensor([[1, 2, 3, 4, 5, 6], [4, 3, 1, 4, 5, 6]], device=device)
    position_ids = torch.tensor([[0, 1, 2, 0, 1, 2]] * 2, device=device)
    logits, other_logits = compute_logits(token_ids, position_ids)[:, 3:]
    # Kernels of some devices are not exactly reproducible.
    return torch.allclose(logits, other_logits, rtol=0, atol=1e-3 * logits.abs().max().item())
