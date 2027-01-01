import torch


def get_used_tokens_for_ecd(inputs: dict[str, torch.Tensor], targets: dict[str, torch.Tensor]) -> int:
    """Returns the number of used tokens for an ECD model.

    The number of used tokens is the total size of the input and output tensors, which corresponds to 1 token for
    binary, category, and number features, and variable number of tokens for text features, for each example in the
    batch.

    Args:
        inputs: The input tensors for one forward pass through ecd.
        targets: The target tensors for one forward pass through ecd.
    """
    used_tokens = 0
    for input_feature_tensor in inputs.values():
        used_tokens += torch.flatten(input_feature_tensor).shape[0]
    if targets is not None:
        # targets may be None for evaluation.
        for output_feature_tensor in targets.values():
            used_tokens += torch.flatten(output_feature_tensor).shape[0]
    return used_tokens


def get_used_tokens_for_llm(model_inputs: torch.Tensor, tokenizer, attention_mask: torch.Tensor | None = None) -> int:
    """Returns the number of used tokens for an LLM model.

    Args:
        model_inputs: torch.Tensor with the merged input and target IDs.
        tokenizer: The tokenizer used to encode the inputs.
        attention_mask: Which positions are real tokens, including EOS when it shares the padding id.

    Returns:
        The total number of non-pad tokens, for all examples in the batch.
    """
    if attention_mask is not None:
        return attention_mask.sum().item()
    return torch.sum(model_inputs != tokenizer.pad_token_id).item()
