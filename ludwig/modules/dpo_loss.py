"""Direct Preference Optimization (DPO) loss function.

Implements the DPO loss from Rafailov et al., "Direct Preference Optimization:
Your Language Model is Secretly a Reward Model", NeurIPS 2023.

DPO trains a language model to prefer "chosen" completions over "rejected" ones
by optimizing:
    L_DPO = -log(sigmoid(beta * (log_ratio_chosen - log_ratio_rejected)))

where log_ratio = log(pi(y|x)) - log(pi_ref(y|x)) for policy pi and reference pi_ref.
"""

import torch
import torch.nn.functional as F


def compute_token_log_probs(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Compute per-token log probabilities from logits and labels.

    Args:
        logits: [batch, seq_len, vocab_size]
        labels: [batch, seq_len] with -100 for tokens to ignore

    Returns:
        Per-example sum of log probabilities (only for non-ignored tokens), in float32 for half precision logits.
        Shape: [batch]

    Example:
        >>> logits, labels = torch.zeros(1, 3, 4), torch.tensor([[-100, -100, 1]])
        >>> round(compute_token_log_probs(logits, labels).item(), 4)  # log(1 / 4) for the only scored token
        -1.3863
    """
    # Shift for next-token prediction: logits predict next token
    shift_labels = labels[:, 1:].contiguous()
    ignored = shift_labels == -100

    # Mask before log_softmax so an all -inf row cannot produce NaN gradients.
    shift_logits = logits[:, :-1, :].masked_fill(ignored.unsqueeze(-1), 0.0)
    log_probs = F.log_softmax(shift_logits, dim=-1)
    per_token_log_probs = log_probs.gather(dim=-1, index=shift_labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    # A sum over many tokens is off by several nats in half precision. The logits keep their dtype to save memory.
    if per_token_log_probs.dtype in (torch.float16, torch.bfloat16):
        per_token_log_probs = per_token_log_probs.float()

    return per_token_log_probs.masked_fill(ignored, 0.0).sum(dim=-1)


def count_label_tokens(labels: torch.Tensor) -> torch.Tensor:
    """Counts the tokens per example that ``compute_token_log_probs`` sums over.

    Args:
        labels: [batch, seq_len] with -100 for tokens to ignore

    Returns:
        Number of scored tokens per example. Shape: [batch]

    Example:
        >>> count_label_tokens(torch.tensor([[-100, 5, 6], [-100, -100, 7]]))
        tensor([2, 1])
    """
    return (labels[:, 1:] != -100).sum(dim=-1)


def dpo_loss_from_log_probs(
    policy_chosen_log_probs: torch.Tensor,
    policy_rejected_log_probs: torch.Tensor,
    reference_chosen_log_probs: torch.Tensor,
    reference_rejected_log_probs: torch.Tensor,
    chosen_token_counts: torch.Tensor,
    rejected_token_counts: torch.Tensor,
    beta: float = 0.1,
    label_smoothing: float = 0.0,
    loss_type: str = "sigmoid",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Computes the DPO loss from the summed log probs of each response.

    - ``sigmoid`` (Rafailov et al., 2023, Eq. 7): ``-log sigmoid(beta * (r_chosen - r_rejected))`` with
      ``r = log pi(y|x) - log pi_ref(y|x)``. Label smoothing is the conservative DPO variant.
    - ``ipo`` (Azar et al., 2023, Eq. 17): ``(r_chosen - r_rejected - 1 / (2 * beta))^2``. ``beta`` is the paper's tau
      and does not scale the log ratios, which are averaged per token as in TRL: summed ones would make the target
      margin depend on the response length.

    Args:
        policy_chosen_log_probs: [batch] summed log probs of the chosen responses under the policy
        policy_rejected_log_probs: [batch] summed log probs of the rejected responses under the policy
        reference_chosen_log_probs: [batch] same as above, under the frozen reference model
        reference_rejected_log_probs: [batch] same as above, under the frozen reference model
        chosen_token_counts: [batch] number of tokens in each chosen response (only used by ``ipo``)
        rejected_token_counts: [batch] number of tokens in each rejected response (only used by ``ipo``)
        beta: Strength of the pull towards the reference model
        label_smoothing: Assumed probability that a preference label is flipped (only used by ``sigmoid``)
        loss_type: "sigmoid" or "ipo"

    Returns:
        (mean loss, chosen rewards, rejected rewards). Rewards are ``beta * r`` per example, detached, with the
        per-token ``r`` for ``ipo``, so that their margin agrees with the loss.

    Example:
        >>> zeros, count = torch.zeros(1), torch.ones(1)
        >>> loss, _, _ = dpo_loss_from_log_probs(zeros, zeros, zeros, zeros, count, count)
        >>> round(loss.item(), 4)  # log(2): the policy still equals the reference
        0.6931
    """
    chosen_log_ratios = policy_chosen_log_probs - reference_chosen_log_probs
    rejected_log_ratios = policy_rejected_log_probs - reference_rejected_log_probs

    if loss_type == "ipo":
        chosen_log_ratios = chosen_log_ratios / chosen_token_counts.clamp(min=1)
        rejected_log_ratios = rejected_log_ratios / rejected_token_counts.clamp(min=1)

    if loss_type == "sigmoid":
        margins = beta * (chosen_log_ratios - rejected_log_ratios)
        losses = -F.logsigmoid(margins) * (1 - label_smoothing) - F.logsigmoid(-margins) * label_smoothing
    elif loss_type == "ipo":
        losses = (chosen_log_ratios - rejected_log_ratios - 1 / (2 * beta)) ** 2
    else:
        raise ValueError(f"Unknown DPO loss type: {loss_type}. Use 'sigmoid' or 'ipo'.")

    return losses.mean(), beta * chosen_log_ratios.detach(), beta * rejected_log_ratios.detach()


def dpo_loss(
    policy_chosen_logits: torch.Tensor,
    policy_rejected_logits: torch.Tensor,
    chosen_labels: torch.Tensor,
    rejected_labels: torch.Tensor,
    reference_chosen_log_probs: torch.Tensor | None = None,
    reference_rejected_log_probs: torch.Tensor | None = None,
    beta: float = 0.1,
    label_smoothing: float = 0.0,
    loss_type: str = "sigmoid",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Computes the DPO loss from logits. See ``dpo_loss_from_log_probs`` for the formulas.

    Args:
        policy_chosen_logits: [batch, seq_len, vocab_size] from policy model on chosen text
        policy_rejected_logits: [batch, seq_len, vocab_size] from policy model on rejected text
        chosen_labels: [batch, seq_len] token IDs for chosen, -100 for masked
        rejected_labels: [batch, seq_len] token IDs for rejected, -100 for masked
        reference_chosen_log_probs: [batch] summed reference model log probs. None treats them as 0, which is only
            the DPO objective if the reference finds both responses equally likely.
        reference_rejected_log_probs: [batch] summed reference model log probs, None as above
        beta: Temperature parameter controlling deviation from reference (typical: 0.1-0.5)
        label_smoothing: Smoothing factor for label targets (0 = no smoothing)
        loss_type: "sigmoid" (standard DPO) or "ipo" (identity preference optimization)

    Returns:
        (loss, mean chosen reward, mean rejected reward)

    Example:
        >>> logits, labels = torch.zeros(1, 3, 4), torch.tensor([[-100, 1, 2]])
        >>> loss, _, _ = dpo_loss(logits, logits, labels, labels)
        >>> round(loss.item(), 4)
        0.6931
    """
    policy_chosen_log_probs = compute_token_log_probs(policy_chosen_logits, chosen_labels)
    policy_rejected_log_probs = compute_token_log_probs(policy_rejected_logits, rejected_labels)
    if reference_chosen_log_probs is None:
        reference_chosen_log_probs = torch.zeros_like(policy_chosen_log_probs)
    if reference_rejected_log_probs is None:
        reference_rejected_log_probs = torch.zeros_like(policy_rejected_log_probs)

    loss, chosen_rewards, rejected_rewards = dpo_loss_from_log_probs(
        policy_chosen_log_probs,
        policy_rejected_log_probs,
        reference_chosen_log_probs,
        reference_rejected_log_probs,
        count_label_tokens(chosen_labels),
        count_label_tokens(rejected_labels),
        beta=beta,
        label_smoothing=label_smoothing,
        loss_type=loss_type,
    )
    return loss, chosen_rewards.mean(), rejected_rewards.mean()
