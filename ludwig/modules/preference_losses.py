"""Preference optimization loss functions beyond DPO.

Implements:
- KTO: Kahneman-Tversky Optimization (Ethayarajh et al., 2024)
- ORPO: Odds Ratio Preference Optimization (Hong et al., 2024)
- GRPO: Group Relative Policy Optimization (Shao et al., 2024, used in DeepSeek-R1)

They train models to prefer certain completions over others.
"""

import math

import torch
import torch.nn.functional as F

from ludwig.modules.dpo_loss import compute_token_log_probs, count_label_tokens


def estimate_kto_kl(
    policy_mismatched_log_probs: torch.Tensor, reference_mismatched_log_probs: torch.Tensor
) -> torch.Tensor:
    """Estimates the KL divergence that KTO uses as its reference point.

    The paper (section 4.1) estimates it on prompts paired with responses that belong to other prompts of the batch,
    and clamps it at zero, which the true divergence never goes below.

    Args:
        policy_mismatched_log_probs: [batch] summed log probs of the mismatched responses under the policy
        reference_mismatched_log_probs: [batch] same as above, under the reference model

    Returns:
        Detached scalar >= 0.

    Example:
        >>> estimate_kto_kl(torch.tensor([-1.0, -2.0]), torch.tensor([-3.0, -3.0]))
        tensor(1.5000)
    """
    return (policy_mismatched_log_probs - reference_mismatched_log_probs).mean().clamp(min=0).detach()


def kto_loss(
    policy_log_probs: torch.Tensor,
    reference_log_probs: torch.Tensor,
    is_desirable: torch.Tensor,
    kl_divergence: torch.Tensor | float,
    beta: float = 0.1,
    desirable_weight: float = 1.0,
    undesirable_weight: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Kahneman-Tversky Optimization loss (Ethayarajh et al., 2024, Eq. 7-8) on unpaired responses.

    With ``r = log pi(y|x) - log pi_ref(y|x)``, each example contributes

    - ``desirable_weight * (1 - sigmoid(beta * (r - KL)))`` if the response is desirable
    - ``undesirable_weight * (1 - sigmoid(beta * (KL - r)))`` if it is undesirable

    and the loss is the mean over all examples of the batch, whatever the mix of labels.

    Args:
        policy_log_probs: [batch] summed log probs of the responses under the policy
        reference_log_probs: [batch] summed log probs of the responses under the frozen reference model
        is_desirable: [batch] boolean label of each response
        kl_divergence: Reference point, from ``estimate_kto_kl``
        beta: Strength of the pull towards the reference model
        desirable_weight: Weight of the desirable examples, to counter label imbalance
        undesirable_weight: Weight of the undesirable examples, to counter label imbalance

    Returns:
        (mean loss, rewards). Rewards are ``beta * r`` per example, detached.

    Example:
        >>> log_probs = torch.tensor([-1.0, -2.0])
        >>> loss, _ = kto_loss(log_probs, log_probs, torch.tensor([True, False]), kl_divergence=0.0)
        >>> loss
        tensor(0.5000)
    """
    log_ratios = policy_log_probs - reference_log_probs
    is_desirable = is_desirable.bool()
    direction = torch.where(is_desirable, 1.0, -1.0)
    weights = torch.where(is_desirable, desirable_weight, undesirable_weight)
    margins = (log_ratios - kl_divergence) * direction * beta
    # 1 - sigmoid(m) rounds to zero for large positive m. Computing sigmoid(-m) via
    # logsigmoid also preserves its gradient for large negative m when it rounds to one.
    losses = weights * F.logsigmoid(-margins).exp()
    return losses.mean(), beta * log_ratios.detach()


def orpo_loss_from_log_probs(
    chosen_log_probs: torch.Tensor,
    rejected_log_probs: torch.Tensor,
    chosen_token_counts: torch.Tensor,
    rejected_token_counts: torch.Tensor,
    beta: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Odds Ratio Preference Optimization loss (Hong et al., 2024, Eq. 6-7). Needs no reference model.

    ``L = NLL(chosen) - beta * mean(log sigmoid(log(odds(chosen) / odds(rejected))))`` with ``odds(y) = p / (1 - p)``.
    ``p`` is the exponential of the *average* token log prob, as in the paper: the probability of a whole response is
    so small that its odds would reduce to the probability itself.

    Args:
        chosen_log_probs: [batch] summed log probs of the chosen responses
        rejected_log_probs: [batch] summed log probs of the rejected responses
        chosen_token_counts: [batch] number of tokens in each chosen response
        rejected_token_counts: [batch] number of tokens in each rejected response
        beta: Weight of the odds ratio term (lambda in the paper)

    Returns:
        (loss, chosen rewards, rejected rewards). Rewards are ``beta`` times the average token log prob, detached.

    Example:
        >>> log_probs, count = torch.log(torch.tensor([0.5])), torch.ones(1)
        >>> loss, _, _ = orpo_loss_from_log_probs(log_probs, log_probs, count, count, beta=1.0)
        >>> round(loss.item(), 4)  # NLL log(2), plus log(2) for an odds ratio of 1
        1.3863
    """
    # Same per-token mean as the cross-entropy of supervised fine-tuning.
    sft_loss = -chosen_log_probs.sum() / chosen_token_counts.sum().clamp(min=1)

    # A probability of exactly 1 (or a response truncated to no tokens) would have infinite odds.
    chosen_mean_log_probs = (chosen_log_probs / chosen_token_counts.clamp(min=1)).clamp(max=-1e-6)
    rejected_mean_log_probs = (rejected_log_probs / rejected_token_counts.clamp(min=1)).clamp(max=-1e-6)
    # log(1 - p) as log(-expm1(log p)), which keeps its precision as p approaches 1
    chosen_log_odds = chosen_mean_log_probs - torch.log(-torch.expm1(chosen_mean_log_probs))
    rejected_log_odds = rejected_mean_log_probs - torch.log(-torch.expm1(rejected_mean_log_probs))

    loss = sft_loss - beta * F.logsigmoid(chosen_log_odds - rejected_log_odds).mean()
    return loss, beta * chosen_mean_log_probs.detach(), beta * rejected_mean_log_probs.detach()


def orpo_loss(
    policy_chosen_logits: torch.Tensor,
    policy_rejected_logits: torch.Tensor,
    chosen_labels: torch.Tensor,
    rejected_labels: torch.Tensor,
    beta: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Computes the ORPO loss from logits. See ``orpo_loss_from_log_probs`` for the formula.

    Args:
        policy_chosen_logits: [batch, seq_len, vocab_size] on the chosen responses
        policy_rejected_logits: [batch, seq_len, vocab_size] on the rejected responses
        chosen_labels: [batch, seq_len] token IDs for chosen, -100 for masked
        rejected_labels: [batch, seq_len] token IDs for rejected, -100 for masked
        beta: Weight of the odds ratio term

    Returns:
        (loss, mean chosen reward, mean rejected reward)

    Example:
        >>> logits, labels = torch.zeros(1, 2, 2), torch.tensor([[-100, 1]])
        >>> loss, _, _ = orpo_loss(logits, logits, labels, labels, beta=1.0)
        >>> round(loss.item(), 4)
        1.3863
    """
    loss, chosen_rewards, rejected_rewards = orpo_loss_from_log_probs(
        compute_token_log_probs(policy_chosen_logits, chosen_labels),
        compute_token_log_probs(policy_rejected_logits, rejected_labels),
        count_label_tokens(chosen_labels),
        count_label_tokens(rejected_labels),
        beta=beta,
    )
    return loss, chosen_rewards.mean(), rejected_rewards.mean()


def grpo_loss(
    policy_logits: torch.Tensor,
    labels: torch.Tensor,
    rewards: torch.Tensor,
    old_log_probs: torch.Tensor | None = None,
    reference_log_probs: torch.Tensor | None = None,
    beta: float = 0.04,
    epsilon: float = 0.2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Group Relative Policy Optimization loss (Shao et al., 2024).

    GRPO is used in DeepSeek-R1 and DeepSeek-Math. Unlike PPO, it does not
    require a critic/value model. Instead, it uses group-level rewards:
    for each prompt, generate multiple completions, score them with a reward
    function, normalize rewards within the group, and use the normalized
    rewards as advantages.

    This function computes the GRPO objective for a single group of completions
    from the same prompt. The caller is responsible for generating multiple
    completions and computing rewards.

    L_GRPO = -mean(min(ratio * advantage, clip(ratio, 1-eps, 1+eps) * advantage))
             + beta * KL(policy || reference)

    where ratio = exp(log_prob_new - log_prob_old)
    and advantage = (reward - mean(reward)) / std(reward)

    Without old_log_probs the call is on-policy: the ratio is 1 in the forward pass, but gradients still flow
    through the policy log probs. A group of one completion gets zero advantage, since its std is undefined, and so does
    a group with equal rewards.
    The KL term uses the non-negative k3 estimator, exp(r) - r - 1 with r = log_ref - log_policy, computed on
    sequence-level log probs, with r capped at 20 to avoid overflow.

    Args:
        policy_logits: [group_size, seq_len, vocab_size] current policy logits
        labels: [group_size, seq_len] token IDs with -100 for masked positions
        rewards: [group_size] scalar rewards for each completion in the group
        old_log_probs: [group_size] log probs from the old policy (for importance sampling)
        reference_log_probs: [group_size] log probs from the reference model (for KL penalty)
        beta: KL penalty coefficient
        epsilon: PPO-style clipping parameter

    Returns:
        (loss, mean_advantage)

    Example:
        >>> logits, labels = torch.zeros(2, 2, 2), torch.tensor([[-100, 0], [-100, 1]])
        >>> old_log_probs = torch.log(torch.tensor([0.4, 0.5]))  # the better completion is now more likely
        >>> loss, _ = grpo_loss(logits, labels, torch.tensor([1.0, 0.0]), old_log_probs=old_log_probs)
        >>> round(loss.item(), 4)  # its ratio of 1.25 is clipped to 1.2: -(1.2 - 1) * 0.7071 / 2
        -0.0707
    """
    policy_lp = compute_token_log_probs(policy_logits, labels)
    # The epsilon of the normalization rounds to zero in float16.
    if rewards.dtype in (torch.float16, torch.bfloat16):
        rewards = rewards.float()

    # Group-relative advantage normalization (avoid NaN std on singleton groups)
    if rewards.numel() > 1:
        # The mean of equal rewards can be rounded, and the division by their tiny std would turn that into large
        # advantages. Differences from the first reward are exactly zero instead.
        rewards = rewards - rewards[0]
        advantages = (rewards - rewards.mean()) / (rewards.std() + 1e-8)
    else:
        advantages = torch.zeros_like(rewards)

    # Importance sampling ratio: use stop-grad policy_lp in on-policy mode so
    # forward ratio is 1.0 while gradients still flow through policy_lp.
    old_lp = old_log_probs.detach() if old_log_probs is not None else policy_lp.detach()
    log_importance_ratio = policy_lp - old_lp
    if old_log_probs is not None:
        # For nonnegative advantages the objective cannot use ratios above 1 + epsilon.
        # Clip before exp to avoid inf * 0 in the loss or backward pass. Negative
        # advantages still need the full ratio to penalize more likely bad completions.
        log_importance_ratio = torch.where(
            advantages >= 0, log_importance_ratio.clamp(max=math.log1p(epsilon)), log_importance_ratio
        )
    ratio = torch.exp(log_importance_ratio)

    # PPO-style clipped objective
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1 - epsilon, 1 + epsilon) * advantages
    policy_loss = -torch.min(surr1, surr2).mean()

    # Non-negative Schulman (k3) KL estimator from Shao et al. (2024):
    # KL(pi || pi_ref) ~= exp(log_pi_ref - log_pi) - (log_pi_ref - log_pi) - 1 >= 0
    kl_penalty = torch.tensor(0.0, device=policy_logits.device, dtype=policy_lp.dtype)
    if reference_log_probs is not None:
        # Only the upper side can overflow exp. Clamping the lower side too would zero the gradient
        # whenever the policy is far above the reference, and policy_lp is a sum over tokens, so gaps of
        # tens of nats are common. Past the upper bound the penalty saturates and stops pulling.
        log_ratio = (reference_log_probs.detach() - policy_lp).clamp(max=20.0)
        # Subtract 1 inside expm1 to retain the small penalty when the policies nearly match.
        kl_penalty = (torch.expm1(log_ratio) - log_ratio).mean()

    loss = policy_loss + beta * kl_penalty

    return loss, advantages.mean().detach()
