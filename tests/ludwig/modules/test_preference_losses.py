"""Tests for KTO, ORPO, and GRPO loss functions."""

import torch

from ludwig.modules.dpo_loss import compute_token_log_probs
from ludwig.modules.preference_losses import grpo_loss, kto_loss, orpo_loss

BATCH = 4
SEQ_LEN = 20
VOCAB = 100


def _random_inputs():
    chosen_logits = torch.randn(BATCH, SEQ_LEN, VOCAB)
    rejected_logits = torch.randn(BATCH, SEQ_LEN, VOCAB)
    chosen_labels = torch.randint(0, VOCAB, (BATCH, SEQ_LEN))
    rejected_labels = torch.randint(0, VOCAB, (BATCH, SEQ_LEN))
    return chosen_logits, rejected_logits, chosen_labels, rejected_labels


class TestKTOLoss:
    def test_basic(self):
        loss, cr, rr = kto_loss(*_random_inputs())
        assert torch.isfinite(loss)
        assert loss.shape == ()

    def test_gradient_flow(self):
        chosen_logits = torch.randn(BATCH, SEQ_LEN, VOCAB, requires_grad=True)
        rejected_logits = torch.randn(BATCH, SEQ_LEN, VOCAB, requires_grad=True)
        labels = torch.randint(0, VOCAB, (BATCH, SEQ_LEN))
        loss, _, _ = kto_loss(chosen_logits, rejected_logits, labels, labels)
        loss.backward()
        assert chosen_logits.grad is not None
        assert rejected_logits.grad is not None


class TestORPOLoss:
    def test_basic(self):
        loss, cr, rr = orpo_loss(*_random_inputs())
        assert torch.isfinite(loss)
        assert loss.shape == ()

    def test_gradient_flow(self):
        chosen_logits = torch.randn(BATCH, SEQ_LEN, VOCAB, requires_grad=True)
        rejected_logits = torch.randn(BATCH, SEQ_LEN, VOCAB, requires_grad=True)
        labels = torch.randint(0, VOCAB, (BATCH, SEQ_LEN))
        loss, _, _ = orpo_loss(chosen_logits, rejected_logits, labels, labels)
        loss.backward()
        assert chosen_logits.grad is not None


class TestGRPOLoss:
    def test_basic(self):
        logits = torch.randn(BATCH, SEQ_LEN, VOCAB)
        labels = torch.randint(0, VOCAB, (BATCH, SEQ_LEN))
        rewards = torch.randn(BATCH)
        loss, adv = grpo_loss(logits, labels, rewards)
        assert torch.isfinite(loss)
        assert loss.shape == ()

    def test_with_old_log_probs(self):
        logits = torch.randn(BATCH, SEQ_LEN, VOCAB)
        labels = torch.randint(0, VOCAB, (BATCH, SEQ_LEN))
        rewards = torch.randn(BATCH)
        old_lp = torch.randn(BATCH)
        loss, _ = grpo_loss(logits, labels, rewards, old_log_probs=old_lp)
        assert torch.isfinite(loss)

    def test_with_reference(self):
        logits = torch.randn(BATCH, SEQ_LEN, VOCAB)
        labels = torch.randint(0, VOCAB, (BATCH, SEQ_LEN))
        rewards = torch.randn(BATCH)
        ref_lp = torch.randn(BATCH)
        loss, _ = grpo_loss(logits, labels, rewards, reference_log_probs=ref_lp)
        assert torch.isfinite(loss)

    def test_gradient_flow(self):
        logits = torch.randn(BATCH, SEQ_LEN, VOCAB, requires_grad=True)
        labels = torch.randint(0, VOCAB, (BATCH, SEQ_LEN))
        # Rewards must be detached (they come from a reward model, not the policy)
        # but old_log_probs connect to the policy graph
        rewards = torch.randn(BATCH)
        old_lp = compute_token_log_probs(logits.detach(), labels)
        loss, _ = grpo_loss(logits, labels, rewards, old_log_probs=old_lp.detach())
        loss.backward()
        assert logits.grad is not None

    def test_gradient_flow_without_old_log_probs(self):
        torch.manual_seed(0)
        logits = torch.randn(2, SEQ_LEN, VOCAB, requires_grad=True)
        labels = torch.randint(0, VOCAB, (2, SEQ_LEN))
        rewards = torch.tensor([1.0, -1.0])

        lp_before = compute_token_log_probs(logits.detach(), labels)
        loss, _ = grpo_loss(logits, labels, rewards)
        assert loss.requires_grad
        loss.backward()

        assert logits.grad is not None
        assert torch.isfinite(logits.grad).all()
        assert logits.grad.abs().sum() > 0

        # A gradient descent step should raise log-prob of the higher-reward completion
        # and lower log-prob of the lower-reward completion.
        updated_logits = logits.detach() - 0.01 * logits.grad
        lp_after = compute_token_log_probs(updated_logits, labels)
        assert lp_after[0] > lp_before[0]
        assert lp_after[1] < lp_before[1]

    def test_singleton_group_no_nan(self):
        logits = torch.randn(1, SEQ_LEN, VOCAB, requires_grad=True)
        labels = torch.randint(0, VOCAB, (1, SEQ_LEN))
        rewards = torch.tensor([1.0])

        loss, adv = grpo_loss(logits, labels, rewards)
        assert torch.isfinite(loss)
        assert torch.isfinite(adv)
        assert adv.item() == 0.0
        loss.backward()
        assert logits.grad is not None
        assert torch.isfinite(logits.grad).all()

    def test_kl_penalty_non_negative_and_pulls_toward_reference(self):
        torch.manual_seed(1)
        logits = torch.randn(BATCH, SEQ_LEN, VOCAB, requires_grad=True)
        labels = torch.randint(0, VOCAB, (BATCH, SEQ_LEN))
        # Equal rewards zero out policy_loss so the loss equals beta * kl_penalty.
        rewards = torch.ones(BATCH)
        base_lp = compute_token_log_probs(logits.detach(), labels)

        # Matching policy and reference yields zero KL.
        loss_same, _ = grpo_loss(logits, labels, rewards, reference_log_probs=base_lp, beta=0.1)
        assert torch.isclose(loss_same, torch.tensor(0.0), atol=1e-6)

        # Policy below reference must still incur a strictly positive KL penalty
        # and pull policy log-probs upward toward reference (not downward toward -inf).
        loss_below, _ = grpo_loss(logits, labels, rewards, reference_log_probs=base_lp + 1.0, beta=0.1)
        assert loss_below.item() > 0.0
        loss_below.backward()
        assert logits.grad is not None
        updated_lp = compute_token_log_probs(logits.detach() - 0.01 * logits.grad, labels)
        assert (updated_lp > base_lp).all()

        # Policy above reference must also incur a strictly positive KL penalty.
        logits.grad = None
        loss_above, _ = grpo_loss(logits, labels, rewards, reference_log_probs=base_lp - 1.0, beta=0.1)
        assert loss_above.item() > 0.0

    def test_kl_penalty_keeps_pulling_when_policy_far_above_reference(self):
        # policy_lp is a sum over tokens, so gaps of tens of nats are common for long completions.
        torch.manual_seed(2)
        logits = torch.randn(BATCH, SEQ_LEN, VOCAB, requires_grad=True)
        labels = torch.randint(0, VOCAB, (BATCH, SEQ_LEN))
        rewards = torch.ones(BATCH)
        base_lp = compute_token_log_probs(logits.detach(), labels)

        loss, _ = grpo_loss(logits, labels, rewards, reference_log_probs=base_lp - 30.0, beta=0.1)
        assert torch.isfinite(loss)
        loss.backward()

        updated_lp = compute_token_log_probs(logits.detach() - 0.01 * logits.grad, labels)
        assert (updated_lp < base_lp).all()
