"""Tests for KTO, ORPO, and GRPO loss functions."""

import math

import pytest
import torch
import torch.nn.functional as F

from ludwig.modules.dpo_loss import compute_token_log_probs
from ludwig.modules.preference_losses import (
    estimate_kto_kl,
    grpo_loss,
    kto_loss,
    orpo_loss,
    orpo_loss_from_log_probs,
)

BATCH = 4
SEQ_LEN = 20
VOCAB = 100


def _random_inputs():
    chosen_logits = torch.randn(BATCH, SEQ_LEN, VOCAB)
    rejected_logits = torch.randn(BATCH, SEQ_LEN, VOCAB)
    chosen_labels = torch.randint(0, VOCAB, (BATCH, SEQ_LEN))
    rejected_labels = torch.randint(0, VOCAB, (BATCH, SEQ_LEN))
    return chosen_logits, rejected_logits, chosen_labels, rejected_labels


def _sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


class TestKTOLoss:
    # Log ratios to the reference: +2 (desirable), +1 (undesirable), -3 (undesirable)
    POLICY = torch.tensor([-3.0, -4.0, -8.0])
    REFERENCE = torch.tensor([-5.0, -5.0, -5.0])
    IS_DESIRABLE = torch.tensor([True, False, False])

    def test_hand_computed_value(self):
        loss, rewards = kto_loss(self.POLICY, self.REFERENCE, self.IS_DESIRABLE, 0.5, beta=0.4)
        expected = [1 - _sigmoid(0.4 * (2 - 0.5)), 1 - _sigmoid(0.4 * (0.5 - 1)), 1 - _sigmoid(0.4 * (0.5 + 3))]
        assert loss.item() == pytest.approx(sum(expected) / 3)
        assert rewards.tolist() == pytest.approx([0.8, 0.4, -1.2])

    def test_weights(self):
        loss, _ = kto_loss(
            self.POLICY, self.REFERENCE, self.IS_DESIRABLE, 0.5, 0.4, desirable_weight=3.0, undesirable_weight=0.5
        )
        expected = [
            3 * (1 - _sigmoid(0.4 * (2 - 0.5))),
            0.5 * (1 - _sigmoid(0.4 * (0.5 - 1))),
            0.5 * (1 - _sigmoid(0.4 * (0.5 + 3))),
        ]
        assert loss.item() == pytest.approx(sum(expected) / 3)

    def test_gradient_follows_the_labels(self):
        policy = torch.zeros(2, requires_grad=True)
        loss, rewards = kto_loss(policy, torch.zeros(2), torch.tensor([True, False]), 0.0)
        loss.backward()
        assert policy.grad[0] < 0 < policy.grad[1]
        assert not rewards.requires_grad

    @pytest.mark.parametrize(
        "margin,dtype", [(15, torch.float32), (20, torch.float32), (-20, torch.float32), (40, torch.float64)]
    )
    def test_loss_and_gradients_at_large_margins(self, margin, dtype):
        # A gap of 200 nats over a whole response gives a margin of 20 at the default beta.
        policy = torch.tensor([-500 + 10 * margin, -500 - 10 * margin], dtype=dtype, requires_grad=True)
        reference = torch.full_like(policy, -500.0)

        loss, _ = kto_loss(policy, reference, torch.tensor([True, False]), 0.0)
        loss.backward()

        expected_grad = 0.1 * _sigmoid(margin) * _sigmoid(-margin) / 2
        tolerance = 1e-6 if dtype == torch.float32 else 1e-12
        assert loss.item() == pytest.approx(_sigmoid(-margin), rel=tolerance, abs=0)
        assert policy.grad.tolist() == pytest.approx([-expected_grad, expected_grad], rel=tolerance, abs=0)

    @pytest.mark.parametrize("is_desirable", [True, False])
    def test_batch_with_a_single_kind_of_label(self, is_desirable):
        loss, _ = kto_loss(torch.zeros(2), torch.zeros(2), torch.tensor([is_desirable] * 2), 0.0)
        assert loss.item() == pytest.approx(0.5)

    def test_kl_estimate(self):
        assert estimate_kto_kl(torch.tensor([-1.0, -4.0]), torch.tensor([-3.0, -5.0])).item() == pytest.approx(1.5)

    def test_kl_estimate_is_clamped_at_zero_and_detached(self):
        kl = estimate_kto_kl(torch.tensor([-4.0], requires_grad=True), torch.tensor([-1.0]))
        assert kl.item() == 0.0
        assert not kl.requires_grad


class TestORPOLoss:
    def test_hand_computed_value(self):
        # Mean token probabilities: chosen 0.8 over 2 tokens, rejected 0.4 over 3 tokens.
        chosen, rejected = torch.tensor([2 * math.log(0.8)]), torch.tensor([3 * math.log(0.4)])
        loss, chosen_rewards, rejected_rewards = orpo_loss_from_log_probs(
            chosen, rejected, torch.tensor([2]), torch.tensor([3]), beta=0.5
        )
        odds_ratio = (0.8 / 0.2) / (0.4 / 0.6)
        expected = -math.log(0.8) - 0.5 * math.log(odds_ratio / (1 + odds_ratio))
        assert loss.item() == pytest.approx(expected, rel=1e-5)
        assert chosen_rewards.item() == pytest.approx(0.5 * math.log(0.8))
        assert rejected_rewards.item() == pytest.approx(0.5 * math.log(0.4))

    def test_supervised_term_is_the_token_mean_of_the_chosen_responses(self):
        chosen_logits, rejected_logits, chosen_labels, rejected_labels = _random_inputs()
        chosen_labels[0, :15] = -100
        loss, _, _ = orpo_loss(chosen_logits, rejected_logits, chosen_labels, rejected_labels, beta=0.0)
        cross_entropy = F.cross_entropy(chosen_logits[:, :-1].reshape(-1, VOCAB), chosen_labels[:, 1:].reshape(-1))
        assert loss.item() == pytest.approx(cross_entropy.item(), rel=1e-5)

    @pytest.mark.parametrize("log_prob, token_count", [(0.0, 2), (-1e-9, 2), (0.0, 0)])
    def test_certain_or_empty_responses_stay_finite(self, log_prob, token_count):
        """Probability 1 has infinite odds, and a prompt that fills the context leaves no response tokens."""
        chosen = torch.tensor([log_prob], requires_grad=True)
        counts = torch.tensor([token_count])
        loss, _, _ = orpo_loss_from_log_probs(chosen, torch.tensor([log_prob]), counts, counts)
        loss.backward()
        assert torch.isfinite(loss)
        assert torch.isfinite(chosen.grad).all()

    def test_gradient_flow(self):
        chosen_logits = torch.randn(BATCH, SEQ_LEN, VOCAB, requires_grad=True)
        rejected_logits = torch.randn(BATCH, SEQ_LEN, VOCAB, requires_grad=True)
        labels = torch.randint(0, VOCAB, (BATCH, SEQ_LEN))
        loss, _, _ = orpo_loss(chosen_logits, rejected_logits, labels, labels)
        loss.backward()
        assert chosen_logits.grad.abs().sum() > 0
        assert rejected_logits.grad.abs().sum() > 0


class TestGRPOLoss:
    def test_basic(self):
        logits = torch.randn(BATCH, SEQ_LEN, VOCAB)
        labels = torch.randint(0, VOCAB, (BATCH, SEQ_LEN))
        rewards = torch.randn(BATCH)
        loss, adv = grpo_loss(logits, labels, rewards)
        assert torch.isfinite(loss)
        assert loss.shape == ()

    @pytest.mark.parametrize("rewards,other_gradient_sign", [([1.0, 0.0], 1), ([0.0, 0.0], 0)])
    def test_large_clipped_ratio_has_finite_gradient(self, rewards, other_gradient_sign):
        logits = torch.zeros(2, 2, 2, requires_grad=True)
        labels = torch.zeros(2, 2, dtype=torch.long)
        old_lp = compute_token_log_probs(logits.detach(), labels) - torch.tensor([100.0, 0.0])

        loss, _ = grpo_loss(logits, labels, torch.tensor(rewards), old_log_probs=old_lp)
        loss.backward()

        assert loss.item() == pytest.approx(-0.1 * rewards[0] / math.sqrt(2))
        assert torch.equal(logits.grad[0], torch.zeros_like(logits.grad[0]))
        assert torch.isfinite(logits.grad).all()
        # A completion that is worse than the other gets less likely.
        assert logits.grad[1, 0, 0].sign() == other_gradient_sign

    def test_negative_advantage_keeps_large_unclipped_ratio(self):
        logits = torch.zeros(2, 2, 2, requires_grad=True)
        labels = torch.zeros(2, 2, dtype=torch.long)
        old_lp = compute_token_log_probs(logits.detach(), labels) - torch.tensor([3.0, 0.0])

        loss, _ = grpo_loss(logits, labels, torch.tensor([0.0, 1.0]), old_log_probs=old_lp)
        loss.backward()

        assert loss.item() == pytest.approx((math.exp(3) - 1) / (2 * math.sqrt(2)))
        assert logits.grad[0, 0, 0] == pytest.approx(math.exp(3) / (4 * math.sqrt(2)))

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

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_kl_penalty_for_low_precision_sequences(self, dtype):
        # The sequence log probs are both negative, but exp(12) overflows float16.
        logits = torch.zeros(2, 22, 2, dtype=dtype, requires_grad=True)
        labels = torch.zeros(2, 22, dtype=torch.long)
        reference = compute_token_log_probs(logits.detach(), labels) + 12

        loss, _ = grpo_loss(logits, labels, torch.ones(2), reference_log_probs=reference)

        assert loss.item() == pytest.approx(0.04 * (math.expm1(12) - 12))
        loss.backward()
        assert torch.isfinite(logits.grad).all()
        assert logits.grad[0, 0, 0] < 0

    def test_equal_half_precision_rewards_give_zero_advantage(self):
        logits = torch.zeros(2, 2, 2, requires_grad=True)
        labels = torch.zeros(2, 2, dtype=torch.long)
        loss, advantage = grpo_loss(logits, labels, torch.ones(2, dtype=torch.float16))

        assert loss.item() == advantage.item() == 0
        loss.backward()
        assert torch.equal(logits.grad, torch.zeros_like(logits))

    @pytest.mark.parametrize("reward,group_size", [(0.9, 3), (0.3, 6), (0.1, 7), (3.3, 7)])
    def test_equal_rewards_give_no_gradient(self, reward, group_size):
        # The mean of these rewards is not exactly the reward in float32.
        logits = torch.zeros(group_size, 2, 2, requires_grad=True)
        labels = torch.zeros(group_size, 2, dtype=torch.long)
        loss, _ = grpo_loss(logits, labels, torch.full((group_size,), reward))

        assert loss.item() == 0
        loss.backward()
        assert torch.equal(logits.grad, torch.zeros_like(logits))

    @pytest.mark.parametrize("gap", [-1e-4, 1e-4])
    def test_kl_penalty_near_matching_policies(self, gap):
        logits = torch.zeros(2, 2, 2)
        labels = torch.zeros(2, 2, dtype=torch.long)
        policy = compute_token_log_probs(logits, labels)
        reference = policy + gap

        loss, _ = grpo_loss(logits, labels, torch.ones(2), reference_log_probs=reference, beta=1.0)

        delta = (reference - policy)[0].item()
        assert loss.item() == pytest.approx(math.expm1(delta) - delta, rel=2e-3, abs=0)
