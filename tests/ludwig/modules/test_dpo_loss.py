"""Tests for DPO loss function."""

import math

import pytest
import torch

from ludwig.modules.dpo_loss import compute_token_log_probs, count_label_tokens, dpo_loss, dpo_loss_from_log_probs


class TestComputeTokenLogProbs:
    def test_basic_shape(self):
        logits = torch.randn(2, 10, 100)  # batch=2, seq_len=10, vocab=100
        labels = torch.randint(0, 100, (2, 10))
        result = compute_token_log_probs(logits, labels)
        assert result.shape == (2,)

    def test_ignores_minus_100(self):
        logits = torch.randn(1, 5, 100)
        labels = torch.tensor([[-100, -100, 3, 4, 5]])
        result = compute_token_log_probs(logits, labels)
        assert torch.isfinite(result).all()

    @pytest.mark.parametrize("ignored_logits", [[-math.inf, 0.0], [-math.inf, -math.inf]])
    def test_ignored_position_does_not_affect_log_probs_or_gradients(self, ignored_logits):
        logits = torch.tensor([[ignored_logits, [0.0, 0.0], [0.0, 0.0]]], requires_grad=True)
        labels = torch.tensor([[-100, -100, 1]])

        result = compute_token_log_probs(logits, labels)
        result.sum().backward()

        assert result.item() == pytest.approx(math.log(0.5))
        torch.testing.assert_close(logits.grad, torch.tensor([[[0.0, 0.0], [-0.5, 0.5], [0.0, 0.0]]]))

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_sum_of_half_precision_log_probs_is_not_rounded(self, dtype):
        torch.manual_seed(0)
        logits = 3 * torch.randn(8, 201, 50)
        labels = torch.randint(0, 50, (8, 201))
        token_log_probs = torch.log_softmax(logits.to(dtype)[:, :-1], dim=-1).gather(-1, labels[:, 1:, None])

        result = compute_token_log_probs(logits.to(dtype), labels)

        torch.testing.assert_close(result, token_log_probs.double().sum(dim=(1, 2)).float())

    def test_all_ignored_gives_zero(self):
        logits = torch.randn(1, 5, 100)
        labels = torch.full((1, 5), -100)
        result = compute_token_log_probs(logits, labels)
        assert result.item() == 0.0

    def test_hand_computed_response_log_prob(self):
        # The model gives probability 1/2, 1/4, 1/8, 1/8 to tokens 0..3 at every position.
        logits = torch.log(torch.tensor([0.5, 0.25, 0.125, 0.125])).expand(1, 5, 4)
        # Padding and prompt are masked; the response is the last two tokens: 1 and 3.
        labels = torch.tensor([[-100, -100, -100, 1, 3]])
        assert compute_token_log_probs(logits, labels).item() == pytest.approx(math.log(0.25 * 0.125))
        assert count_label_tokens(labels).tolist() == [2]

    def test_logits_predict_the_next_token(self):
        # Only position 1 is informative, and it predicts the token at position 2.
        logits = torch.zeros(1, 3, 2)
        logits[0, 1] = torch.log(torch.tensor([0.9, 0.1]))
        assert compute_token_log_probs(logits, torch.tensor([[-100, -100, 0]])).item() == pytest.approx(math.log(0.9))


def _sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


class TestDPOLossValues:
    """Log ratios to the reference: +2 and -1 for the first pair, 0 and +1 for the second."""

    LOG_PROBS = [torch.tensor(values) for values in ([-3.0, -4.0], [-6.0, -2.0], [-5.0, -4.0], [-5.0, -3.0])]
    TOKEN_COUNTS = [torch.tensor([2, 4]), torch.tensor([1, 2])]

    def test_sigmoid(self):
        loss, chosen_rewards, rejected_rewards = dpo_loss_from_log_probs(*self.LOG_PROBS, *self.TOKEN_COUNTS, beta=0.5)
        # margins: 0.5 * (2 - -1) = 1.5 and 0.5 * (0 - 1) = -0.5
        assert loss.item() == pytest.approx(-(math.log(_sigmoid(1.5)) + math.log(_sigmoid(-0.5))) / 2)
        assert chosen_rewards.tolist() == [1.0, 0.0]
        assert rejected_rewards.tolist() == [-0.5, 0.5]

    def test_sigmoid_with_label_smoothing(self):
        loss, _, _ = dpo_loss_from_log_probs(*self.LOG_PROBS, *self.TOKEN_COUNTS, beta=0.5, label_smoothing=0.2)
        expected = [-0.8 * math.log(_sigmoid(m)) - 0.2 * math.log(_sigmoid(-m)) for m in (1.5, -0.5)]
        assert loss.item() == pytest.approx(sum(expected) / 2)

    def test_ipo_averages_log_ratios_per_token_and_does_not_scale_them(self):
        loss, _, _ = dpo_loss_from_log_probs(*self.LOG_PROBS, *self.TOKEN_COUNTS, beta=0.5, loss_type="ipo")
        # per-token margins: 2/2 - -1/1 = 2 and 0/4 - 1/2 = -0.5; target 1 / (2 * 0.5) = 1
        assert loss.item() == pytest.approx(((2 - 1) ** 2 + (-0.5 - 1) ** 2) / 2)

    def test_swapping_the_responses_flips_the_gradient(self):
        zeros, counts = torch.zeros(1), torch.ones(1)
        for loss_type in ("sigmoid", "ipo"):
            chosen, rejected = torch.zeros(1, requires_grad=True), torch.zeros(1, requires_grad=True)
            loss, _, _ = dpo_loss_from_log_probs(
                chosen, rejected, zeros, zeros, counts, counts, beta=0.5, loss_type=loss_type
            )
            loss.backward()
            assert chosen.grad.item() < 0 < rejected.grad.item()


class TestDPOLoss:
    def test_sigmoid_loss_basic(self):
        batch, seq_len, vocab = 4, 20, 100
        chosen_logits = torch.randn(batch, seq_len, vocab)
        rejected_logits = torch.randn(batch, seq_len, vocab)
        chosen_labels = torch.randint(0, vocab, (batch, seq_len))
        rejected_labels = torch.randint(0, vocab, (batch, seq_len))

        loss, chosen_rewards, rejected_rewards = dpo_loss(
            chosen_logits, rejected_logits, chosen_labels, rejected_labels, beta=0.1
        )
        assert loss.shape == ()
        assert torch.isfinite(loss)
        assert loss > 0  # DPO loss is always positive

    def test_ipo_loss(self):
        batch, seq_len, vocab = 2, 10, 50
        chosen_logits = torch.randn(batch, seq_len, vocab)
        rejected_logits = torch.randn(batch, seq_len, vocab)
        chosen_labels = torch.randint(0, vocab, (batch, seq_len))
        rejected_labels = torch.randint(0, vocab, (batch, seq_len))

        loss, _, _ = dpo_loss(chosen_logits, rejected_logits, chosen_labels, rejected_labels, beta=0.1, loss_type="ipo")
        assert torch.isfinite(loss)

    def test_label_smoothing(self):
        batch, seq_len, vocab = 2, 10, 50
        chosen_logits = torch.randn(batch, seq_len, vocab)
        rejected_logits = torch.randn(batch, seq_len, vocab)
        chosen_labels = torch.randint(0, vocab, (batch, seq_len))
        rejected_labels = torch.randint(0, vocab, (batch, seq_len))

        loss_no_smooth, _, _ = dpo_loss(
            chosen_logits, rejected_logits, chosen_labels, rejected_labels, beta=0.1, label_smoothing=0.0
        )
        loss_smooth, _, _ = dpo_loss(
            chosen_logits, rejected_logits, chosen_labels, rejected_labels, beta=0.1, label_smoothing=0.1
        )
        # With smoothing, loss should be different
        assert not torch.allclose(loss_no_smooth, loss_smooth)

    def test_rewards_are_detached(self):
        batch, seq_len, vocab = 2, 10, 50
        chosen_logits = torch.randn(batch, seq_len, vocab, requires_grad=True)
        rejected_logits = torch.randn(batch, seq_len, vocab, requires_grad=True)
        chosen_labels = torch.randint(0, vocab, (batch, seq_len))
        rejected_labels = torch.randint(0, vocab, (batch, seq_len))

        _, chosen_rewards, rejected_rewards = dpo_loss(chosen_logits, rejected_logits, chosen_labels, rejected_labels)
        assert not chosen_rewards.requires_grad
        assert not rejected_rewards.requires_grad

    def test_gradient_flow(self):
        batch, seq_len, vocab = 2, 10, 50
        chosen_logits = torch.randn(batch, seq_len, vocab, requires_grad=True)
        rejected_logits = torch.randn(batch, seq_len, vocab, requires_grad=True)
        chosen_labels = torch.randint(0, vocab, (batch, seq_len))
        rejected_labels = torch.randint(0, vocab, (batch, seq_len))

        loss, _, _ = dpo_loss(chosen_logits, rejected_logits, chosen_labels, rejected_labels)
        loss.backward()
        assert chosen_logits.grad is not None
        assert rejected_logits.grad is not None

    def test_invalid_loss_type_raises(self):
        with pytest.raises(ValueError, match="Unknown DPO loss type"):
            dpo_loss(
                torch.randn(1, 5, 10),
                torch.randn(1, 5, 10),
                torch.randint(0, 10, (1, 5)),
                torch.randint(0, 10, (1, 5)),
                loss_type="invalid",
            )


def test_ipo_rewards_rank_the_pair_as_its_loss_does():
    """The chosen response gained more in total (4 > 3) but less per token (0.4 < 1.5), which is what IPO compares."""
    zeros = torch.zeros(1)
    _, chosen_rewards, rejected_rewards = dpo_loss_from_log_probs(
        torch.tensor([4.0]), torch.tensor([3.0]), zeros, zeros, torch.tensor([10]), torch.tensor([2]), 0.1, 0.0, "ipo"
    )
    assert chosen_rewards.item() == pytest.approx(0.04)
    assert rejected_rewards.item() == pytest.approx(0.15)
