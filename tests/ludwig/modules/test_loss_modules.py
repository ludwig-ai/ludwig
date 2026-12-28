import contextlib
import math

import pytest
import torch
import torch.nn.functional as F
from pydantic import ValidationError

from ludwig.distributed import init_dist_strategy
from ludwig.features.category_feature import CategoryOutputFeature
from ludwig.features.set_feature import SetOutputFeature
from ludwig.features.text_feature import TextOutputFeature
from ludwig.modules import loss_modules
from ludwig.modules.metric_modules import LossMetric
from ludwig.schema.features.loss.loss import (
    BWCEWLossConfig,
    CORNLossConfig,
    DeepSVDDLossConfig,
    DROCCLossConfig,
    EntropicOpenSetLossConfig,
    HuberLossConfig,
    LovaszSoftmaxLossConfig,
    MAELossConfig,
    MAPELossConfig,
    MSELossConfig,
    NextTokenSoftmaxCrossEntropyLossConfig,
    NTXentLossConfig,
    ObjectosphereLossConfig,
    RMSELossConfig,
    RMSPELossConfig,
    SequenceSoftmaxCrossEntropyLossConfig,
    SigmoidCrossEntropyLossConfig,
    SoftmaxCrossEntropyLossConfig,
    SparsemaxLossConfig,
)
from ludwig.schema.model_config import ModelConfig
from ludwig.utils import strings_utils
from ludwig.utils.loss_utils import mean_confidence_penalty
from tests.integration_tests.utils import category_feature, set_feature, text_feature


def from_float(v: float) -> torch.Tensor:
    return torch.tensor(v).float()


@pytest.mark.parametrize("preds", [torch.arange(6).reshape(3, 2).float()])
@pytest.mark.parametrize("target", [torch.arange(6, 12).reshape(3, 2).float()])
@pytest.mark.parametrize("output", [torch.tensor(36).float()])
def test_mse_loss(preds: torch.Tensor, target: torch.Tensor, output: torch.Tensor):
    loss = loss_modules.MSELoss(MSELossConfig())
    assert loss(preds, target) == output


@pytest.mark.parametrize("preds", [torch.arange(6).reshape(3, 2).float()])
@pytest.mark.parametrize("target", [torch.arange(6, 12).reshape(3, 2).float()])
@pytest.mark.parametrize("output", [torch.tensor(6).float()])
def test_mae_loss(preds: torch.Tensor, target: torch.Tensor, output: torch.Tensor):
    loss = loss_modules.MAELoss(MAELossConfig())
    assert loss(preds, target) == output


@pytest.mark.parametrize("preds", [torch.arange(6).reshape(3, 2).float()])
@pytest.mark.parametrize("target", [torch.arange(6, 12).reshape(3, 2).float()])
@pytest.mark.parametrize("output", [torch.tensor(0.7365440726280212)])
def test_mape_loss(preds: torch.Tensor, target: torch.Tensor, output: torch.Tensor):
    loss = loss_modules.MAPELoss(MAPELossConfig())
    assert loss(preds, target) == output


@pytest.mark.parametrize("preds", [torch.arange(6).reshape(3, 2).float()])
@pytest.mark.parametrize("target", [torch.arange(6, 12).reshape(3, 2).float()])
@pytest.mark.parametrize("output", [torch.tensor(6).float()])
def test_rmse_loss(preds: torch.Tensor, target: torch.Tensor, output: torch.Tensor):
    loss = loss_modules.RMSELoss(RMSELossConfig())
    assert loss(preds, target) == output


@pytest.mark.parametrize("preds", [torch.arange(6).reshape(3, 2).float()])
@pytest.mark.parametrize("target", [torch.arange(6, 12).reshape(3, 2).float()])
@pytest.mark.parametrize("output", [torch.tensor(0.7527).float()])
def test_rmspe_loss(preds: torch.Tensor, target: torch.Tensor, output: torch.Tensor):
    loss = loss_modules.RMSPELoss(RMSPELossConfig())
    assert torch.isclose(loss(preds, target), output, rtol=0.0001)


@pytest.mark.parametrize("preds", [torch.tensor([[0.1, 0.2]]).float()])
@pytest.mark.parametrize("target", [torch.tensor([[0.0, 0.2]]).float()])
@pytest.mark.parametrize("output", [torch.tensor(707.1068).float()])
def test_rmspe_loss_zero_targets(preds: torch.Tensor, target: torch.Tensor, output: torch.Tensor):
    loss = loss_modules.RMSPELoss(RMSPELossConfig())
    assert torch.isclose(loss(preds, target), output, rtol=0.0001)


@pytest.mark.parametrize(
    "confidence_penalty,positive_class_weight,robust_lambda,output",
    [
        (0.0, None, 0, from_float(-21.4655)),
        (2.0, None, 0, from_float(-20.4090)),
        (0.0, 2.0, 0, from_float(-20.1222)),
        (0.0, None, 0.5, from_float(-10.4828)),
        (2, 2, 0.5, from_float(-8.7546)),
    ],
)
@pytest.mark.parametrize("preds", [torch.arange(6).reshape(3, 2).float()])
@pytest.mark.parametrize("target", [torch.arange(6, 12).reshape(3, 2).float()])
def test_bwcew_loss(
    preds: torch.Tensor,
    target: torch.Tensor,
    confidence_penalty: float,
    positive_class_weight: float | None,
    robust_lambda: float,
    output: torch.Tensor,
):
    loss = loss_modules.BWCEWLoss(
        BWCEWLossConfig(
            positive_class_weight=positive_class_weight,
            robust_lambda=robust_lambda,
            confidence_penalty=confidence_penalty,
        )
    )
    assert torch.isclose(loss(preds, target), output)


@pytest.mark.parametrize(
    "logits,penalty",
    [
        ([0.0, 0.0], 0.0),  # as unsure as possible
        ([100.0, -100.0], 1.0),  # completely sure
        ([0.0, 100.0], 0.5),
        # 1 - entropy([0.25, 0.75]) / log(2)
        ([math.log(3), -math.log(3)], 0.1887),
    ],
)
def test_bwcew_loss_confidence_penalty(logits: list[float], penalty: float):
    preds = torch.tensor(logits)
    target = torch.tensor([1.0, 0.0])
    loss = loss_modules.BWCEWLoss(BWCEWLossConfig())(preds, target)
    penalized_loss = loss_modules.BWCEWLoss(BWCEWLossConfig(confidence_penalty=1.0))(preds, target)
    assert torch.isclose(penalized_loss - loss, torch.tensor(penalty), atol=1e-4)


def test_mean_confidence_penalty_multiclass():
    probabilities = torch.tensor([[0.25, 0.25, 0.25, 0.25], [0.0, 0.0, 1.0, 0.0], [0.5, 0.5, 0.0, 0.0]])
    assert torch.isclose(mean_confidence_penalty(probabilities, 4), torch.tensor(0.5))


@pytest.mark.parametrize("preds", [torch.tensor([[0.5, 0.5], [0.2, 0.8], [0.6, 0.4]])])
@pytest.mark.parametrize("target", [torch.tensor([1, 1, 0])])
@pytest.mark.parametrize("output", [torch.tensor(0.5763)])
def test_softmax_cross_entropy_loss(preds: torch.Tensor, target: torch.Tensor, output: torch.Tensor):
    loss = loss_modules.SoftmaxCrossEntropyLoss(SoftmaxCrossEntropyLossConfig())
    assert torch.isclose(loss(preds, target), output, rtol=0.0001)


@pytest.mark.parametrize("batch_size", [1, 3])
def test_sequence_softmax_cross_entropy_loss_uses_every_sample(batch_size: int):
    torch.manual_seed(0)
    preds = torch.randn(batch_size, 4, 6, requires_grad=True)
    # 2 is the padding symbol, which must not contribute to the loss.
    target = torch.tensor([[1, 4, 0, 2], [1, 5, 4, 0], [1, 3, 0, 2]])[:batch_size]

    loss = loss_modules.SequenceSoftmaxCrossEntropyLoss(SequenceSoftmaxCrossEntropyLossConfig())(preds, target)
    loss.backward()

    log_probs = F.log_softmax(preds.detach(), dim=-1)
    not_padding = target != 2
    expected = -log_probs.gather(2, target.unsqueeze(2)).squeeze(2)[not_padding].mean()
    assert torch.isclose(loss, expected)
    assert torch.equal(preds.grad.abs().sum(dim=2) > 0, not_padding)


@pytest.mark.parametrize("preds", [torch.arange(6).reshape(3, 2).float()])
@pytest.mark.parametrize("target", [torch.arange(6, 12).reshape(3, 2).float()])
@pytest.mark.parametrize("output", [torch.tensor(-21.4655).float()])
def test_sigmoid_cross_entropy_loss(preds: torch.Tensor, target: torch.Tensor, output: torch.Tensor):
    loss = loss_modules.SigmoidCrossEntropyLoss(SigmoidCrossEntropyLossConfig())
    assert torch.isclose(loss(preds, target), output)


@pytest.mark.parametrize(
    "delta,output",
    [
        (1.0, from_float(5.5000)),
        (0.5, from_float(2.8750)),
        (2.0, from_float(10.0)),
        (0.0, ValidationError),
    ],
)
@pytest.mark.parametrize("preds", [torch.arange(6).reshape(3, 2).float()])
@pytest.mark.parametrize("target", [torch.arange(6, 12).reshape(3, 2).float()])
def test_huber_loss(preds: torch.Tensor, target: torch.Tensor, delta: float, output: torch.Tensor | type[Exception]):
    with pytest.raises(output) if not isinstance(output, torch.Tensor) else contextlib.nullcontext():
        loss = loss_modules.HuberLoss(HuberLossConfig.from_dict({"delta": delta}))
        value = loss(preds, target)
        assert value == output


@pytest.mark.parametrize("preds", [torch.tensor([[0.25, 0.2, 0.55], [0.2, 0.35, 0.45], [0.8, 0.1, 0.1]])])
@pytest.mark.parametrize("target", [torch.tensor([2, 1, 0])])
@pytest.mark.parametrize("output", [torch.tensor(0.7653)])
def test_corn_loss(preds: torch.Tensor, target: torch.Tensor, output: torch.Tensor):
    loss = loss_modules.CORNLoss(CORNLossConfig())
    assert torch.isclose(loss(preds, target), output, rtol=0.0001)


def test_dict_class_weights_category():
    input_features = [text_feature()]
    output_features = [category_feature(decoder={"vocab_size": 3})]
    config = {
        "input_features": input_features,
        "output_features": output_features,
    }

    # Set class weights as dictionary on config
    class_weights_dict = {"token_1": 0.1, "token_2": 0.2, "token_3": 0.3}
    config["output_features"][0]["loss"] = {"type": "softmax_cross_entropy", "class_weights": class_weights_dict}

    # Mock feature metadata
    feature_metadata = {
        "idx2str": ["token_1", "token_2", "token_3"],
        "str2idx": {"token_1": 0, "token_2": 1, "token_3": 2},
        "str2freq": {"token_1": 300, "token_2": 200, "token_3": 100},
        "vocab_size": 3,
        "preprocessing": {
            "missing_value_strategy": "drop_row",
            "fill_value": "<UNK>",
            "computed_fill_value": "<UNK>",
            "lowercase": False,
            "most_common": 10000,
            "cache_encoder_embeddings": False,
        },
    }

    model_config = ModelConfig.from_dict(config)

    CategoryOutputFeature.update_config_with_metadata(
        feature_config=model_config.output_features[0],
        feature_metadata=feature_metadata,
    )

    assert model_config.output_features[0].loss.class_weights == [0.1, 0.2, 0.3]


def test_dict_class_weights_text():
    input_features = [text_feature()]
    output_features = [text_feature(decoder={"vocab_size": 3, "max_sequence_length": 10})]
    config = {
        "input_features": input_features,
        "output_features": output_features,
    }

    # Set class weights as dictionary on config
    class_weights_dict = {
        "<EOS>": 0,
        "<SOS>": 0,
        "<PAD>": 0,
        "<UNK>": 0,
        "token_1": 0.5,
        "token_2": 0.4,
        "token_3": 0.1,
    }
    config["output_features"][0]["loss"] = {
        "type": "sequence_softmax_cross_entropy",
        "class_weights": class_weights_dict,
    }

    # Mock feature metadata
    feature_metadata = {
        "idx2str": ["<EOS>", "<SOS>", "<PAD>", "<UNK>", "token_1", "token_2", "token_3"],
        "str2idx": {"<EOS>": 0, "<SOS>": 1, "<PAD>": 2, "<UNK>": 3, "token_1": 4, "token_2": 5, "token_3": 6},
        "str2freq": {"<EOS>": 0, "<SOS>": 0, "<PAD>": 0, "<UNK>": 0, "token_1": 300, "token_2": 200, "token_3": 100},
        "str2idf": None,
        "vocab_size": 7,
        "max_sequence_length": 9,
        "max_sequence_length_99ptile": 9.0,
        "pad_idx": 2,
        "padding_symbol": "<PAD>",
        "unknown_symbol": "<UNK>",
        "index_name": None,
        "preprocessing": {
            "prompt": {
                "retrieval": {"type": None, "index_name": None, "model_name": None, "k": 0},
                "task": None,
                "template": None,
            },
            "pretrained_model_name_or_path": None,
            "tokenizer": "space_punct",
            "vocab_file": None,
            "sequence_length": None,
            "max_sequence_length": 256,
            "most_common": 20000,
            "padding_symbol": "<PAD>",
            "unknown_symbol": "<UNK>",
            "padding": "right",
            "lowercase": True,
            "missing_value_strategy": "drop_row",
            "fill_value": "<UNK>",
            "computed_fill_value": "<UNK>",
            "ngram_size": 2,
            "cache_encoder_embeddings": False,
            "compute_idf": False,
        },
    }

    model_config = ModelConfig.from_dict(config)

    TextOutputFeature.update_config_with_metadata(
        feature_config=model_config.output_features[0],
        feature_metadata=feature_metadata,
    )

    assert model_config.output_features[0].loss.class_weights == [0, 0, 0, 0, 0.5, 0.4, 0.1]


def test_dict_class_weights_set():
    input_features = [category_feature()]
    output_features = [set_feature()]
    config = {
        "input_features": input_features,
        "output_features": output_features,
    }

    # Set class weights as dictionary on config
    class_weights_dict = {"token_1": 0.1, "token_2": 0.2, "token_3": 0.3, "<UNK>": 0}
    config["output_features"][0]["loss"] = {"type": "sigmoid_cross_entropy", "class_weights": class_weights_dict}

    # Mock feature metadata
    feature_metadata = {
        "idx2str": ["token_1", "token_2", "token_3", "<UNK>"],
        "str2idx": {"token_1": 0, "token_2": 1, "token_3": 2, "<UNK>": 3},
        "str2freq": {"token_1": 300, "token_2": 200, "token_3": 100, "<UNK>": 0},
        "vocab_size": 4,
        "max_set_size": 3,
        "preprocessing": {
            "tokenizer": "space",
            "missing_value_strategy": "drop_row",
            "fill_value": "<UNK>",
            "computed_fill_value": "<UNK>",
            "lowercase": False,
            "most_common": 10000,
        },
    }

    model_config = ModelConfig.from_dict(config)

    SetOutputFeature.update_config_with_metadata(
        feature_config=model_config.output_features[0],
        feature_metadata=feature_metadata,
    )

    assert model_config.output_features[0].loss.class_weights == [0.1, 0.2, 0.3, 0]


# ---------------------------------------------------------------------------
# Entropic Open-Set Loss (Dhamija et al., NeurIPS 2018)
# ---------------------------------------------------------------------------

EPSILON = 1e-10


def test_entropic_open_set_no_background_equals_ce():
    """Without background_class, EntropicOpenSetLoss is identical to cross-entropy."""
    logits = torch.tensor([[2.0, 1.0, 0.0], [0.0, 1.0, 2.0], [1.0, 2.0, 0.0]])
    target = torch.tensor([0, 2, 1])

    loss = loss_modules.EntropicOpenSetLoss(EntropicOpenSetLossConfig())
    expected = F.cross_entropy(logits, target)
    assert torch.isclose(loss(logits, target), expected)


def test_entropic_open_set_decomposes_into_known_and_unknown():
    """With background_class, loss = CE(known) + neg_entropy(unknown)."""
    bg = 2
    logits = torch.tensor(
        [
            [2.0, 1.0, 0.0],  # known: class 0
            [0.0, 2.0, 1.0],  # known: class 1
            [0.5, 0.5, 0.5],  # unknown: background class
        ]
    )
    target = torch.tensor([0, 1, bg])

    loss_fn = loss_modules.EntropicOpenSetLoss(EntropicOpenSetLossConfig(background_class=bg))
    actual = loss_fn(logits, target)

    known_ce = F.cross_entropy(logits[:2], target[:2])
    probs = torch.softmax(logits[2:], dim=-1)
    neg_entropy = (probs * torch.log(probs + EPSILON)).sum(dim=-1).mean()
    expected = (2 * known_ce + neg_entropy) / 3  # the mean over all examples

    assert torch.isclose(actual, expected, rtol=1e-4)


def test_entropic_loss_reduces_max_prob_on_background():
    """Optimising the entropic loss on background samples should drive max probability toward 1/C."""
    torch.manual_seed(0)
    bg = 4
    logits = torch.nn.Parameter(torch.randn(20, 5))  # 20 background samples, 5 classes
    target = torch.full((20,), bg)

    loss_fn = loss_modules.EntropicOpenSetLoss(EntropicOpenSetLossConfig(background_class=bg))
    optimizer = torch.optim.Adam([logits], lr=0.5)

    for _ in range(150):
        optimizer.zero_grad()
        loss_fn(logits, target).backward()
        optimizer.step()

    max_probs = torch.softmax(logits.detach(), dim=-1).max(dim=-1).values
    # After entropy maximisation, mean max-prob should be close to uniform (1/5 = 0.2)
    assert max_probs.mean().item() < 0.25


# ---------------------------------------------------------------------------
# Objectosphere Loss (Dhamija et al., NeurIPS 2018)
# ---------------------------------------------------------------------------


def test_objectosphere_no_background_equals_ce_plus_hinge():
    """Without background_class, loss = CE + mean(clamp(xi - ||z||, 0)^2)."""
    xi = 3.0
    logits = torch.tensor([[1.0, 0.5, -0.5], [0.2, 1.0, 0.8]])
    target = torch.tensor([0, 1])

    loss_fn = loss_modules.ObjectosphereLoss(ObjectosphereLossConfig(xi=xi))
    actual = loss_fn(logits, target)

    ce = F.cross_entropy(logits, target)
    norms = logits.norm(dim=-1)
    hinge = torch.clamp(xi - norms, min=0.0).pow(2).mean()
    expected = ce + hinge

    assert torch.isclose(actual, expected, rtol=1e-4)


def test_objectosphere_decomposes_into_known_and_unknown():
    """With background_class, loss splits into CE+hinge (known) and neg_entropy+mag (unknown)."""
    bg = 3
    xi = 2.0
    zeta = 0.5
    logits = torch.tensor(
        [
            [2.0, 1.0, 0.5, 0.0],  # known: class 0
            [0.0, 2.0, 0.5, 0.0],  # known: class 1
            [0.3, 0.3, 0.2, 0.2],  # background
        ]
    )
    target = torch.tensor([0, 1, bg])

    loss_fn = loss_modules.ObjectosphereLoss(ObjectosphereLossConfig(background_class=bg, xi=xi, zeta=zeta))
    actual = loss_fn(logits, target)

    # Known part
    kl = logits[:2]
    ce = F.cross_entropy(kl, target[:2])
    hinge = torch.clamp(xi - kl.norm(dim=-1), min=0.0).pow(2).mean()

    # Unknown part
    ul = logits[2:]
    probs = torch.softmax(ul, dim=-1)
    neg_entropy = (probs * torch.log(probs + EPSILON)).sum(dim=-1).mean()
    mag = ul.norm(dim=-1).pow(2).mean()
    expected = (2 * (ce + hinge) + len(ul) * (neg_entropy + zeta * mag)) / len(logits)  # the mean over all examples

    assert torch.isclose(actual, expected, rtol=1e-4)


def test_objectosphere_creates_norm_separation():
    """Training with objectosphere loss pushes known logit norms above xi and unknown toward zero."""
    torch.manual_seed(0)
    bg = 3
    xi = 5.0
    # 3 known samples (classes 0,1,2) + 3 background samples
    logits = torch.nn.Parameter(torch.zeros(6, 4))
    target = torch.tensor([0, 1, 2, bg, bg, bg])

    loss_fn = loss_modules.ObjectosphereLoss(ObjectosphereLossConfig(background_class=bg, xi=xi, zeta=1.0))
    optimizer = torch.optim.Adam([logits], lr=0.3)

    for _ in range(400):
        optimizer.zero_grad()
        loss_fn(logits, target).backward()
        optimizer.step()

    known_norm = logits[:3].detach().norm(dim=-1).mean().item()
    unknown_norm = logits[3:].detach().norm(dim=-1).mean().item()

    # Known norms should be substantially larger than unknown norms
    assert known_norm > unknown_norm * 2, f"Known norm {known_norm:.3f} should be > 2x unknown norm {unknown_norm:.3f}"
    # Unknown norms should be pulled toward zero (well below xi)
    assert unknown_norm < xi / 2, f"Unknown norm {unknown_norm:.3f} should be well below xi={xi}"


@pytest.mark.parametrize("loss_cls", [EntropicOpenSetLossConfig, ObjectosphereLossConfig])
def test_unknown_background_class_is_an_error(loss_cls):
    loss = loss_modules.create_loss(loss_cls(background_class=3))
    with pytest.raises(ValueError, match="only has the classes 0 to 2"):
        loss(torch.zeros(2, 3), torch.tensor([0, 1]))


@pytest.mark.parametrize("nu", [0.0, 0.1])
@pytest.mark.parametrize("batch_size", [1, 2, 8])
def test_deep_svdd_loss_trains_with_small_batches(nu, batch_size):
    scores = torch.arange(1.0, batch_size + 1, requires_grad=True)
    loss = loss_modules.create_loss(DeepSVDDLossConfig(nu=nu))(scores, torch.zeros(batch_size))
    loss.backward()
    assert scores.grad.sum().item() == pytest.approx(1)
    assert scores.grad.min() >= 0


@pytest.mark.parametrize("config", [DeepSVDDLossConfig(), DeepSVDDLossConfig(nu=0.0), DROCCLossConfig()])
def test_anomaly_losses_leave_out_labeled_anomalies(config):
    loss = loss_modules.create_loss(config)
    scores = torch.tensor([1.0, 2.0, 100.0], requires_grad=True)
    assert loss(scores, torch.tensor([0.0, -1.0, 1.0])) == loss(scores[:2], torch.tensor([0.0, 0.0]))
    only_anomalies = loss(scores, torch.ones(3))
    only_anomalies.backward()
    assert only_anomalies.item() == 0


_SIMILARITIES = [[1.0, 0.5, 0.0], [0.5, 1.0, 0.0], [0.0, 0.0, 1.0]]
_LOGITS = torch.tensor([[2.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
_TARGET = torch.tensor([0, 1])


def _get_expected_loss(options: dict) -> torch.Tensor:
    """Computes the documented formulas with plain operations."""
    log_probabilities = torch.log_softmax(_LOGITS, dim=1)
    target_distributions = torch.eye(3)
    if "class_similarities" in options:
        target_distributions = torch.softmax(torch.tensor(_SIMILARITIES) / 2, dim=1)
    loss = -(target_distributions[_TARGET] * log_probabilities).sum(dim=1).mean()
    if "robust_lambda" in options:
        loss = 0.9 * loss + 0.1 / 3
    if "confidence_penalty" in options:
        entropy = -(log_probabilities.exp() * log_probabilities).sum(dim=1)
        loss = loss + 0.5 * (1 - entropy / math.log(3)).mean()
    return loss


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"robust_lambda": 0.1},
        {"confidence_penalty": 0.5},
        {"class_similarities": _SIMILARITIES, "class_similarities_temperature": 2},
        {
            "robust_lambda": 0.1,
            "confidence_penalty": 0.5,
            "class_similarities": _SIMILARITIES,
            "class_similarities_temperature": 2,
        },
    ],
)
def test_options_of_cross_entropy_losses(options: dict):
    expected = _get_expected_loss(options)
    loss = loss_modules.SoftmaxCrossEntropyLoss(SoftmaxCrossEntropyLossConfig(**options))
    assert loss(_LOGITS, _TARGET) == pytest.approx(expected.item())
    # Distributions as targets, and images: one class for each pixel.
    assert loss(_LOGITS, torch.eye(3)[_TARGET]) == pytest.approx(expected.item())
    assert loss(_LOGITS.T.reshape(1, 3, 1, 2), _TARGET.reshape(1, 1, 2)) == pytest.approx(expected.item())

    # The special tokens of sequences come first. Padding does not count.
    padded_logits = torch.cat([_LOGITS, torch.tensor([[9.0, 0.0, 0.0]])])[None]
    masked_target = torch.tensor([[0, 1, -100]])
    loss = loss_modules.SequenceSoftmaxCrossEntropyLoss(SequenceSoftmaxCrossEntropyLossConfig(**options))
    assert loss(padded_logits, masked_target) == pytest.approx(expected.item())
    loss = loss_modules.NextTokenSoftmaxCrossEntropyLoss(NextTokenSoftmaxCrossEntropyLossConfig(**options))
    assert loss(padded_logits, torch.tensor([[2, 0, 1]])) == pytest.approx(expected.item())


def test_unique_tokens_of_sequences():
    padding = strings_utils.SpecialSymbol.PADDING.value
    preds = torch.randn(2, 4, 6)
    target = torch.tensor([[5, 4, 5, padding], [4, 4, 4, 5]])
    config = SequenceSoftmaxCrossEntropyLossConfig(unique=True)
    first_occurrences = torch.tensor([[5, 4, -100, -100], [4, -100, -100, 5]])
    expected = torch.nn.functional.cross_entropy(preds.reshape(-1, 6), first_occurrences.reshape(-1))
    assert torch.isclose(loss_modules.SequenceSoftmaxCrossEntropyLoss(config)(preds, target), expected)
    # Batches are weighted by the tokens that count.
    assert LossMetric(config).get_weight(preds, target) == 4


@pytest.mark.parametrize("robust_lambda", [-0.1, 1.1])
def test_robust_lambda_is_a_share(robust_lambda: float):
    with pytest.raises(ValueError):
        SoftmaxCrossEntropyLossConfig(robust_lambda=robust_lambda)


def _loss_of_batches(config, preds: torch.Tensor, target: torch.Tensor, batch_size: int) -> float:
    """Returns the loss that evaluation reports for the examples, given in batches of the given size."""
    init_dist_strategy("local")
    metric = LossMetric(config)
    for start in range(0, len(target), batch_size):
        metric.update(preds[start : start + batch_size], target[start : start + batch_size])
    return metric.compute().item()


_CLASS_WEIGHTS = [0.5, 1.0, 4.0]


@pytest.mark.parametrize(
    "config,preds,target",
    [
        pytest.param(
            SoftmaxCrossEntropyLossConfig(class_weights=_CLASS_WEIGHTS),
            torch.randn(7, 3, generator=torch.Generator().manual_seed(0)),
            torch.tensor([0, 2, 1, 2, 0, 0, 1]),
            id="classes",
        ),
        pytest.param(
            SoftmaxCrossEntropyLossConfig(class_weights=_CLASS_WEIGHTS),
            torch.randn(7, 3, generator=torch.Generator().manual_seed(1)),
            torch.softmax(torch.randn(7, 3, generator=torch.Generator().manual_seed(2)), dim=-1),
            id="distributions",
        ),
        pytest.param(
            SoftmaxCrossEntropyLossConfig(class_weights=_CLASS_WEIGHTS),
            torch.randn(7, 3, 2, 2, generator=torch.Generator().manual_seed(3)),
            torch.randint(0, 3, (7, 2, 2), generator=torch.Generator().manual_seed(4)),
            id="segmentation",
        ),
        pytest.param(
            SequenceSoftmaxCrossEntropyLossConfig(class_weights=[1.0, 1.0, 0.0, 1.0, 3.0]),
            torch.randn(7, 4, 5, generator=torch.Generator().manual_seed(5)),
            torch.tensor(
                [[4, 3, 0, 2], [3, 0, 2, 2], [4, 4, 4, 0], [0, 2, 2, 2], [3, 3, 0, 2], [4, 0, 2, 2], [3, 0, 2, 2]]
            ),
            id="tokens",
        ),
        pytest.param(
            LovaszSoftmaxLossConfig(),
            torch.randn(7, 3, 2, 2, generator=torch.Generator().manual_seed(6)),
            torch.randint(0, 3, (7, 2, 2), generator=torch.Generator().manual_seed(7)),
            id="lovasz",
        ),
        pytest.param(
            DeepSVDDLossConfig(nu=0.0),
            torch.rand(7, generator=torch.Generator().manual_seed(8)),
            torch.tensor([0.0, 1.0, 0.0, -1.0, 1.0, 1.0, 0.0]),
            id="deep_svdd",
        ),
    ],
)
def test_loss_of_a_dataset_does_not_depend_on_the_batch_size(config, preds, target):
    expected = _loss_of_batches(config, preds, target, batch_size=len(target))
    for batch_size in (1, 2, 3):
        assert _loss_of_batches(config, preds, target, batch_size) == pytest.approx(expected, rel=1e-5)


def test_lovasz_loss_is_the_mean_over_the_classes_in_each_image():
    loss = loss_modules.LovaszSoftmaxLoss(LovaszSoftmaxLossConfig())
    preds = torch.randn(2, 4, 3, 3, generator=torch.Generator().manual_seed(0))
    target = torch.tensor([[[0, 0, 0], [0, 1, 1], [1, 1, 1]], [[3, 3, 3], [3, 3, 3], [3, 3, 3]]])
    assert loss(preds, target) == pytest.approx(
        ((loss(preds[:1], target[:1]) + loss(preds[1:], target[1:])) / 2).item()
    )
    # An image with one class has the loss of that class alone, as if there were no others.
    single_class = loss(preds[1:], target[1:]).item()
    assert single_class == pytest.approx(loss(preds[1:, [3, 0, 1, 2]], torch.zeros_like(target[1:])).item())


def test_nt_xent_loss_skips_a_row_without_its_pair():
    loss = loss_modules.NTXentLoss(NTXentLossConfig())
    preds = torch.randn(5, 4, generator=torch.Generator().manual_seed(0))
    target = torch.zeros(5)
    assert loss(preds, target) == loss(preds[:4], target[:4])
    assert loss.get_weight(preds, target) == 4
    assert loss(preds[:1], target[:1]) == 0 and loss.get_weight(preds[:1], target[:1]) == 0
    # The value of a batch without pairs does not count.
    assert _loss_of_batches(NTXentLossConfig(), preds, target, batch_size=4) == loss(preds[:4], target[:4]).item()


@pytest.mark.parametrize(
    "config",
    [SequenceSoftmaxCrossEntropyLossConfig(padding_id=0), SparsemaxLossConfig(padding_id=0)],
    ids=["softmax", "sparsemax"],
)
def test_token_losses_skip_the_padding_of_the_vocabulary(config):
    """Pretrained tokenizers have their own padding id, and Ludwig's padding id 2 is a token like any other then."""
    loss = loss_modules.create_loss(config)
    preds = torch.randn(2, 4, 6, generator=torch.Generator().manual_seed(0))
    target = torch.tensor([[5, 2, 0, 0], [2, 4, 3, 0]])
    is_target = target != 0
    assert loss(preds, target) == pytest.approx(loss(preds[is_target][None], target[is_target][None]).item())
    assert loss.get_weight(preds, target) == 5


def test_next_token_loss_only_skips_masked_tokens():
    """Only LLMs predict the next token. All their tokens count, also those with the padding id of other models."""
    loss = loss_modules.NextTokenSoftmaxCrossEntropyLoss(NextTokenSoftmaxCrossEntropyLossConfig(padding_id=0))
    preds = torch.randn(1, 4, 6, generator=torch.Generator().manual_seed(0))
    target = torch.tensor([[-100, 2, 0, 5]])
    expected = F.cross_entropy(preds[0, :-1], target[0, 1:])
    assert loss(preds, target) == pytest.approx(expected.item())
    assert loss.get_weight(preds, target) == 3
