"""Trains, evaluates, saves, loads and uses a small model with each loss and with encoders that once failed.

The unit tests of a loss or an encoder cannot find errors in its combination with the rest of a model: whether evaluation
can report the loss, whether the data reaches the encoder, or whether the saved model can be loaded.
"""

import logging
import wave
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import transformers
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from transformers import CLIPVisionConfig, CLIPVisionModel, SiglipVisionConfig, SiglipVisionModel

from ludwig.api import LudwigModel
from ludwig.error import ConfigValidationError
from ludwig.hyperopt.run import hyperopt
from ludwig.schema.features.loss.loss import get_loss_feature_registry
from ludwig.schema.model_config import ModelConfig

pytestmark = pytest.mark.integration_tests_i

NUM_ROWS = 60
LOSSES = [
    (feature_type, loss_type)
    for feature_type, losses in get_loss_feature_registry().items()
    if feature_type not in ("image", "anomaly")  # tested below
    for loss_type in losses
]


@pytest.fixture(scope="module")
def dataset() -> pd.DataFrame:
    random = np.random.default_rng(0)
    number = random.normal(size=NUM_ROWS)
    category = np.where(number > 0.5, "high", np.where(number < -0.5, "low", "middle"))
    words = [f"{c} {c} end" if n > 0 else f"{c} end" for c, n in zip(category, number)]
    series = [" ".join(f"{n + i:.2f}" for i in range(20)) for n in number]
    return pd.DataFrame(
        {
            "x": number,
            "number": number * 2 + 5,
            "binary": number > 0,
            "category": category,
            "text": words,
            "sequence": words,
            "set": words,
            "vector": [f"{n:.3f} {-n:.3f}" for n in number],
            "timeseries": series,
        }
    )


def _check_model(dataset: pd.DataFrame, output_directory, input_feature: dict, output_feature: dict) -> pd.DataFrame:
    config = {
        "input_features": [input_feature],
        "output_features": [output_feature],
        "trainer": {"epochs": 1, "batch_size": 16},
    }
    model = LudwigModel(config, backend="local", logging_level=logging.ERROR)
    results = model.train(dataset, output_directory=str(output_directory), skip_save_processed_input=True)
    metrics, _, _ = model.evaluate(dataset)
    loss = metrics[output_feature["name"]]["loss"]
    assert np.isfinite(loss)
    assert metrics["combined"]["loss"] == pytest.approx(loss, rel=1e-2)

    loaded = LudwigModel.load(f"{results.output_directory}/model", backend="local")
    predictions, _ = loaded.predict(dataset)
    pd.testing.assert_frame_equal(predictions, model.predict(dataset)[0])
    return predictions


@pytest.mark.parametrize("feature_type, loss_type", LOSSES)
def test_loss(dataset, tmp_path, feature_type, loss_type):
    output_feature = {"name": feature_type, "type": feature_type, "loss": {"type": loss_type}}
    predictions = _check_model(dataset, tmp_path, {"name": "x", "type": "number"}, output_feature)

    if feature_type == "category":
        assert np.stack(predictions["category_probabilities"]).sum(axis=1) == pytest.approx(1, abs=1e-4)


@pytest.mark.parametrize("class_order", [None, ["low", "mid", "high", "extreme"]])
@pytest.mark.parametrize("calibration", [False, True])
def test_ordered_classes(tmp_path, class_order, calibration):
    """The corn loss learns the order of the classes, which is not the one of their frequencies."""
    x = np.random.default_rng(0).uniform(-1, 1, 600)
    levels = np.digitize(x, [-0.8, -0.2, 0.7])  # the most frequent class is not the first one
    names = np.array(class_order or ["1", "2", "3", "10"])
    dataset = pd.DataFrame({"x": x, "level": names[levels]})
    output_feature = {"name": "level", "type": "category", "loss": {"type": "corn"}, "calibration": calibration}
    if class_order:
        output_feature["preprocessing"] = {"class_order": class_order}
    config = {
        "input_features": [{"name": "x", "type": "number"}],
        "combiner": {"type": "concat", "num_fc_layers": 1, "output_size": 32},
        "output_features": [output_feature],
        "trainer": {"epochs": 40, "batch_size": 32, "learning_rate": 0.02},
    }
    model = LudwigModel(config, backend="local", logging_level=logging.ERROR)
    model.train(dataset, output_directory=str(tmp_path), skip_save_processed_input=True)
    assert model.training_set_metadata["level"]["idx2str"] == list(names)
    metrics, predictions, _ = model.evaluate(dataset, collect_predictions=True)
    assert metrics["level"]["accuracy"] > 0.85
    assert metrics["level"]["hits_at_k"] > 0.95
    probabilities = np.stack(predictions["level_probabilities"])
    assert probabilities.sum(axis=1) == pytest.approx(1, abs=1e-4)


@pytest.mark.parametrize("loss_type", ["softmax_cross_entropy", "focal", "dice", "lovasz_softmax"])
def test_segmentation_loss(tmp_path, loss_type):
    rows = []
    for index in range(20):
        mask = np.zeros((32, 32), dtype=np.uint8)
        mask[index % 16 : index % 16 + 12, 4:20] = 255
        paths = [str(tmp_path / f"{name}_{index}.png") for name in ("image", "mask")]
        for path, pixels in zip(paths, (mask // 2 + index, mask)):
            Image.fromarray(np.stack([pixels] * 3, axis=-1)).save(path)
        rows.append(paths)
    preprocessing = {"num_channels": 3, "height": 32, "width": 32, "infer_image_dimensions": False}
    output_feature = {
        "name": "mask",
        "type": "image",
        "decoder": {"type": "unet"},
        "loss": {"type": loss_type},
        "preprocessing": {**preprocessing, "num_classes": 2},
    }
    config = {
        "input_features": [{"name": "image", "type": "image", "encoder": {"type": "unet"}}],
        "output_features": [output_feature],
        "trainer": {"epochs": 1, "batch_size": 8},
    }
    dataset = pd.DataFrame(rows, columns=["image", "mask"])
    model = LudwigModel(config, backend="local", logging_level=logging.ERROR)
    model.train(dataset, output_directory=str(tmp_path), skip_save_processed_input=True)
    assert np.isfinite(model.evaluate(dataset)[0]["mask"]["loss"])


@pytest.mark.parametrize(
    "feature_type, encoder",
    [
        ("text", {"type": "tf_idf"}),
        ("text", {"type": "mamba2", "d_model": 16, "n_layers": 1, "num_heads": 2}),
        ("sequence", {"type": "jamba", "d_model": 16, "n_layers": 2, "num_heads": 2, "attention_every_k": 2}),
        ("vector", {"type": "passthrough"}),
        ("timeseries", {"type": "passthrough"}),
        ("timeseries", {"type": "passthrough", "reduce_output": "mean"}),
        ("timeseries", {"type": "mamba2", "d_model": 16, "n_layers": 1, "num_heads": 2}),
        ("timeseries", {"type": "jamba", "d_model": 16, "n_layers": 2, "num_heads": 2, "attention_every_k": 2}),
        ("timeseries", {"type": "nbeats", "layer_size": 16}),
        ("timeseries", {"type": "patchtst", "d_model": 16, "num_layers": 1, "num_heads": 2}),
        ("timeseries", {"type": "patchtst", "patch_size": 64, "d_model": 16, "num_layers": 1, "num_heads": 2}),
    ],
    ids=lambda value: value if isinstance(value, str) else "-".join(map(str, value.values())),
)
def test_encoder(dataset, tmp_path, feature_type, encoder):
    output_feature = {"name": "category", "type": "category"}
    _check_model(dataset, tmp_path, {"name": feature_type, "type": feature_type, "encoder": encoder}, output_feature)


def test_sequence_combiner_without_a_sequence_is_an_error(dataset):
    config = {
        "input_features": [{"name": "x", "type": "number"}, {"name": "vector", "type": "vector"}],
        "output_features": [{"name": "category", "type": "category"}],
        "combiner": {"type": "sequence"},
        "trainer": {"epochs": 1},
    }
    with pytest.raises(ConfigValidationError, match="reduce_output: null"):
        LudwigModel(config, backend="local", logging_level=logging.ERROR).train(dataset, skip_save_model=True)


@pytest.mark.parametrize("encoder", ["parallel_cnn", "rnn", "mamba2"])
def test_audio(tmp_path, encoder):
    rows = []
    for index in range(24):
        frequency = 300 + 500 * (index % 2)
        samples = (np.sin(2 * np.pi * frequency * np.arange(4000) / 8000) * 20000).astype("<i2")
        path = str(tmp_path / f"{index}.wav")
        with wave.open(path, "wb") as file:
            file.setnchannels(1)
            file.setsampwidth(2)
            file.setframerate(8000)
            file.writeframes(samples.tobytes())
        rows.append((path, "high" if index % 2 else "low"))
    dataset = pd.DataFrame(rows, columns=["audio", "category"])
    # The limit is a fraction of a second, which was once rejected without an error.
    preprocessing = {"type": "fbank", "audio_file_length_limit_in_s": 0.5, "num_filter_bands": 20}
    input_feature = {
        "name": "audio",
        "type": "audio",
        "encoder": {"type": encoder},
        "preprocessing": preprocessing,
    }
    _check_model(dataset, tmp_path, input_feature, {"name": "category", "type": "category"})


@pytest.fixture(scope="module")
def anomaly_dataset() -> pd.DataFrame:
    """Normal examples are around 0. The training set only has them, the others also have anomalies, around 4."""
    random = np.random.default_rng(0)
    label = np.array([0] * 400 + [0, 1] * 100)
    split = np.array([0] * 400 + [1] * 100 + [2] * 100)
    columns = {name: random.normal(size=600) + 4 * label for name in ("a", "b", "c")}
    return pd.DataFrame({**columns, "anomaly": label, "split": split})


def _anomaly_config(**output_feature) -> dict:
    return {
        "input_features": [
            {"name": name, "type": "number", "preprocessing": {"normalization": "zscore"}} for name in ("a", "b", "c")
        ],
        "output_features": [{"name": "anomaly", "type": "anomaly", **output_feature}],
        "preprocessing": {"split": {"type": "fixed"}},
        "trainer": {"epochs": 30, "learning_rate": 0.001, "batch_size": 32},
    }


@pytest.mark.parametrize(
    "loss",
    [{"type": "deep_svdd"}, {"type": "deep_svdd", "nu": 0}, {"type": "deep_sad"}, {"type": "drocc"}],
    ids=["soft_svdd", "hard_svdd", "deep_sad", "drocc"],
)
def test_anomaly_detection(tmp_path, anomaly_dataset, loss):
    model = LudwigModel(_anomaly_config(loss=loss), backend="local", logging_level=logging.ERROR)
    results = model.train(anomaly_dataset, output_directory=str(tmp_path), skip_save_processed_input=True)
    losses = results.train_stats["training"]["anomaly"]["loss"]
    assert losses[-1] < 0.95 * losses[0]
    model = LudwigModel.load(f"{results.output_directory}/model", backend="local")
    test_set = anomaly_dataset[anomaly_dataset["split"] == 2].reset_index(drop=True)

    metrics, _, _ = model.evaluate(test_set, collect_overall_stats=True, collect_predictions=True)
    assert metrics["anomaly"]["anomaly_auroc"] > 0.95
    assert metrics["anomaly"]["f1_max"] > 0.9

    predictions, _ = model.predict(test_set.drop(columns="anomaly"))
    is_anomaly = test_set["anomaly"] == 1
    # The threshold is the 95th percentile of the normal examples of the validation set.
    assert predictions["anomaly_predictions"][~is_anomaly].mean() < 0.2
    assert predictions["anomaly_predictions"][is_anomaly].mean() > 0.8


def test_anomaly_detection_without_labels(tmp_path, anomaly_dataset):
    dataset = anomaly_dataset[anomaly_dataset["anomaly"] == 0].drop(columns="anomaly")
    model = LudwigModel(_anomaly_config(threshold=3.5), backend="local", logging_level=logging.ERROR)
    model.train(dataset, output_directory=str(tmp_path), skip_save_processed_input=True)

    predictions, _ = model.predict(anomaly_dataset.drop(columns="anomaly"))

    expected = predictions["anomaly_anomaly_score"] >= 3.5
    assert (predictions["anomaly_predictions"] == expected).all()


def test_drocc_penalizes_a_collapsed_model(tmp_path, anomaly_dataset):
    model = LudwigModel(_anomaly_config(loss={"type": "drocc"}), backend="local", logging_level=logging.ERROR)
    model.train(anomaly_dataset, output_directory=str(tmp_path), skip_save_processed_input=True)
    output_feature = model.model.output_features.get("anomaly").train()
    device = output_feature.decoder_obj.center.device
    combiner_output = torch.randn(8, output_feature.input_size, device=device)
    target = torch.zeros(8, device=device)
    outputs = output_feature({"combiner_output": combiner_output}, {}, target=target)
    assert 0 <= outputs["perturbation_loss"].item() < 1

    with torch.no_grad():  # collapse: any input is mapped to the center
        output_feature.decoder_obj.center.zero_()
        for parameter in output_feature.fc_stack.parameters():
            parameter.zero_()
    outputs = output_feature({"combiner_output": combiner_output}, {}, target=target)
    assert outputs["perturbation_loss"].item() == pytest.approx(1)


@pytest.mark.parametrize("combiner_type, is_warning_expected", [(None, False), ("ft_transformer", True)])
def test_warns_if_the_scores_can_become_useless(tmp_path, anomaly_dataset, caplog, combiner_type, is_warning_expected):
    config = _anomaly_config()
    config["trainer"]["epochs"] = 1
    if combiner_type:
        config["combiner"] = {"type": combiner_type}
    model = LudwigModel(config, backend="local", logging_level=logging.WARNING)
    with caplog.at_level(logging.WARNING):
        model.train(anomaly_dataset, output_directory=str(tmp_path), skip_save_processed_input=True)
    assert model.config["combiner"]["type"] == (combiner_type or "concat")
    assert ("may stop to tell anomalies" in caplog.text) == is_warning_expected


def test_labeled_anomalies_do_not_make_a_model_look_worse(tmp_path, anomaly_dataset):
    model = LudwigModel(_anomaly_config(), backend="local", logging_level=logging.ERROR)
    model.train(anomaly_dataset, output_directory=str(tmp_path), skip_save_processed_input=True)
    test_set = anomaly_dataset[anomaly_dataset["split"] == 2].drop(columns="split")
    losses = []
    for dataset in (test_set, test_set[test_set["anomaly"] == 0]):
        for batch_size in (7, 100):  # the loss is the same for any batch size
            metrics, _, _ = model.evaluate(dataset, batch_size=batch_size)
            losses += [metrics["anomaly"]["loss"], metrics["combined"]["loss"]]
    assert losses == pytest.approx([losses[0]] * 8, rel=1e-4)


def test_online_training_chooses_an_anomaly_threshold(anomaly_dataset):
    model = LudwigModel(_anomaly_config(), backend="local", logging_level=logging.ERROR)
    normal = anomaly_dataset[anomaly_dataset["anomaly"] == 0]
    model.train_online(normal)
    assert model.predict(normal)[0]["anomaly_predictions"].mean() == pytest.approx(0.05, abs=0.02)


@pytest.mark.parametrize(
    "encoder, model_cls, vision_config",
    [("clip", CLIPVisionModel, CLIPVisionConfig), ("siglip", SiglipVisionModel, SiglipVisionConfig)],
)
def test_pretrained_image_encoder_is_loaded_without_the_original_model(tmp_path, encoder, model_cls, vision_config):
    pretrained = tmp_path / "pretrained"
    sizes = {"hidden_size": 16, "intermediate_size": 16, "num_hidden_layers": 1, "num_attention_heads": 2}
    model_cls(vision_config(**sizes, image_size=32, patch_size=16)).save_pretrained(pretrained)
    rows = []
    for index in range(20):
        path = str(tmp_path / f"{index}.png")
        Image.fromarray(np.full((24, 24, 3), 200 * (index % 2) + index, dtype=np.uint8)).save(path)
        rows.append((path, "light" if index % 2 else "dark"))
    dataset = pd.DataFrame(rows, columns=["image", "category"])
    image_feature = {
        "name": "image",
        "type": "image",
        "encoder": {"type": encoder, "pretrained_model_name_or_path": str(pretrained)},
    }
    config = {
        "input_features": [image_feature],
        "output_features": [{"name": "category", "type": "category"}],
        "trainer": {"epochs": 1, "batch_size": 8},
    }
    model = LudwigModel(config, backend="local", logging_level=logging.ERROR)
    results = model.train(dataset, output_directory=str(tmp_path / "results"), skip_save_processed_input=True)
    expected, _ = model.predict(dataset)
    pretrained.rename(tmp_path / "moved")
    predictions, _ = LudwigModel.load(f"{results.output_directory}/model", backend="local").predict(dataset)
    pd.testing.assert_frame_equal(predictions, expected)

    # The config of the trained model with another pretrained model uses the architecture and the weights of the other one.
    other = model_cls(vision_config(**{**sizes, "hidden_size": 32}, image_size=32, patch_size=16))
    other.save_pretrained(tmp_path / "other")
    trained_config = model.config
    encoder_config = trained_config["input_features"][0]["encoder"]
    encoder_config["pretrained_model_name_or_path"] = str(tmp_path / "other")
    encoder_config["saved_weights_in_checkpoint"] = True
    encoder_obj = (
        LudwigModel.create_model(ModelConfig.from_dict(trained_config)).input_features.get("image").encoder_obj
    )
    for name, weights in other.state_dict().items():
        assert torch.equal(encoder_obj.model.state_dict()[name].cpu(), weights), name


@pytest.mark.parametrize("has_normal_examples", [False, True])
def test_validation_set_with_only_anomalies_does_not_select_the_first_model(
    tmp_path, anomaly_dataset, has_normal_examples
):
    dataset = anomaly_dataset.copy()
    is_validation = dataset["split"] == 1
    dataset.loc[is_validation, "anomaly"] = 1
    if has_normal_examples:
        dataset.loc[dataset.index[is_validation][:5], "anomaly"] = 0
    config = _anomaly_config()
    config["trainer"].update({"epochs": 8, "early_stop": 2})
    model = LudwigModel(config, backend="local", logging_level=logging.ERROR)
    results = model.train(dataset, output_directory=str(tmp_path), skip_save_processed_input=True)
    validation_losses = results.train_stats["validation"]["anomaly"]["loss"]
    assert np.isnan(validation_losses).all() == (not has_normal_examples)
    if not has_normal_examples:
        assert len(validation_losses) == 8


def test_combined_loss_is_the_sum_of_the_losses_for_any_batch_size(tmp_path, anomaly_dataset):
    config = _anomaly_config()
    config["output_features"].append(
        {"name": "y", "type": "number", "loss": {"type": "mean_squared_error", "weight": 2}}
    )
    config["trainer"]["epochs"] = 2
    dataset = anomaly_dataset.assign(y=np.linspace(0, 1, len(anomaly_dataset)))
    model = LudwigModel(config, backend="local", logging_level=logging.ERROR)
    model.train(dataset, output_directory=str(tmp_path), skip_save_processed_input=True)
    for batch_size in (7, 600):
        metrics, _, _ = model.evaluate(dataset, batch_size=batch_size)
        expected = metrics["anomaly"]["loss"] + 2 * metrics["y"]["loss"]
        assert metrics["combined"]["loss"] == pytest.approx(expected, rel=1e-5)


def test_rmspe_loss_of_all_examples_for_any_batch_size(tmp_path):
    """The root is taken of the mean over all examples, for the metric, the loss of the feature and the combined loss."""
    rng = np.random.default_rng(0)
    x = rng.uniform(1, 10, 64)
    dataset = pd.DataFrame({"x": x, "y": 2 * x + rng.uniform(0.5, 1.5, 64)})
    config = {
        "input_features": [{"name": "x", "type": "number"}],
        "output_features": [{"name": "y", "type": "number", "loss": {"type": "root_mean_squared_percentage_error"}}],
        "trainer": {"epochs": 1, "batch_size": 16},
    }
    model = LudwigModel(config, backend="local", logging_level=logging.ERROR)
    model.train(dataset, output_directory=str(tmp_path), skip_save_processed_input=True)
    predictions, _ = model.predict(dataset)
    expected = np.sqrt(np.mean(((dataset["y"] - predictions["y_predictions"]) / dataset["y"]) ** 2))
    for batch_size in (7, 64):
        metrics, _, _ = model.evaluate(dataset, batch_size=batch_size)
        assert metrics["y"]["root_mean_squared_percentage_error"] == pytest.approx(expected, rel=1e-4)
        assert metrics["y"]["loss"] == pytest.approx(expected, rel=1e-4)
        assert metrics["combined"]["loss"] == pytest.approx(expected, rel=1e-4)


@pytest.mark.parametrize("loss", ["deep_svdd", "drocc"])
def test_other_outputs_select_the_model_if_all_validation_examples_are_anomalies(tmp_path, anomaly_dataset, loss):
    dataset = anomaly_dataset.assign(y=np.linspace(0, 1, len(anomaly_dataset)))
    dataset.loc[dataset["split"] == 1, "anomaly"] = 1
    config = _anomaly_config(loss={"type": loss})
    config["output_features"].append({"name": "y", "type": "number"})
    config["trainer"].update({"epochs": 3, "validation_field": "combined", "validation_metric": "loss"})
    model = LudwigModel(config, backend="local", logging_level=logging.ERROR)
    results = model.train(dataset, output_directory=str(tmp_path), skip_save_processed_input=True)
    statistics = results.train_stats["validation"]
    assert np.isnan(statistics["anomaly"]["loss"]).all()
    assert statistics["combined"]["loss"] == pytest.approx(statistics["y"]["loss"])


def _train_and_load_without_pretrained_model(
    config: dict, dataset: pd.DataFrame, pretrained: Path, tmp_path: Path, needs_weights: bool = False
):
    """Checks that a saved model has the same predictions, and does not need the pretrained model of its encoder.

    With `needs_weights`, only the loading of the model works without the pretrained one.
    """
    model = LudwigModel(config, backend="local", logging_level=logging.ERROR)
    results = model.train(dataset, output_directory=str(tmp_path / "results"), skip_save_processed_input=True)
    expected, _ = model.predict(dataset)
    (weights,) = pretrained.glob("*.safetensors")
    weights.rename(tmp_path / "weights")
    loaded_model = LudwigModel.load(f"{results.output_directory}/model", backend="local")
    if needs_weights:
        (tmp_path / "weights").rename(weights)
    predictions, _ = loaded_model.predict(dataset)
    pd.testing.assert_frame_equal(predictions, expected)


@pytest.mark.parametrize("reduce_output", ["mean", None])
def test_pretrained_audio_encoder(tmp_path, reduce_output):
    sizes = {"hidden_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2, "intermediate_size": 32}
    pretrained = tmp_path / "pretrained"
    model_config = transformers.Wav2Vec2Config(**sizes, conv_dim=[16] * 7, num_conv_pos_embeddings=16)
    transformers.Wav2Vec2Model(model_config).save_pretrained(pretrained)

    generator = np.random.default_rng(0)
    paths = []
    for index in range(16):
        sampling_rate = [8_000, 22_050][index % 2]  # the encoder needs 16 kHz
        path = tmp_path / f"{index}.wav"
        with wave.open(str(path), "wb") as file:
            file.setnchannels(1)
            file.setsampwidth(2)
            file.setframerate(sampling_rate)
            file.writeframes(generator.integers(-9_000, 9_000, sampling_rate // 2, dtype=np.int16).tobytes())
        paths.append(str(path))
    dataset = pd.DataFrame({"audio": paths, "category": ["a", "b"] * 8})
    encoder = {"type": "wav2vec2", "pretrained_model_name_or_path": str(pretrained), "reduce_output": reduce_output}
    config = {
        "input_features": [
            {
                "name": "audio",
                "type": "audio",
                "encoder": encoder,
                "preprocessing": {"audio_file_length_limit_in_s": 0.5},
            }
        ],
        "output_features": [{"name": "category", "type": "category"}],
        "trainer": {"epochs": 1, "batch_size": 8},
    }
    _train_and_load_without_pretrained_model(config, dataset, pretrained, tmp_path)


def _save_word_tokenizer(path: Path, words: list[str]) -> int:
    """Saves a tokenizer that splits texts into words, and returns the size of its vocabulary."""
    vocab = ["<s>", "<pad>", "</s>", "<unk>", *words]
    tokenizer = Tokenizer(WordLevel({word: index for index, word in enumerate(vocab)}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.post_processor = TemplateProcessing(single="<s> $A </s>", special_tokens=[("<s>", 0), ("</s>", 2)])
    transformers.PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, bos_token="<s>", eos_token="</s>", pad_token="<pad>", unk_token="<unk>"
    ).save_pretrained(path)
    return len(vocab)


@pytest.mark.parametrize(
    "encoder_type,cache_embeddings",
    [("roberta", False), ("roberta", True), ("auto_transformer", False), ("auto_transformer", True), ("gpt2", False)],
)
def test_pretrained_text_encoder_of_other_size(tmp_path, encoder_type, cache_embeddings):
    # The configs of these encoders do not have parameters for the size of the model.
    pretrained = tmp_path / "pretrained"
    vocab_size = _save_word_tokenizer(pretrained, ["good", "bad", "movie"])
    sizes = {"hidden_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2, "intermediate_size": 32}
    if encoder_type == "gpt2":
        model_config = transformers.GPT2Config(n_embd=32, n_layer=1, n_head=2, vocab_size=vocab_size, n_positions=64)
        transformers.GPT2Model(model_config).save_pretrained(pretrained)
    else:
        model_config = transformers.RobertaConfig(**sizes, vocab_size=vocab_size, max_position_embeddings=64)
        transformers.RobertaModel(model_config).save_pretrained(pretrained)

    dataset = pd.DataFrame({"text": ["good movie", "bad movie"] * 10, "category": ["a", "b"] * 10})
    encoder = {"type": encoder_type, "pretrained_model_name_or_path": str(pretrained)}
    encoder["trainable"] = not cache_embeddings
    preprocessing = {"cache_encoder_embeddings": cache_embeddings}
    config = {
        "input_features": [{"name": "text", "type": "text", "encoder": encoder, "preprocessing": preprocessing}],
        "output_features": [{"name": "category", "type": "category"}],
        "trainer": {"epochs": 1, "batch_size": 8},
    }
    # Ludwig computes the embeddings with the original model before it calls the trained one.
    _train_and_load_without_pretrained_model(config, dataset, pretrained, tmp_path, needs_weights=cache_embeddings)


def test_cached_embeddings_of_model_without_pooling_weights(tmp_path):
    pretrained = tmp_path / "pretrained"
    vocab_size = _save_word_tokenizer(pretrained, ["good", "bad", "movie"])
    sizes = {"hidden_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2, "intermediate_size": 32}
    model_config = transformers.RobertaConfig(**sizes, vocab_size=vocab_size, max_position_embeddings=64)
    transformers.RobertaModel(model_config, add_pooling_layer=False).save_pretrained(pretrained)

    dataset = pd.DataFrame({"text": ["good movie", "bad movie"] * 10, "category": ["a", "b"] * 10})
    dataset["other_text"] = dataset["text"]
    feature = {
        "type": "text",
        "encoder": {
            "type": "roberta",
            "pretrained_model_name_or_path": str(pretrained),
            "trainable": False,
            "reduce_output": "cls_pooled",
        },
        "preprocessing": {"cache_encoder_embeddings": True},
    }
    config = {
        "input_features": [{"name": "other_text", "tied": "text", **feature}, {"name": "text", **feature}],
        "output_features": [{"name": "category", "type": "category"}],
        "trainer": {"epochs": 1, "batch_size": 8},
    }
    model = LudwigModel(config, backend="local", logging_level=logging.ERROR)
    model.train(dataset, skip_save_training_description=True, output_directory=str(tmp_path / "results"))
    predictions, _ = model.predict(dataset)
    repeated_predictions, _ = model.predict(dataset)
    pd.testing.assert_frame_equal(repeated_predictions, predictions)


@pytest.mark.parametrize("is_first_cached,is_second_cached", [(True, False), (False, True), (True, True)])
def test_tied_text_features_keep_their_own_caching(tmp_path, is_first_cached, is_second_cached):
    pretrained = tmp_path / "pretrained"
    vocab_size = _save_word_tokenizer(pretrained, ["good", "bad", "movie"])
    sizes = {"hidden_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2, "intermediate_size": 32}
    model_config = transformers.BertConfig(**sizes, vocab_size=vocab_size, max_position_embeddings=64)
    transformers.BertModel(model_config).save_pretrained(pretrained)

    dataset = pd.DataFrame({"text": ["good movie", "bad movie"] * 10, "category": ["a", "b"] * 10})
    dataset["other_text"] = dataset["text"].to_numpy()[::-1]
    encoder = {"type": "bert", "pretrained_model_name_or_path": str(pretrained), "trainable": False}
    config = {
        "input_features": [
            {
                "name": "text",
                "type": "text",
                "encoder": encoder,
                "preprocessing": {"cache_encoder_embeddings": is_first_cached},
            },
            {
                "name": "other_text",
                "type": "text",
                "tied": "text",
                "encoder": encoder,
                "preprocessing": {"cache_encoder_embeddings": is_second_cached},
            },
        ],
        "output_features": [{"name": "category", "type": "category"}],
        "trainer": {"epochs": 1, "batch_size": 8},
    }
    _train_and_load_without_pretrained_model(config, dataset, pretrained, tmp_path, needs_weights=True)


def test_pretrained_text_encoder_with_half_precision(tmp_path):
    pretrained = tmp_path / "pretrained"
    vocab_size = _save_word_tokenizer(pretrained, ["good", "bad", "movie"])
    sizes = {"hidden_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2, "intermediate_size": 32}
    model_config = transformers.BertConfig(**sizes, vocab_size=vocab_size, max_position_embeddings=64)
    transformers.BertModel(model_config).half().save_pretrained(pretrained)

    dataset = pd.DataFrame({"text": ["good movie", "bad movie"] * 10, "category": ["a", "b"] * 10})
    encoder = {"type": "auto_transformer", "pretrained_model_name_or_path": str(pretrained), "trainable": True}
    config = {
        "input_features": [{"name": "text", "type": "text", "encoder": encoder}],
        "output_features": [{"name": "category", "type": "category"}],
        "trainer": {"epochs": 1, "batch_size": 8},
    }
    _train_and_load_without_pretrained_model(config, dataset, pretrained, tmp_path)


def test_validation_metric_that_a_model_does_not_report(tmp_path):
    # The hits at 3 are only reported for more than 3 categories, which are not known before the preprocessing.
    dataset = pd.DataFrame({"size": range(20), "color": ["red", "blue"] * 10})
    config = {
        "input_features": [{"name": "size", "type": "number"}],
        "output_features": [{"name": "color", "type": "category"}],
        "trainer": {"epochs": 1, "validation_metric": "hits_at_k"},
    }
    model = LudwigModel(config, backend="local", logging_level=logging.ERROR)
    with pytest.raises(ValueError, match="`hits_at_k` could not be computed for the output feature `color`.*accuracy"):
        model.train(dataset, output_directory=str(tmp_path))


def test_search_for_a_metric_that_is_not_reported(tmp_path):
    dataset = pd.DataFrame({"size": range(20), "color": ["red", "blue"] * 10})
    config = {
        "input_features": [{"name": "size", "type": "number"}],
        "output_features": [{"name": "color", "type": "category"}],
        "hyperopt": {
            "output_feature": "color",
            "metric": "focal",
            "parameters": {"trainer.learning_rate": {"space": "uniform", "lower": 0.001, "upper": 0.1}},
            "executor": {"type": "optuna", "num_samples": 1},
        },
    }
    with pytest.raises(ValueError, match="`focal` is a loss function: use `loss`"):
        hyperopt(config, dataset=dataset, output_directory=str(tmp_path))


@pytest.fixture(scope="module")
def noisy_dataset() -> pd.DataFrame:
    random = np.random.default_rng(0)
    x, z = random.normal(100, 20, 300), random.normal(size=300)
    noisy = x + random.normal(0, 20, 300)
    return pd.DataFrame({"x": x, "z": z, "binary": noisy > 100, "category": np.digitize(noisy, [85, 115]).astype(str)})


def train_on_noisy_dataset(dataset, directory, output_feature, encoder=None, **sections) -> LudwigModel:
    config = {
        "input_features": [
            {"name": "x", "type": "number", "encoder": encoder or {"type": "dense"}},
            {"name": "z", "type": "number", "encoder": {"type": "dense"}},
        ],
        "output_features": [output_feature],
        "trainer": {"epochs": 3, "batch_size": 32, "learning_rate": 0.01},
    }
    config["trainer"].update(sections.pop("trainer", {}))
    model = LudwigModel({**config, **sections}, backend="local", logging_level=logging.ERROR)
    model.train(dataset, output_directory=str(directory), skip_save_processed_input=True)
    return model


@pytest.mark.parametrize(
    "output_feature",
    [
        {"name": "binary", "type": "binary", "decoder": {"type": "mlp_classifier", "dropout": 0.5}},
        {
            "name": "category",
            "type": "category",
            "decoder": {"type": "classifier", "num_fc_layers": 1, "fc_dropout": 0.5},
        },
        {
            "name": "category",
            "type": "category",
            "decoder": {"type": "mlp_classifier", "dropout": 0.5, "calibration": "temperature_scaling"},
            "loss": {"type": "corn"},
        },
    ],
    ids=["binary", "category", "calibrated_corn"],
)
def test_dropout_uncertainty(tmp_path, noisy_dataset, output_feature):
    name = output_feature["name"]
    output_feature = {**output_feature, "decoder": {**output_feature["decoder"], "mc_dropout_samples": 10}}
    model = train_on_noisy_dataset(noisy_dataset, tmp_path, output_feature)
    model.save(str(tmp_path / "saved"))
    predictions, _ = model.predict(noisy_dataset, skip_save_predictions=False, output_directory=str(tmp_path))

    uncertainty = predictions[f"{name}_uncertainty"]
    assert len(uncertainty) == len(noisy_dataset)
    assert uncertainty.between(0, 0.25).all() and uncertainty.max() > 1e-4
    assert np.stack(predictions[f"{name}_probabilities"]).sum(axis=1) == pytest.approx(1, abs=1e-4)

    loaded = LudwigModel.load(str(tmp_path / "saved"), backend="local")
    loaded_predictions, _ = loaded.predict(noisy_dataset)
    assert loaded_predictions[f"{name}_uncertainty"].to_numpy() == pytest.approx(uncertainty.to_numpy(), abs=1e-5)


def test_calibration_of_decoder(tmp_path, noisy_dataset, caplog):
    decoder = {"type": "mlp_classifier", "calibration": "temperature_scaling"}
    with caplog.at_level(logging.INFO, logger="ludwig.utils.calibration"):
        model = train_on_noisy_dataset(
            noisy_dataset, tmp_path, {"name": "binary", "type": "binary", "decoder": decoder}
        )
    assert any(message.startswith("Optimal temperature") for message in caplog.messages)

    # Other temperatures than the default of 1 have to survive saving the model.
    model.model.output_features.get("binary").calibration_module.temperature.fill_(3)
    model.save(str(tmp_path / "saved"))
    loaded = LudwigModel.load(str(tmp_path / "saved"), backend="local")
    assert loaded.model.output_features.get("binary").calibration_module.temperature.item() == 3


def test_model_whose_calibration_was_not_saved_can_be_loaded(tmp_path, noisy_dataset, caplog):
    decoder = {"type": "mlp_classifier", "calibration": "temperature_scaling"}
    model = train_on_noisy_dataset(noisy_dataset, tmp_path, {"name": "binary", "type": "binary", "decoder": decoder})
    calibration = model.model.output_features.get("binary").calibration_module
    del calibration.temperature  # Earlier versions did not register it as a parameter if there was a GPU.
    model.save(str(tmp_path / "saved"))
    loaded = LudwigModel.load(str(tmp_path / "saved"), backend="local", logging_level=logging.WARNING)
    assert loaded.model.output_features.get("binary").calibration_module.temperature.item() == 1
    assert any("not calibrated" in message for message in caplog.messages)


@pytest.mark.parametrize("encoder_type", ["ple", "bins"])
@pytest.mark.parametrize("normalization", ["zscore", "log1p", None])
def test_bins_contain_the_same_number_of_examples(tmp_path, noisy_dataset, encoder_type, normalization):
    config = {
        "input_features": [
            {
                "name": "x",
                "type": "number",
                "encoder": {"type": encoder_type, "num_bins": 10},
                "preprocessing": {"normalization": normalization},
            }
        ],
        "output_features": [{"name": "binary", "type": "binary"}],
        "preprocessing": {"split": {"type": "random", "probabilities": [1, 0, 0]}},
        "trainer": {"train_steps": 1},
    }
    model = LudwigModel(config, backend="local", logging_level=logging.ERROR)
    training_set = model.train(noisy_dataset, output_directory=str(tmp_path)).preprocessed_data.training_set
    model.save(str(tmp_path / "saved"))
    edges = model.model.input_features.get("x").encoder_obj.bin_edges
    inputs = next(values for column, values in training_set.dataset.items() if column.startswith("x_"))
    assert np.histogram(inputs, edges.cpu().numpy())[0] == pytest.approx(len(inputs) / 10, abs=2)

    loaded = LudwigModel.load(str(tmp_path / "saved"), backend="local")
    assert torch.equal(loaded.model.input_features.get("x").encoder_obj.bin_edges, edges)


@pytest.mark.parametrize("model_soup", ["uniform", "greedy"])
def test_model_soup(tmp_path, noisy_dataset, model_soup):
    trainer = {"model_soup": model_soup, "model_soup_top_k": 3, "epochs": 6}
    model = train_on_noisy_dataset(noisy_dataset, tmp_path, {"name": "binary", "type": "binary"}, trainer=trainer)
    metrics, _, _ = model.evaluate(noisy_dataset)
    assert metrics["binary"]["roc_auc"] > 0.7


def test_contrastive_pretraining(tmp_path, noisy_dataset, caplog):
    """The embeddings of two features become more similar if one of them follows from the other."""
    dataset = noisy_dataset.assign(z=(noisy_dataset["x"] - 100) ** 2)
    trainer = {"contrastive_pretrain_epochs": 5}
    with caplog.at_level(logging.INFO, logger="ludwig.trainers.trainer"):
        train_on_noisy_dataset(dataset, tmp_path, {"name": "binary", "type": "binary"}, trainer=trainer)
    losses = [float(m.rsplit(" ", 1)[1]) for m in caplog.messages if m.startswith("Contrastive pre-alignment")]
    assert len(losses) == 5
    assert losses[-1] < 0.9 * losses[0]


def test_contrastive_pretraining_needs_two_features():
    config = {
        "input_features": [{"name": "x", "type": "number"}],
        "output_features": [{"name": "binary", "type": "binary"}],
        "trainer": {"contrastive_pretrain_epochs": 1},
    }
    with pytest.raises(ConfigValidationError, match="at least 2"):
        ModelConfig.from_dict(config)
