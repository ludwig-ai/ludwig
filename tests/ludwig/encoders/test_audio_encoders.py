import numpy as np
import pytest
import torch
from transformers import (
    HubertConfig,
    HubertModel,
    Wav2Vec2Config,
    Wav2Vec2FeatureExtractor,
    Wav2Vec2Model,
    WhisperConfig,
    WhisperFeatureExtractor,
    WhisperModel,
)

from ludwig.constants import AUDIO, ENCODER_OUTPUT, MODEL_ECD
from ludwig.encoders.audio_encoders import HuBERTEncoder, Wav2Vec2Encoder, WhisperEncoder
from ludwig.schema.encoders.utils import get_encoder_cls

NUM_SAMPLES = 16_000
WAVEFORM_SIZES = {
    "hidden_size": 32,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "intermediate_size": 32,
    "conv_dim": [16] * 7,
    "num_conv_pos_embeddings": 16,
}
WHISPER_SIZES = {
    "d_model": 32,
    "encoder_layers": 1,
    "decoder_layers": 1,
    "encoder_attention_heads": 2,
    "decoder_attention_heads": 2,
    "encoder_ffn_dim": 32,
    "decoder_ffn_dim": 32,
    "vocab_size": 60,
    "pad_token_id": 0,
    "bos_token_id": 1,
    "eos_token_id": 2,
    "decoder_start_token_id": 1,
}
ENCODERS = {
    "wav2vec2": (Wav2Vec2Encoder, Wav2Vec2Model, Wav2Vec2Config(**WAVEFORM_SIZES)),
    "wav2vec2_layer_norm": (
        Wav2Vec2Encoder,
        Wav2Vec2Model,
        Wav2Vec2Config(**WAVEFORM_SIZES, feat_extract_norm="layer", do_stable_layer_norm=True),
    ),
    "hubert": (HuBERTEncoder, HubertModel, HubertConfig(**WAVEFORM_SIZES)),
    "whisper": (WhisperEncoder, WhisperModel, WhisperConfig(**WHISPER_SIZES)),
}


def _create_encoder(name: str, tmp_path, reduce_output: str | None):
    """Returns the encoder, the pretrained model that it uses, and the config of the encoder."""
    encoder_class, model_class, model_config = ENCODERS[name]
    model = model_class(model_config).eval()
    model.save_pretrained(tmp_path / "pretrained")
    encoder_type = name.split("_")[0]
    config = get_encoder_cls(MODEL_ECD, AUDIO, encoder_type).from_dict(
        {
            "type": encoder_type,
            "pretrained_model_name_or_path": str(tmp_path / "pretrained"),
            "reduce_output": reduce_output,
        }
    )
    config.max_sequence_length = NUM_SAMPLES  # the audio feature sets it
    return encoder_class(encoder_config=config, **_get_parameters(config)).eval(), model, config


def _get_parameters(config) -> dict:
    return {name: value for name, value in config.to_dict().items() if name not in ("type", "skip")}


@pytest.fixture
def waveforms() -> list[np.ndarray]:
    generator = np.random.default_rng(0)
    return [generator.normal(0.1, 0.3, num_samples).astype(np.float32) for num_samples in (NUM_SAMPLES, 9_000)]


@pytest.mark.parametrize("name", ENCODERS)
def test_same_output_as_pretrained_model_with_its_feature_extractor(name, waveforms, tmp_path):
    encoder, model, _ = _create_encoder(name, tmp_path, None)
    padded = torch.zeros(len(waveforms), NUM_SAMPLES, 1)
    for index, waveform in enumerate(waveforms):
        padded[index, : len(waveform), 0] = torch.from_numpy(waveform)
    output = encoder(padded)[ENCODER_OUTPUT]
    assert output.shape[1:] == encoder.output_shape

    if name == "whisper":
        features = WhisperFeatureExtractor()(waveforms, sampling_rate=16_000, return_tensors="pt").input_features
        expected = model.encoder(features).last_hidden_state[:, : output.shape[1]]
    else:
        has_mask = name == "wav2vec2_layer_norm"
        extractor = Wav2Vec2FeatureExtractor(return_attention_mask=has_mask)
        # In a batch, the extractor would normalize the padding too if the model does not have a mask.
        features = [extractor(waveform, sampling_rate=16_000) for waveform in waveforms]
        features = extractor.pad(
            {name: [waveform_features[name][0] for waveform_features in features] for name in features[0]},
            return_tensors="pt",
        )
        expected = model(**features).last_hidden_state
    torch.testing.assert_close(output, expected, atol=2e-3, rtol=1e-3)


@pytest.mark.parametrize("reduce_output", ["mean", "last", "cls_pooled"])
@pytest.mark.parametrize("name", ENCODERS)
def test_reduction_ignores_padding(name, reduce_output, waveforms, tmp_path):
    encoder, _, _ = _create_encoder(name, tmp_path, None)
    inputs = torch.zeros(1, NUM_SAMPLES, 1)
    inputs[0, :9_000, 0] = torch.from_numpy(waveforms[1])
    # 9000 samples are 27 vectors of the convolutions, or 29 of Whisper.
    vectors = encoder(inputs)[ENCODER_OUTPUT][0, : 29 if name == "whisper" else 27]
    encoder._reduce_output = reduce_output
    output = encoder(inputs)[ENCODER_OUTPUT]
    expected = {"mean": vectors.mean(dim=0), "last": vectors[-1], "cls_pooled": vectors[0]}[reduce_output]
    torch.testing.assert_close(output[0], expected)
    assert output.shape[1:] == encoder.output_shape


@pytest.mark.parametrize("name", ENCODERS)
def test_rebuild_from_checkpoint_does_not_need_pretrained_model(name, waveforms, tmp_path):
    encoder, _, config = _create_encoder(name, tmp_path, "mean")
    config.architecture = encoder.architecture
    config.saved_weights_in_checkpoint = True
    (tmp_path / "pretrained").rename(tmp_path / "moved")
    restored_encoder = type(encoder)(encoder_config=config, **_get_parameters(config)).eval()
    restored_encoder.load_state_dict(encoder.state_dict())
    inputs = torch.from_numpy(waveforms[0])[None]
    torch.testing.assert_close(restored_encoder(inputs), encoder(inputs))


@pytest.mark.parametrize("name", ENCODERS)
def test_training_with_silence_and_short_audio(name, tmp_path):
    encoder, _, _ = _create_encoder(name, tmp_path, "mean")
    inputs = torch.randn(2, NUM_SAMPLES)
    inputs[0] = 0
    inputs[1, 1_000:] = 0
    output = encoder.train()(inputs)[ENCODER_OUTPUT]
    output.sum().backward()
    assert torch.isfinite(output).all()
    assert all(torch.isfinite(p.grad).all() for p in encoder.parameters() if p.grad is not None)


@pytest.mark.parametrize("amplitude", [0.0, 1e-4])
def test_whisper_reads_quiet_audio_with_half_precision(amplitude, tmp_path):
    encoder, _, _ = _create_encoder("whisper", tmp_path, "mean")
    waveforms = amplitude * torch.randn(1, NUM_SAMPLES, 1)
    with torch.autocast("cpu", dtype=torch.float16):
        output = encoder(waveforms)[ENCODER_OUTPUT]
    torch.testing.assert_close(output.float(), encoder(waveforms)[ENCODER_OUTPUT], atol=2e-2, rtol=2e-2)
