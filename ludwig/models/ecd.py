import logging
import os
from collections.abc import Iterable

import numpy as np
import torch
from torch.nn.modules.dropout import _DropoutNd

from ludwig.accounting.used_tokens import get_used_tokens_for_ecd
from ludwig.combiners.combiners import create_combiner
from ludwig.constants import (
    DROPOUT_SAMPLES,
    ENCODER_OUTPUT,
    IMAGE,
    LOGITS,
    MODEL_ECD,
    MODEL_LLM,
    SPATIAL_FEATURES,
    USED_TOKENS,
)
from ludwig.globals import MODEL_WEIGHTS_FILE_NAME, MODEL_WEIGHTS_SAFETENSORS_FILE_NAME
from ludwig.models.base import BaseModel
from ludwig.schema.model_types.ecd import ECDModelConfig
from ludwig.utils import output_feature_utils
from ludwig.utils.augmentation_utils import AugmentationPipelines
from ludwig.utils.data_utils import clear_data_cache
from ludwig.utils.fs_utils import open_file
from ludwig.utils.state_dict_backward_compatibility import update_state_dict
from ludwig.utils.torch_utils import fixed_random_seed, get_torch_device

logger = logging.getLogger(__name__)


class ECD(BaseModel):
    @staticmethod
    def type() -> str:
        return MODEL_ECD

    def __init__(
        self,
        config_obj: ECDModelConfig,
        random_seed=None,
        **_kwargs,
    ):
        self.config_obj = config_obj
        self._random_seed = random_seed

        super().__init__(random_seed=self._random_seed)

        # ================ Inputs ================
        try:
            self.input_features.update(self.build_inputs(input_feature_configs=self.config_obj.input_features))
        except KeyError as e:
            raise KeyError(
                f"An input feature has a name that conflicts with a class attribute of torch's ModuleDict: {e}"
            ) from e

        # ================ Combiner ================
        logger.debug(f"Combiner {self.config_obj.combiner.type}")
        self.combiner = create_combiner(self.config_obj.combiner, input_features=self.input_features)

        # ================ Outputs ================
        self.output_features.update(
            self.build_outputs(output_feature_configs=self.config_obj.output_features, combiner=self.combiner)
        )

        # Spatial maps bypass vector reductions and remain separate from U-Net skip connections.
        spatial_sources = {
            name: feature.output_shape[0]
            for name, feature in self.input_features.items()
            if feature.type() == IMAGE and getattr(feature.encoder_obj, "reduce_output", "default") is None
        }
        for feature in self.output_features.values():
            decoder = getattr(feature, "decoder_obj", None)
            if hasattr(decoder, "configure_spatial_input"):
                decoder.configure_spatial_input(spatial_sources)
                feature.spatial_input = decoder.spatial_input

        # ================ Loss Balancing ================
        loss_balancing = getattr(config_obj.trainer, "loss_balancing", "none")
        if loss_balancing and loss_balancing != "none":
            from ludwig.modules.loss_balancing import create_loss_balancer

            output_feature_names = [f.name for f in config_obj.output_features]
            alpha = getattr(config_obj.trainer, "loss_balancing_alpha", 1.5)
            lr = getattr(config_obj.trainer, "loss_balancing_lr", 0.01)
            preference_vector = getattr(config_obj.trainer, "loss_balancing_preference_vector", None)
            tchebycheff_weight = getattr(config_obj.trainer, "loss_balancing_tchebycheff_weight", 0.5)
            self.loss_balancer = create_loss_balancer(
                loss_balancing,
                output_feature_names,
                alpha=alpha,
                lr=lr,
                preference_vector=preference_vector,
                tchebycheff_weight=tchebycheff_weight,
            )
        else:
            self.loss_balancer = None

        # ================ Modality Dropout ================
        modality_dropout_prob = getattr(config_obj.trainer, "modality_dropout", 0.0)
        if modality_dropout_prob > 0:
            from ludwig.modules.modality_dropout import ModalityDropout

            feature_shapes = {name: feat.output_shape for name, feat in self.input_features.items()}
            self.modality_dropout = ModalityDropout(feature_shapes, modality_dropout_prob)
        else:
            self.modality_dropout = None

        # ================ Monte Carlo Dropout ================
        self._mc_dropout_samples = {
            name: feature.mc_dropout_samples
            for name, feature in self.output_features.items()
            if feature.mc_dropout_samples > 0
        }
        if self._mc_dropout_samples and not any(layer.p > 0 for layer in self._get_dropout_layers()):
            logger.warning(
                f"`mc_dropout_samples` is set for {sorted(self._mc_dropout_samples)}, but neither the combiner nor the "
                "output features have dropout, so the uncertainty of all predictions will be 0. Set `dropout` or "
                "`fc_dropout` in the decoder, or `dropout` in the combiner."
            )

        # After constructing all layers, clear the cache to free up memory
        clear_data_cache()

    def prepare_for_training(self):
        # 1/10/23: For parity with how the LLM model type sets up adapters and quantization, LLM encoders should call
        # `prepare_for_training` at training time rather than at initialization. This loop searches for input features
        # using the LLM encoder and calls `prepare_for_training` on those encoders only. No other changes should be
        # made to the ECD model itself or any other encoders.
        for feature in self.config_obj.input_features:
            encoder_type = feature.encoder.type
            if encoder_type == MODEL_LLM:
                feature_name = feature.name
                encoder = self.input_features.get(feature_name)
                encoder.prepare_for_training()

    def encode(
        self,
        inputs: (
            dict[str, torch.Tensor] | dict[str, np.ndarray] | tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]
        ),
    ):
        # Convert inputs to tensors.
        for input_feature_name, input_values in inputs.items():
            if not isinstance(input_values, torch.Tensor):
                inputs[input_feature_name] = torch.from_numpy(input_values)
            else:
                inputs[input_feature_name] = input_values

        encoder_outputs = {}
        for input_feature_name, input_values in inputs.items():
            encoder = self.input_features.get(input_feature_name)
            encoder_output = encoder(input_values)
            encoder_outputs[input_feature_name] = encoder_output

        return encoder_outputs

    def combine(self, encoder_outputs):
        combined = self.combiner(encoder_outputs)
        for name, encoded in encoder_outputs.items():
            if SPATIAL_FEATURES in encoded:
                combined[f"{SPATIAL_FEATURES}:{name}"] = encoded[SPATIAL_FEATURES]
        return combined

    def decode(self, combiner_outputs, targets, mask):
        # Invoke output features.
        output_logits = {}
        output_last_hidden = {}
        for output_feature_name, output_feature in self.output_features.items():
            # Use the presence or absence of targets to signal training or prediction.
            target = targets[output_feature_name] if targets is not None else None
            decoder_outputs = output_feature(combiner_outputs, output_last_hidden, mask=mask, target=target)

            # Add decoder outputs to overall output dictionary.
            for decoder_output_name, tensor in decoder_outputs.items():
                output_feature_utils.set_output_feature_tensor(
                    output_logits, output_feature_name, decoder_output_name, tensor
                )

            # Save the hidden state of the output feature (for feature dependencies).
            output_last_hidden[output_feature_name] = decoder_outputs["last_hidden"]
        return output_logits

    def forward(
        self,
        inputs: (
            dict[str, torch.Tensor] | dict[str, np.ndarray] | tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]
        ),
        mask=None,
    ) -> dict[str, torch.Tensor]:
        """Forward pass of the model.

        Args:
            inputs: Inputs to the model. Can be a dictionary of input names to
                input tensors or a tuple of (inputs, targets) where inputs is
                a dictionary of input names to input tensors and targets is a
                dictionary of target names to target tensors.
            mask: A mask for the inputs.

        Returns:
            A dictionary of output {feature name}::{tensor_name} -> output tensor.
        """

        if isinstance(inputs, tuple):
            inputs, targets = inputs
            # Convert targets to tensors.
            for target_feature_name, target_value in targets.items():
                if not isinstance(target_value, torch.Tensor):
                    targets[target_feature_name] = torch.from_numpy(target_value)
                else:
                    targets[target_feature_name] = target_value
        else:
            targets = None

        if list(inputs.keys()) != list(self.input_features.keys()):
            raise ValueError(
                f"Input feature keys don't match model's expected features.\n"
                f"Expected: {list(self.input_features.keys())}\n"
                f"Got: {list(inputs.keys())}"
            )

        encoder_outputs = self.encode(inputs)
        if self.modality_dropout is not None:
            encoder_outputs = self.modality_dropout(encoder_outputs)
        combiner_outputs = self.combine(encoder_outputs)
        decoder_outputs = self.decode(combiner_outputs, targets, mask)

        # The samples are only for predictions. With gradients, the model is being explained or exported.
        if self._mc_dropout_samples and targets is None and not self.training and not torch.is_grad_enabled():
            self._add_dropout_samples(decoder_outputs, encoder_outputs, mask)

        # Compute the number of used tokens.
        decoder_outputs[USED_TOKENS] = get_used_tokens_for_ecd(inputs, targets)
        return decoder_outputs

    def _get_dropout_layers(self) -> list[_DropoutNd]:
        """Returns the dropout layers after the encoders, which are those that Monte Carlo dropout samples."""
        modules = [*self.combiner.modules(), *self.output_features.modules()]
        return [module for module in modules if isinstance(module, _DropoutNd)]

    def _add_dropout_samples(self, decoder_outputs: dict[str, torch.Tensor], encoder_outputs, mask) -> None:
        """Adds the logits of several passes with random dropout to the outputs, to estimate their uncertainty.

        The encoders run only once, because they can be large pretrained models. The random numbers are always the same,
        so that predictions are reproducible, and evaluating a model does not change how its training continues.
        """
        dropout_layers = self._get_dropout_layers()
        samples = {name: [] for name in self._mc_dropout_samples}
        device = next(iter(encoder_outputs.values()))[ENCODER_OUTPUT].device
        try:
            for layer in dropout_layers:
                layer.train()
            with fixed_random_seed(self._random_seed or 0, device):
                for index in range(max(self._mc_dropout_samples.values())):
                    outputs = self.decode(self.combine(encoder_outputs), None, mask)
                    for name, num_samples in self._mc_dropout_samples.items():
                        if index < num_samples:
                            samples[name].append(output_feature_utils.get_output_feature_tensor(outputs, name, LOGITS))
        finally:
            for layer in dropout_layers:
                layer.eval()
        for name, logits in samples.items():
            output_feature_utils.set_output_feature_tensor(
                decoder_outputs, name, DROPOUT_SAMPLES, torch.stack(logits, dim=1)
            )

    def unskip(self):
        for k in self.input_features:
            self.input_features.set(k, self.input_features.get(k).unskip())

    def save(self, save_path):
        """Saves the model to the given path using SafeTensors format.

        PyTorch RNN/GRU/LSTM layers pack weights into a contiguous flat buffer after flatten_parameters() is called
        during the forward pass on CUDA. Each individual weight (weight_ih_l0, etc.) becomes a view into that buffer.
        No single weight covers the entire storage, so safetensors _remove_duplicate_names fails with "None is
        covering the entire storage." We clone such partial-view tensors to give each weight independent storage.

        Tensors that cover their full storage — including genuinely tied weights like embedding↔projection tying in
        the sequence decoder — are left untouched so save_model() can record the tie relationship in metadata.
        """
        from safetensors.torch import save_model

        class _FlatWeightsCleaned(torch.nn.Module):
            """Thin wrapper that clones RNN flat-buffer views in state_dict() so save_model() can proceed."""

            def __init__(self, model):
                super().__init__()
                self._model = model

            def state_dict(self, *args, **kwargs):
                sd = self._model.state_dict(*args, **kwargs)
                return {k: v.clone() if v.untyped_storage().nbytes() > v.nbytes else v for k, v in sd.items()}

        weights_save_path = os.path.join(save_path, MODEL_WEIGHTS_SAFETENSORS_FILE_NAME)
        save_model(_FlatWeightsCleaned(self), weights_save_path)
        # Ensure the file is fully flushed to disk before any other process reads it. Windows can only do that for a
        # file that is open for writing.
        with open(weights_save_path, "r+b") as f:
            os.fsync(f.fileno())

    def load(self, save_path):
        """Loads the model from the given path.

        Tries SafeTensors first (using load_model to restore tied weights), falls back to legacy pickle.
        """
        safetensors_path = os.path.join(save_path, MODEL_WEIGHTS_SAFETENSORS_FILE_NAME)
        legacy_path = os.path.join(save_path, MODEL_WEIGHTS_FILE_NAME)
        device = str(torch.device(get_torch_device()))

        if os.path.exists(safetensors_path):
            from safetensors.torch import load_model

            self._check_loaded_keys(*load_model(self, safetensors_path, strict=False, device=device))
        elif os.path.exists(legacy_path):
            logger.info("Loading legacy pickle checkpoint (no SafeTensors file found)")
            with open_file(legacy_path, "rb") as f:
                state_dict = torch.load(f, map_location=device, weights_only=True)
                self._check_loaded_keys(*self.load_state_dict(update_state_dict(state_dict), strict=False))
        else:
            # Try open_file for remote paths (fsspec)
            try:
                with open_file(safetensors_path, "rb") as f:
                    from safetensors.torch import load as safetensors_load

                    # Remote path: load bytes, then load_state_dict (ties may not be restored)
                    state_dict = safetensors_load(f.read())
                    self._check_loaded_keys(*self.load_state_dict(update_state_dict(state_dict), strict=False))
            except FileNotFoundError:
                with open_file(legacy_path, "rb") as f:
                    state_dict = torch.load(f, map_location=device, weights_only=True)
                    self._check_loaded_keys(*self.load_state_dict(update_state_dict(state_dict), strict=False))

    @staticmethod
    def _check_loaded_keys(missing_keys: Iterable[str], unexpected_keys: Iterable[str]) -> None:
        """Raises an error if the saved weights do not fit the model, except for a calibration that was not saved."""
        missing_keys, unexpected_keys = set(missing_keys), set(unexpected_keys)
        calibration_keys = {key for key in missing_keys if "._calibration_module." in key}
        if calibration_keys:
            logger.warning(
                "The probabilities of this model are not calibrated, because versions of Ludwig before 0.18.4 did not "
                "save the calibration of models that were trained on a GPU. Train the model again to calibrate it."
            )
        if missing_keys - calibration_keys or unexpected_keys:
            raise RuntimeError(
                "The saved weights do not fit the model. "
                f"Missing: {sorted(missing_keys - calibration_keys)}. Unexpected: {sorted(unexpected_keys)}."
            )

    def get_args(self):
        """Returns init arguments for constructing this model."""
        return (
            self.config_obj.input_features.to_list(),
            self.config_obj.combiner.to_dict(),
            self.config_obj.output_features.to_list(),
            self._random_seed,
        )

    def get_augmentation_pipelines(self) -> AugmentationPipelines:
        """Returns the augmentation pipeline for this model."""
        # dictionary to hold any augmentation pipeline
        augmentation_pipelines = {}

        # loop through all input features and add their augmentation pipeline to the dictionary
        for input_feature in self.config_obj.input_features:
            # if augmentation was specified for this input feature, add AugmentationPipeline to dictionary
            if input_feature.has_augmentation():
                # use input feature proc_column as key because that is what is used in the Batcher
                augmentation_pipelines[input_feature.proc_column] = self.input_features.get(
                    input_feature.name
                ).get_augmentation_pipeline()

        return AugmentationPipelines(augmentation_pipelines)
