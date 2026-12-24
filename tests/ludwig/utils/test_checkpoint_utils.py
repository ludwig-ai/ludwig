import torch

from ludwig.distributed.base import LocalStrategy
from ludwig.utils.checkpoint_utils import CheckpointManager, MultiNodeCheckpoint


class QuantizedLinear(torch.nn.Linear):
    """Saves quantization metadata as the 4-bit layer (first two keys) and 8-bit layer of bitsandbytes do."""

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        super()._save_to_state_dict(destination, prefix, keep_vars)
        destination[f"{prefix}weight.quant_map"] = torch.zeros(16)
        destination[f"{prefix}weight.quant_state.bitsandbytes__nf4"] = torch.zeros(4)
        destination[f"{prefix}SCB"] = torch.zeros(2)
        destination[f"{prefix}weight_format"] = torch.tensor(0)


def _model() -> torch.nn.Module:
    model = torch.nn.ModuleDict({"base": QuantizedLinear(2, 2), "adapter": torch.nn.Linear(2, 2)})
    model["base"].requires_grad_(False)
    return model


def test_checkpoint_with_frozen_quantized_weights_can_be_loaded(tmp_path):
    """The metadata was saved without its weight, and training failed when it loaded the best checkpoint."""
    trained, resumed = _model(), _model()
    save_path = str(tmp_path / "latest.ckpt")

    checkpoint = MultiNodeCheckpoint(LocalStrategy(), trained)
    checkpoint.save(save_path, global_step=3)

    assert set(checkpoint.get_state_for_inference(save_path)) == {"adapter.weight", "adapter.bias"}
    assert MultiNodeCheckpoint(LocalStrategy(), resumed).load(save_path)
    assert torch.equal(resumed["adapter"].weight, trained["adapter"].weight)


def test_best_checkpoints_are_kept_for_model_soup(tmp_path):
    """They are the best of all evaluations, not only of those that improved the best model."""
    checkpoint = MultiNodeCheckpoint(LocalStrategy(), torch.nn.Linear(1, 1))
    manager = CheckpointManager(checkpoint, str(tmp_path), device=torch.device("cpu"), top_k=2)
    for step, loss in enumerate([0.5, 0.1, 0.3, 0.4]):
        manager.save_top_k(step, loss, is_minimize=True)
    assert [value for value, _ in manager.top_k_entries] == [0.1, 0.3]
    assert len(manager.get_top_k_state_dicts(torch.device("cpu"))) == 2
