import os

import torch

from ludwig.api import LudwigModel


def test_save_syncs_a_file_that_is_open_for_writing(tmp_path, monkeypatch):
    """Windows cannot sync a file that is open for reading, so saving a model used to fail there."""
    config = {
        "input_features": [{"name": "x", "type": "number"}],
        "output_features": [{"name": "y", "type": "number"}],
    }
    model = LudwigModel.create_model(config)
    loaded_model = LudwigModel.create_model(config, random_seed=1)
    fsync = os.fsync

    def fsync_like_windows(file_descriptor):
        os.write(file_descriptor, b"")  # fails if the file is open for reading
        fsync(file_descriptor)

    monkeypatch.setattr(os, "fsync", fsync_like_windows)
    model.save(str(tmp_path))
    loaded_model.load(str(tmp_path))

    weights, loaded_weights = model.state_dict(), loaded_model.state_dict()
    assert weights.keys() == loaded_weights.keys()
    assert all(torch.equal(weights[name], loaded_weights[name]) for name in weights)
