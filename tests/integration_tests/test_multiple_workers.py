"""Trains a model with two processes on the CPU.

With a single worker, the model is not wrapped for distributed training, so other tests cannot find calls that the
wrapper does not support.
"""

import os
import socket
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.multiprocessing

from ludwig.api import LudwigModel
from ludwig.distributed import init_dist_strategy
from ludwig.features.feature_registries import update_config_with_metadata
from ludwig.trainers.trainer import Trainer

pytestmark = pytest.mark.integration_tests_i

NUM_WORKERS = 2


def train_worker(rank: int, port: int, model_soup: str, directory: str) -> None:
    os.environ.update(
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE=str(NUM_WORKERS),
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        ACCELERATE_USE_CPU="true",
    )
    torch.set_num_threads(1)
    strategy = init_dist_strategy("ddp")
    assert strategy.size() == NUM_WORKERS

    random = np.random.default_rng(0)
    x = random.normal(size=200)
    dataset = pd.DataFrame({"x": x, "z": x**2, "label": x + random.normal(size=200) > 0})
    config = {
        "input_features": [{"name": name, "type": "number", "encoder": {"type": "dense"}} for name in ("x", "z")],
        "output_features": [{"name": "label", "type": "binary"}],
        "trainer": {
            "epochs": 3,
            "batch_size": 16,
            "eval_steps": 10,
            "contrastive_pretrain_epochs": 1,
            "model_soup": model_soup,
        },
    }
    ludwig_model = LudwigModel(config, backend="local")
    data = ludwig_model.preprocess(dataset, skip_save_processed_input=True)
    update_config_with_metadata(ludwig_model.config_obj, data.training_set_metadata)
    model = LudwigModel.create_model(ludwig_model.config_obj)
    trainer = Trainer(config=ludwig_model.config_obj.trainer, model=model, distributed=strategy, device="cpu")

    trainer._align_encoders(data.training_set)
    aligned_weights = torch.cat([p.detach().flatten() for p in model.input_features.parameters()])
    _, _, validation_metrics, _ = trainer.train(
        data.training_set, validation_set=data.validation_set, save_path=os.path.join(directory, "model")
    )
    losses = [metric[-1] for metric in validation_metrics["label"]["loss"]]
    torch.save({"aligned_weights": aligned_weights, "losses": losses}, os.path.join(directory, f"{rank}.pt"))


@pytest.mark.parametrize("model_soup", ["uniform", "greedy"])
def test_training_with_multiple_workers(tmp_path: Path, model_soup: str) -> None:
    with socket.socket() as free_socket:
        free_socket.bind(("127.0.0.1", 0))
        port = free_socket.getsockname()[1]
    torch.multiprocessing.spawn(train_worker, args=(port, model_soup, str(tmp_path)), nprocs=NUM_WORKERS)

    first, second = (torch.load(tmp_path / f"{rank}.pt", weights_only=False) for rank in range(NUM_WORKERS))
    assert torch.equal(first["aligned_weights"], second["aligned_weights"])
    assert len(first["losses"]) == 3
    assert first["losses"] == second["losses"]
