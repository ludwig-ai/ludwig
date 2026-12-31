"""Tests of the gradient clipping of the trainer."""

from types import SimpleNamespace

import pytest
import torch

from ludwig.schema.optimizers import GradientClippingConfig
from ludwig.trainers.trainer import Trainer


@pytest.mark.parametrize(
    "clipping, expected_gradient",
    [
        ({"clipglobalnorm": None}, [3.0, 4.0]),
        ({}, [0.3, 0.4]),  # the default is a global norm of 0.5
        ({"clipvalue": 0.35}, [0.3, 0.35]),
        ({"clipnorm": 0.25}, [0.15, 0.2]),
        ({"clipnorm": 0.25, "clipvalue": 0.18}, [0.15, 0.18]),
        ({"clipglobalnorm": None, "clipvalue": 3.5}, [3.0, 3.5]),
    ],
)
def test_kinds_of_clipping_combine(clipping, expected_gradient):
    layer = torch.nn.Linear(2, 1, bias=False)
    layer.weight.grad = torch.tensor([[3.0, 4.0]])
    trainer = SimpleNamespace(gradient_clipping_config=GradientClippingConfig(**clipping))

    Trainer.clip_grads(trainer, layer.parameters())

    assert layer.weight.grad[0].tolist() == pytest.approx(expected_gradient, rel=1e-4)
