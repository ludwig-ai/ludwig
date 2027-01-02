import importlib
from pathlib import Path

import pytest
import yaml

from ludwig.schema.model_config import ModelConfig

EXAMPLES = Path(__file__).parents[3] / "examples" / "alignment"


@pytest.mark.parametrize("config_path", sorted(EXAMPLES.glob("config_*.yaml")), ids=lambda path: path.stem)
def test_alignment_example_configs_only_use_known_trainer_parameters(config_path):
    """Unknown parameters are dropped with a warning, so a misspelled one would silently have no effect."""
    config = yaml.safe_load(config_path.read_text())
    config["base_model"] = "facebook/opt-350m"  # the examples' model is gated

    trainer = ModelConfig.from_dict(config).trainer.to_dict()

    assert {key: trainer.get(key) for key in config["trainer"]} == config["trainer"]


@pytest.mark.parametrize(
    "completion, reference, expected",
    [
        ("He has 8 left.", "8", 1.0),
        ("The answer is 8.", "8", 1.0),
        ("8. That's my answer.", "8", 1.0),
        ("The sale price is $40.00.", "40", 1.0),
        ("The factory makes 1,250 units.", "1250", 1.0),
        ("The factory makes 1,250 units.", "1,250", 1.0),
        ("3/8 of the pool is left to fill, so the answer is 3/8.", "3/8", 1.0),
        ("3 / 8 of the pool is left to fill, so the answer is 3 / 8.", "3/8", 1.0),
        ("15 - 7 = 8", "8", 1.0),
        ("24 / 3 = 8", "8", 1.0),
        ("The temperature drops to -8 degrees.", "-8", 1.0),
        ("The answer is -8.", "8", 0.0),
        ("The answer is 3/8.", "8", 0.0),
        ("The answer is 8/3.", "8", 0.0),
        ("The answer is 3 / 8.", "8", 0.0),
        ("The answer is 8 / 3.", "8", 0.0),
        ("The answer is 8.5.", "8", 0.0),
        ("The answer is 8.05.", "8", 0.0),
        ("The answer is 0.8.", "8", 0.0),
        ("The answer is 80.", "8", 0.0),
        ("The answer is 18.", "8", 0.0),
        ("The answer is 1,008.", "8", 0.0),
        ("The factory makes 1,250 units.", "250", 0.0),
        ("1. Add them.\n2. The answer is 9.", "2", 0.0),
        ("**Step 2.** The answer is 9.", "2", 0.0),
        ("**Step 2.**\nThe answer is 9.", "2", 0.0),
        ("Step 2: add them.\nThe answer is 9.", "2", 0.0),
        ("1) Add them.\n2) The answer is 9.", "2", 0.0),
        ("1. Add them.\n2. Double it.\n8. That's my answer.", "8", 1.0),
    ],
)
def test_grpo_example_reward_only_accepts_the_reference_number(completion, reference, expected, monkeypatch):
    monkeypatch.syspath_prepend(EXAMPLES)  # like `PYTHONPATH=. ludwig train`, as the README runs it

    assert importlib.import_module("train_grpo").reward_fn("question", completion, reference) == expected
