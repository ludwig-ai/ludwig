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
