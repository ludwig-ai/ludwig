from unittest.mock import patch

from ludwig.automl.automl import cli_init_config


def test_init_config_explicit_boolean_arguments():
    with patch("ludwig.automl.automl.init_config") as init_config:
        cli_init_config(["--suggested", "False", "--hyperopt", "0", "--use_reference_config", "True"])

    options = init_config.call_args.kwargs
    assert options["suggested"] is False
    assert options["hyperopt"] is False
    assert options["use_reference_config"] is True
