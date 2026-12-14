from unittest import mock

import pytest

from ludwig.automl import automl


@pytest.mark.parametrize("option", ["suggested", "hyperopt", "use_reference_config"])
@pytest.mark.parametrize(
    "value, expected",
    [([], False), (["False"], False), (["false"], False), (["True"], True), (["true"], True), (None, True)],
)
def test_init_config_bool_options(option, value, expected):
    args = ["--dataset", "data.csv", "--target", "y"]
    if value is None:
        args.append(f"--{option}")
    elif value:
        args += [f"--{option}", *value]

    with mock.patch.object(automl, "init_config") as init_config:
        automl.cli_init_config(args)

    assert init_config.call_args.kwargs[option] is expected
