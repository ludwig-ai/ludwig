import copy
import os
from unittest.mock import patch

import pytest

# Skip these tests if Ray is not installed
ray = pytest.importorskip("ray")

from ray.train.torch import TorchConfig  # noqa

from ludwig.backend import _has_ray, initialize_backend  # noqa
from ludwig.backend.ray import get_trainer_kwargs, init_ray_local, initialize_ray  # noqa
from ludwig.constants import AUTO, EXECUTOR, MAX_CONCURRENT_TRIALS, RAY  # noqa

# Mark the entire module as distributed
pytestmark = [pytest.mark.distributed, pytest.mark.distributed_d]


@pytest.mark.parametrize(
    "trainer_config,cluster_resources,num_nodes,expected_kwargs",
    [
        # Prioritize using the GPU when available over multi-node
        pytest.param(
            {},
            {"CPU": 4, "GPU": 1},
            2,
            dict(
                backend=TorchConfig(),
                num_workers=1,
                use_gpu=True,
                resources_per_worker={
                    "CPU": 0,
                    "GPU": 1,
                },
            ),
            id="accelerate",
            marks=pytest.mark.distributed,
        ),
    ],
)
def test_get_trainer_kwargs(trainer_config, cluster_resources, num_nodes, expected_kwargs):
    with patch("ludwig.backend.ray.ray.cluster_resources", return_value=cluster_resources):
        with patch("ludwig.backend.ray._num_nodes", return_value=num_nodes):
            trainer_config_copy = copy.deepcopy(trainer_config)
            actual_kwargs = get_trainer_kwargs(**trainer_config_copy)

            # Function should not modify the original input
            assert trainer_config_copy == trainer_config

            actual_backend = actual_kwargs.pop("backend")
            expected_backend = expected_kwargs.pop("backend")

            assert type(actual_backend) is type(expected_backend)
            assert actual_kwargs == expected_kwargs


@pytest.mark.distributed
@pytest.mark.parametrize(
    "hyperopt_config_old, hyperopt_config_expected",
    [
        (  # If max_concurrent_trials is none, it should not be set in the updated config
            {
                "parameters": {"trainer.learning_rate": {"space": "choice", "values": [0.001, 0.01, 0.1]}},
                "executor": {"num_samples": 4, "cpu_resources_per_trial": 1, "max_concurrent_trials": None},
            },
            {
                "parameters": {"trainer.learning_rate": {"space": "choice", "values": [0.001, 0.01, 0.1]}},
                "executor": {"num_samples": 4, "cpu_resources_per_trial": 1, "max_concurrent_trials": None},
            },
        ),
        (  # If max_concurrent_trials is auto, set to cpus // cpus_per_trial
            {
                "parameters": {"trainer.learning_rate": {"space": "choice", "values": [0.001, 0.01, 0.1]}},
                "executor": {"num_samples": 4, "cpu_resources_per_trial": 1, "max_concurrent_trials": "auto"},
            },
            {
                "parameters": {"trainer.learning_rate": {"space": "choice", "values": [0.001, 0.01, 0.1]}},
                "executor": {"num_samples": 4, "cpu_resources_per_trial": 1, "max_concurrent_trials": 4},
            },
        ),
        (  # Even though num_samples is set to 4, this will actually result in 9 trials.
            # With 4 CPUs and 1 CPU/trial, max_concurrent_trials = 4
            {
                "parameters": {
                    "trainer.learning_rate": {"space": "grid_search", "values": [0.001, 0.01, 0.1]},
                    "combiner.num_fc_layers": {"space": "grid_search", "values": [1, 2, 3]},
                },
                "executor": {"num_samples": 4, "cpu_resources_per_trial": 1, "max_concurrent_trials": "auto"},
            },
            {
                "parameters": {
                    "trainer.learning_rate": {"space": "grid_search", "values": [0.001, 0.01, 0.1]},
                    "combiner.num_fc_layers": {"space": "grid_search", "values": [1, 2, 3]},
                },
                "executor": {"num_samples": 4, "cpu_resources_per_trial": 1, "max_concurrent_trials": 4},
            },
        ),
        (  # Ensure user config value (1) is respected if it is passed in
            {
                "parameters": {"trainer.learning_rate": {"space": "choice", "values": [0.001, 0.01, 0.1]}},
                "executor": {"num_samples": 4, "cpu_resources_per_trial": 1, "max_concurrent_trials": 1},
            },
            {
                "parameters": {"trainer.learning_rate": {"space": "choice", "values": [0.001, 0.01, 0.1]}},
                "executor": {"num_samples": 4, "cpu_resources_per_trial": 1, "max_concurrent_trials": 1},
            },
        ),
    ],
    ids=["none", "auto", "auto_with_large_num_trials", "1"],
)
def test_set_max_concurrent_trials(hyperopt_config_old, hyperopt_config_expected, ray_cluster_4cpu):
    backend = initialize_backend(RAY)
    if hyperopt_config_old[EXECUTOR].get(MAX_CONCURRENT_TRIALS) == AUTO:
        hyperopt_config_old[EXECUTOR][MAX_CONCURRENT_TRIALS] = backend.max_concurrent_trials(hyperopt_config_old)
    assert hyperopt_config_old == hyperopt_config_expected


@pytest.mark.parametrize("user_setting, expected", [(None, "false"), ("true", "true")])
def test_local_ray_does_not_export_its_metrics(user_setting, expected, monkeypatch):
    """The thread that exports them can crash the process when it exits."""
    # Setting it first makes monkeypatch restore the variable that `init_ray_local` changes.
    monkeypatch.setenv("RAY_enable_open_telemetry", user_setting or "")
    if user_setting is None:
        monkeypatch.delenv("RAY_enable_open_telemetry")

    with patch("ludwig.backend.ray.ray.init") as ray_init:
        init_ray_local()

    ray_init.assert_called_once()
    assert os.environ["RAY_enable_open_telemetry"] == expected  # noqa: SIM112 - the case matters to Ray


@pytest.mark.parametrize("connect", ["initialize_ray", "_has_ray"])
def test_joining_a_ray_cluster_does_not_export_its_metrics(connect, monkeypatch):
    monkeypatch.setenv("RAY_enable_open_telemetry", "")
    monkeypatch.delenv("RAY_enable_open_telemetry")
    monkeypatch.delenv("PYTEST_CURRENT_TEST")  # `_has_ray` does nothing in tests
    settings = []

    def record_setting(*args, **kwargs):
        settings.append((args, os.environ.get("RAY_enable_open_telemetry")))  # noqa: SIM112

    with patch("ray.init", record_setting), patch("ray.is_initialized", return_value=False):
        (initialize_ray if connect == "initialize_ray" else _has_ray)()

    assert settings == [(("auto",), "false")]


def test_evaluation_shards_keep_every_row(ray_cluster_2cpu):
    """Workers that train together need equal shards, but the metrics of a trained model have to cover every row."""
    from concurrent.futures import ThreadPoolExecutor

    from ludwig.backend.ray import _EvaluationDataConfig

    datasets = {name: ray.data.range(7) for name in ("train", "val", "eval")}
    shards = _EvaluationDataConfig().configure(datasets, world_size=3, worker_handles=None, worker_node_ids=None)

    def count_rows(shard) -> int:
        return sum(len(batch["id"]) for batch in shard.iter_batches())

    # The shards of a dataset are read at the same time, as the workers do.
    with ThreadPoolExecutor(max_workers=3) as executor:
        rows = {name: list(executor.map(count_rows, [shard[name] for shard in shards])) for name in datasets}

    assert rows["train"] == rows["val"] == [2, 2, 2]
    assert sum(rows["eval"]) == 7
