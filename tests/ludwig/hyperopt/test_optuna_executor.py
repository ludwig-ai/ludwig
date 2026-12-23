"""Tests for native Optuna executor."""

import logging
import signal
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import optuna
import pandas as pd
import pytest

from ludwig.api import LudwigModel
from ludwig.callbacks import Callback
from ludwig.hyperopt.optuna_executor import (
    _create_pruner,
    _create_sampler,
    _PruningCallback,
    _suggest_params,
    OptunaExecutor,
)
from ludwig.hyperopt.run import hyperopt
from ludwig.hyperopt.utils import substitute_parameters
from ludwig.schema.model_config import ModelConfig
from ludwig.utils.metric_utils import TrainerMetric


class TestOptunaExecutorInit:
    def test_constructor_matches_registry_interface(self):
        """OptunaExecutor must accept the same args as the executor registry passes."""
        executor = OptunaExecutor(
            parameters={"trainer.learning_rate": {"space": "loguniform", "lower": 1e-5, "upper": 1e-1}},
            output_feature="label",
            metric="accuracy",
            goal="maximize",
            split="validation",
            num_samples=5,
            sampler="tpe",
        )
        assert executor.output_feature == "label"
        assert executor.metric == "accuracy"
        assert executor.goal == "maximize"
        assert executor.num_samples == 5

    def test_registered_in_executor_registry(self):
        """OptunaExecutor must be available via executor_registry['optuna']."""
        from ludwig.hyperopt.execution import executor_registry

        assert "optuna" in executor_registry
        cls = executor_registry["optuna"]
        assert cls is OptunaExecutor

    def test_invalid_sampler_raises(self):
        with pytest.raises(ValueError, match="Unknown sampler"):
            _create_sampler("invalid")


class TestSuggestParams:
    def test_uniform(self):
        study = optuna.create_study()
        trial = study.ask()
        params = _suggest_params(trial, {"x": {"space": "uniform", "lower": 0.0, "upper": 1.0}})
        assert 0.0 <= params["x"] <= 1.0

    def test_loguniform(self):
        study = optuna.create_study()
        trial = study.ask()
        params = _suggest_params(trial, {"lr": {"space": "loguniform", "lower": 1e-5, "upper": 1e-1}})
        assert 1e-5 <= params["lr"] <= 1e-1

    def test_int(self):
        study = optuna.create_study()
        trial = study.ask()
        params = _suggest_params(trial, {"n": {"space": "int", "lower": 1, "upper": 10}})
        assert isinstance(params["n"], int)
        assert 1 <= params["n"] <= 10

    @pytest.mark.parametrize(
        "space,allowed",
        [
            ({"space": "quniform", "lower": 0, "upper": 1, "q": 0.25}, {0, 0.25, 0.5, 0.75, 1}),
            ({"space": "qrandint", "lower": 0, "upper": 8, "q": 4}, {0, 4, 8}),
            ({"space": "lograndint", "lower": 1, "upper": 3}, {1, 2, 3}),
        ],
    )
    def test_quantized_and_log_integer_spaces(self, space, allowed):
        study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
        assert {_suggest_params(study.ask(), {"x": space})["x"] for _ in range(30)} <= allowed

    def test_categorical(self):
        study = optuna.create_study()
        trial = study.ask()
        params = _suggest_params(trial, {"opt": {"space": "choice", "categories": ["adam", "sgd"]}})
        assert params["opt"] in ["adam", "sgd"]

    def test_grid_search(self):
        study = optuna.create_study()
        trial = study.ask()
        params = _suggest_params(trial, {"bs": {"space": "grid_search", "values": [32, 64, 128]}})
        assert params["bs"] in [32, 64, 128]

    def test_invalid_space_raises(self):
        study = optuna.create_study()
        trial = study.ask()
        with pytest.raises(ValueError, match="Unknown search space"):
            _suggest_params(trial, {"x": {"space": "unknown", "lower": 0, "upper": 1}})

    def test_multiple_params(self):
        study = optuna.create_study()
        trial = study.ask()
        params = _suggest_params(
            trial,
            {
                "lr": {"space": "loguniform", "lower": 1e-5, "upper": 1e-1},
                "bs": {"space": "int", "lower": 16, "upper": 256},
                "opt": {"space": "choice", "categories": ["adam", "sgd"]},
            },
        )
        assert "lr" in params
        assert "bs" in params
        assert "opt" in params


class TestPruners:
    @pytest.mark.parametrize("pruner_type", ["median", "hyperband", "sha"])
    def test_create_pruner(self, pruner_type):
        assert isinstance(_create_pruner(pruner_type), optuna.pruners.BasePruner)

    @pytest.mark.parametrize("pruner_type", [None, "nop"])
    def test_no_pruner(self, pruner_type):
        assert _create_pruner(pruner_type) is None


class TestSamplers:
    @pytest.mark.parametrize("sampler_type", ["auto", "tpe", "random", "cmaes"])
    def test_create_sampler(self, sampler_type):
        sampler = _create_sampler(sampler_type)
        assert sampler is not None


class RecordingCallback(Callback):
    """Accepts the outcome through ``**kwargs``, like the base class."""

    def __init__(self):
        self.trial_ends = []

    def on_hyperopt_trial_end(self, parameters, **kwargs):
        self.trial_ends.append((parameters, kwargs))


class ParametersOnlyCallback(Callback):
    """Written before the outcome was passed: does not accept any keyword argument."""

    def __init__(self):
        self.trial_ends = []

    def on_hyperopt_trial_end(self, parameters):
        self.trial_ends.append(parameters)


class ScoreOnlyCallback(Callback):
    def __init__(self):
        self.scores = []

    def on_hyperopt_trial_end(self, parameters, metric_score=None):
        self.scores.append(metric_score)


class FakeLudwigModel:
    """Stands in for LudwigModel: the score of a trial is its sampled ``x``, and ``outcome`` can override it."""

    outcome = staticmethod(lambda x: x)
    random_seeds: list[int] = []

    def __init__(self, config, **kwargs):
        self.x = config["trainer"]["x"]

    def train(self, random_seed, **kwargs):
        self.random_seeds.append(random_seed)
        dataset = SimpleNamespace(training_set="train", validation_set="validation", test_set="test")
        return SimpleNamespace(train_stats={}, preprocessed_data=dataset)

    def evaluate(self, **kwargs):
        return {"label": {"accuracy": type(self).outcome(self.x)}}, None, None


def _raise_out_of_memory(x):
    raise RuntimeError("out of memory")


class TestExecute:
    def _execute(self, monkeypatch, tmp_path, outcome, callbacks, num_samples=3):
        monkeypatch.setattr(FakeLudwigModel, "outcome", staticmethod(outcome))
        monkeypatch.setattr("ludwig.hyperopt.optuna_executor.LudwigModel", FakeLudwigModel)
        executor = OptunaExecutor(
            parameters={"trainer.x": {"space": "uniform", "lower": 0.0, "upper": 1.0}},
            output_feature="label",
            metric="accuracy",
            goal="maximize",
            split="validation",
            num_samples=num_samples,
            sampler="random",
        )
        config = {"input_features": [{"name": "a"}], "output_features": [{"name": "label"}], "trainer": {}}
        return executor.execute(config, output_directory=str(tmp_path), callbacks=callbacks)

    def test_trials_train_with_the_sampled_parameters(self, monkeypatch, tmp_path):
        """The executor used to discard the config with the sampled parameters, so every trial trained the same one."""
        results = self._execute(monkeypatch, tmp_path, lambda x: x, callbacks=None)

        assert len({trial.metric_score for trial in results.ordered_trials}) == 3
        for trial in results.ordered_trials:
            assert trial.metric_score == trial.parameters["trainer.x"]

    def test_trials_share_the_seed_that_draws_the_split(self, monkeypatch, tmp_path):
        monkeypatch.setattr(FakeLudwigModel, "random_seeds", [])
        self._execute(monkeypatch, tmp_path, lambda x: x, callbacks=None)
        assert len(FakeLudwigModel.random_seeds) == 3
        assert len(set(FakeLudwigModel.random_seeds)) == 1

    def test_passes_metric_score_to_callbacks(self, monkeypatch, tmp_path):
        callback, score_only_callback = RecordingCallback(), ScoreOnlyCallback()

        results = self._execute(monkeypatch, tmp_path, lambda x: x, [callback, score_only_callback])

        assert len(callback.trial_ends) == 3
        for parameters, outcome in callback.trial_ends:
            assert outcome == {
                "metric_name": "label/accuracy",
                "metric_score": parameters["trainer.x"],
                "error": None,
            }
        assert sorted(score_only_callback.scores, reverse=True) == [t.metric_score for t in results.ordered_trials]

    def test_callback_without_outcome_arguments_still_works(self, monkeypatch, tmp_path):
        callback = ParametersOnlyCallback()

        results = self._execute(monkeypatch, tmp_path, lambda x: x, [callback])

        assert len(results.ordered_trials) == 3
        assert len(callback.trial_ends) == 3

    def test_all_trials_failing_returns_no_trials_and_reports_errors(self, monkeypatch, tmp_path, caplog):
        callback, parameters_only_callback = RecordingCallback(), ParametersOnlyCallback()

        with caplog.at_level(logging.ERROR, logger="ludwig.hyperopt.optuna_executor"):
            results = self._execute(
                monkeypatch, tmp_path, _raise_out_of_memory, [callback, parameters_only_callback], num_samples=2
            )

        assert results.ordered_trials == []
        assert "none of the 2 trials succeeded" in caplog.text
        assert len(parameters_only_callback.trial_ends) == 2
        for _, outcome in callback.trial_ends:
            assert outcome["metric_score"] is None
            assert isinstance(outcome["error"], RuntimeError)

    def test_failed_trials_do_not_hide_the_successful_ones(self, monkeypatch, tmp_path):
        scores = iter([0.2, float("nan"), 0.7])
        callback = RecordingCallback()

        results = self._execute(monkeypatch, tmp_path, lambda x: next(scores), [callback])

        assert [trial.metric_score for trial in results.ordered_trials] == [0.7, 0.2]
        assert results.experiment_analysis.best_value == 0.7
        assert "NaN" in str(callback.trial_ends[1][1]["error"])

    def test_error_raised_by_callback_is_not_reported_as_a_failed_trial(self, monkeypatch, tmp_path):
        """The callback used to be called a second time, and the trial discarded, when it raised."""
        calls = []

        class RaisingCallback(Callback):
            def on_hyperopt_trial_end(self, parameters, **kwargs):
                calls.append(kwargs["metric_score"])
                raise OSError("disk full")

        with pytest.raises(OSError, match="disk full"):
            self._execute(monkeypatch, tmp_path, lambda x: x, [RaisingCallback()])
        assert len(calls) == 1


class TestThroughConfig:
    """Searches started from a config, as users start them."""

    @pytest.fixture
    def dataset(self):
        x = np.random.default_rng(0).uniform(size=200)
        return pd.DataFrame({"x": x, "y": 2 * x + 1})

    def _search(self, dataset, tmp_path, epochs=1, objective=None, **executor):
        config = {
            "input_features": [{"name": "x", "type": "number"}],
            "output_features": [{"name": "y", "type": "number"}],
            "trainer": {"epochs": epochs, "batch_size": 32},
            "hyperopt": {
                **(objective or {}),
                "executor": {"type": "optuna", "num_samples": 2, **executor},
                "parameters": {
                    # YAML reads 1e-4 as a string
                    "trainer.learning_rate": {"space": "loguniform", "lower": "1e-4", "upper": 0.1},
                    "combiner.output_size": {"space": "choice", "categories": [4, 8]},
                },
            },
        }
        return hyperopt(config, dataset=dataset, output_directory=str(tmp_path), skip_save_model=True)

    def test_uses_the_optuna_executor(self, dataset, tmp_path):
        """``type: optuna`` used to be replaced with ``ray`` when the config was loaded."""
        results = self._search(dataset, tmp_path)

        assert isinstance(results.experiment_analysis, optuna.Study)
        assert len(results.ordered_trials) == 2

    @pytest.mark.parametrize("split", ["train", "validation", "test"])
    def test_every_split_of_the_schema_can_be_searched(self, dataset, tmp_path, split, monkeypatch):
        """``split: train`` used to be refused after the schema had accepted it."""
        evaluated = []
        evaluate = LudwigModel.evaluate

        def record_size(self, dataset, **kwargs):
            evaluated.append(dataset.size)
            return evaluate(self, dataset=dataset, **kwargs)

        monkeypatch.setattr(LudwigModel, "evaluate", record_size)

        results = self._search(dataset, tmp_path, objective={"split": split, "output_feature": "y"})

        assert len(results.ordered_trials) == 2
        assert evaluated == [{"train": 140, "validation": 20, "test": 40}[split]] * 2

    def test_resumed_study_adds_new_trials_and_keeps_the_earlier_ones(self, dataset, tmp_path):
        storage = f"sqlite:///{tmp_path}/trials.db"
        first = self._search(dataset, tmp_path, storage=storage)
        second = self._search(dataset, tmp_path, storage=storage)

        first_rates = {trial.parameters["trainer.learning_rate"] for trial in first.ordered_trials}
        all_rates = {trial.parameters["trainer.learning_rate"] for trial in second.ordered_trials}
        assert len(all_rates) == 4
        assert first_rates < all_rates
        assert second.ordered_trials[0].metric_score == second.experiment_analysis.best_value

    def test_study_of_another_search_is_not_resumed(self, dataset, tmp_path):
        """Its trials would be ranked together with the new ones, although their scores are of another metric."""
        storage = f"sqlite:///{tmp_path}/trials.db"
        self._search(dataset, tmp_path, storage=storage)

        with pytest.raises(ValueError, match="study_name"):
            self._search(dataset, tmp_path, objective={"output_feature": "y", "metric": "r2"}, storage=storage)

    def test_same_seed_samples_the_same_parameters(self, dataset, tmp_path):
        searches = [self._search(dataset, tmp_path / name) for name in ("a", "b")]
        parameters = [[trial.parameters for trial in search.ordered_trials] for search in searches]
        assert parameters[0] == parameters[1]

    def test_time_budget_stops_the_search(self, dataset, tmp_path):
        results = self._search(dataset, tmp_path, num_samples=1000, time_budget_s=1)
        assert 1 <= len(results.ordered_trials) < 100

    def test_pruner_stops_losing_trials(self, dataset, tmp_path, monkeypatch):
        prune_after_two = optuna.pruners.ThresholdPruner(upper=-1.0, n_warmup_steps=2)
        monkeypatch.setattr(optuna.pruners, "MedianPruner", lambda: prune_after_two)

        sigint_handler = signal.getsignal(signal.SIGINT)
        results = self._search(dataset, tmp_path, epochs=5, pruner="median")

        assert signal.getsignal(signal.SIGINT) == sigint_handler, "Ctrl-C still calls the trainer of a pruned trial"

        assert results.ordered_trials == []
        for trial in results.experiment_analysis.trials:
            assert trial.state == optuna.trial.TrialState.PRUNED
            assert list(trial.intermediate_values) == [1, 2]


@pytest.mark.parametrize("split", ["training", "validation", "test"])
def test_pruner_sees_the_metric_of_the_split_of_the_search(split):
    trial = Mock(should_prune=Mock(return_value=False))
    callback = _PruningCallback(trial, "y", "loss", split)
    metrics = {
        name: {"y": {"loss": [TrainerMetric(epoch=0, step=1, value=value)]}}
        for name, value in [("training", 0.1), ("validation", 0.2), ("test", 0.3)]
    }
    progress_tracker = SimpleNamespace(
        train_metrics=metrics["training"], validation_metrics=metrics["validation"], test_metrics=metrics["test"]
    )

    callback.on_eval_end(Mock(), progress_tracker, "unused")

    assert trial.report.call_args.args[0] == {"training": 0.1, "validation": 0.2, "test": 0.3}[split]


@pytest.mark.parametrize("num_inputs,combiner_type", [(2, "concat"), (3, "ft_transformer")])
def test_tuned_combiner_parameters_keep_the_default_combiner(num_inputs, combiner_type):
    config = {
        "input_features": [{"name": f"x{i}", "type": "number"} for i in range(num_inputs)],
        "output_features": [{"name": "y", "type": "number"}],
    }

    trial_config = substitute_parameters(config, {"combiner.output_size": 8})

    assert trial_config["combiner"] == {"type": combiner_type, "output_size": 8}
    assert ModelConfig.from_dict(config).combiner.type == combiner_type


@pytest.mark.parametrize("split, expected", [("training", 0.1), ("validation", 0.2), ("test", 0.3)])
def test_ray_executor_scores_trials_on_the_split_of_the_search(split, expected):
    """The score used to be the validation metric for every split."""
    execution = pytest.importorskip("ludwig.hyperopt.execution")
    executor = Mock(spec=execution.RayTuneExecutor, split=split, output_feature="y", metric="loss")
    for method in ("_has_metric", "get_metric_score_from_train_stats"):
        setattr(executor, method, getattr(execution.RayTuneExecutor, method).__get__(executor))
    statistics = {name: {"y": {"loss": [1.0, score]}} for name, score in [("training", 0.1), ("validation", 0.2)]}
    statistics["test"] = {"y": {"loss": [1.0, 0.3]}}

    assert execution.RayTuneExecutor.get_metric_score(executor, statistics) == expected
