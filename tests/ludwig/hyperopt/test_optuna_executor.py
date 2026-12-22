"""Tests for native Optuna executor."""

import logging
from types import SimpleNamespace

import pytest

from ludwig.callbacks import Callback
from ludwig.hyperopt.optuna_executor import _create_sampler, _suggest_params, OptunaExecutor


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
        import optuna

        study = optuna.create_study()
        trial = study.ask()
        params = _suggest_params(trial, {"x": {"space": "uniform", "lower": 0.0, "upper": 1.0}})
        assert 0.0 <= params["x"] <= 1.0

    def test_loguniform(self):
        import optuna

        study = optuna.create_study()
        trial = study.ask()
        params = _suggest_params(trial, {"lr": {"space": "loguniform", "lower": 1e-5, "upper": 1e-1}})
        assert 1e-5 <= params["lr"] <= 1e-1

    def test_int(self):
        import optuna

        study = optuna.create_study()
        trial = study.ask()
        params = _suggest_params(trial, {"n": {"space": "int", "lower": 1, "upper": 10}})
        assert isinstance(params["n"], int)
        assert 1 <= params["n"] <= 10

    def test_categorical(self):
        import optuna

        study = optuna.create_study()
        trial = study.ask()
        params = _suggest_params(trial, {"opt": {"space": "choice", "categories": ["adam", "sgd"]}})
        assert params["opt"] in ["adam", "sgd"]

    def test_grid_search(self):
        import optuna

        study = optuna.create_study()
        trial = study.ask()
        params = _suggest_params(trial, {"bs": {"space": "grid_search", "values": [32, 64, 128]}})
        assert params["bs"] in [32, 64, 128]

    def test_invalid_space_raises(self):
        import optuna

        study = optuna.create_study()
        trial = study.ask()
        with pytest.raises(ValueError, match="Unknown search space"):
            _suggest_params(trial, {"x": {"space": "unknown", "lower": 0, "upper": 1}})

    def test_multiple_params(self):
        import optuna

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
