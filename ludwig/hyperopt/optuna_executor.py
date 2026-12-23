"""Native Optuna hyperparameter optimization executor.

Provides direct Optuna integration without requiring Ray Tune as an intermediary.
Runs trials sequentially on the local machine using Ludwig's standard training API.

Supports the TPE, Gaussian process (Bayesian optimization), CMA-ES and random samplers of Optuna, and its median and
hyperband pruners.

For distributed execution, use the Ray executor with OptunaSearch instead.

Usage in Ludwig config:
    hyperopt:
      executor:
        type: optuna
        num_samples: 50
        sampler: auto  # auto, gp, tpe, cmaes, random
"""

import copy
import inspect
import logging
import math
import os
import traceback
from typing import Any

from ludwig.api import LudwigModel
from ludwig.callbacks import Callback
from ludwig.constants import MAXIMIZE, TEST, TRAINING, VALIDATION
from ludwig.hyperopt.results import HyperoptResults, TrialResults
from ludwig.hyperopt.utils import substitute_parameters
from ludwig.utils.defaults import default_random_seed

logger = logging.getLogger(__name__)


def _create_sampler(sampler_type: str, seed: int | None = None):
    """Create an Optuna sampler from type string. ``auto`` is TPE, the default of Optuna."""
    import optuna

    if sampler_type in ("auto", "tpe"):
        return optuna.samplers.TPESampler(seed=seed)
    elif sampler_type == "gp":
        try:
            return optuna.samplers.GPSampler(seed=seed)
        except AttributeError:
            logger.info("GPSampler not available, falling back to TPE")
            return optuna.samplers.TPESampler(seed=seed)
    elif sampler_type == "cmaes":
        return optuna.samplers.CmaEsSampler(seed=seed)
    elif sampler_type == "random":
        return optuna.samplers.RandomSampler(seed=seed)
    else:
        raise ValueError(f"Unknown sampler: {sampler_type}. Options: auto, gp, tpe, cmaes, random")


def _create_pruner(pruner_type: str | None):
    """Create an Optuna pruner from type string. None creates no pruner."""
    import optuna

    if pruner_type is None or pruner_type == "nop":
        return None
    elif pruner_type == "median":
        return optuna.pruners.MedianPruner()
    elif pruner_type == "hyperband":
        return optuna.pruners.HyperbandPruner()
    elif pruner_type == "sha":
        return optuna.pruners.SuccessiveHalvingPruner()
    else:
        raise ValueError(f"Unknown pruner: {pruner_type}. Options: median, hyperband, sha, nop")


def _suggest_params(trial, parameters: dict) -> dict[str, Any]:
    """Suggest parameter values for a trial based on the search space definition."""
    params = {}
    for param_name, space_def in parameters.items():
        space_type = space_def.get("space", "uniform")
        if space_type in ("uniform", "loguniform"):
            # YAML reads numbers like 1e-5, without a decimal point, as strings.
            lower, upper = float(space_def["lower"]), float(space_def["upper"])
            params[param_name] = trial.suggest_float(param_name, lower, upper, log=space_type == "loguniform")
        elif space_type == "quniform":
            lower, upper = float(space_def["lower"]), float(space_def["upper"])
            params[param_name] = trial.suggest_float(param_name, lower, upper, step=float(space_def["q"]))
        elif space_type in ("int", "randint"):
            params[param_name] = trial.suggest_int(param_name, int(space_def["lower"]), int(space_def["upper"]))
        elif space_type == "qrandint":
            lower, upper = int(space_def["lower"]), int(space_def["upper"])
            params[param_name] = trial.suggest_int(param_name, lower, upper, step=int(space_def.get("q") or 1))
        elif space_type == "lograndint":
            lower, upper = int(space_def["lower"]), int(space_def["upper"])
            params[param_name] = trial.suggest_int(param_name, lower, upper, log=True)
        elif space_type in ("choice", "categorical"):
            params[param_name] = trial.suggest_categorical(param_name, space_def["categories"])
        elif space_type == "grid_search":
            params[param_name] = trial.suggest_categorical(param_name, space_def["values"])
        else:
            raise ValueError(
                f"Unknown search space type `{space_type}` for parameter `{param_name}`. The optuna executor supports "
                "uniform, quniform, loguniform, randint, qrandint, lograndint, choice and grid_search."
            )
    return params


def _notify_trial_end(
    callbacks: list[Callback] | None,
    parameters: dict[str, Any],
    metric_name: str,
    metric_score: float | None = None,
    error: Exception | None = None,
) -> None:
    """Calls ``on_hyperopt_trial_end`` on every callback with the outcome of the trial.

    The outcome is passed as keyword arguments, and only the ones a callback accepts: callbacks written as
    ``on_hyperopt_trial_end(self, parameters)`` keep working.

    Args:
        callbacks: Callbacks to notify.
        parameters: Parameters sampled for the trial.
        metric_name: Name of the optimized metric, as ``feature/metric``.
        metric_score: Value of the metric, None if the trial failed.
        error: Exception that made the trial fail, None if it succeeded.

    Example:
        >>> _notify_trial_end(callbacks, {"trainer.learning_rate": 0.01}, "label/accuracy", metric_score=0.9)
    """
    outcome = {"metric_name": metric_name, "metric_score": metric_score, "error": error}
    for callback in callbacks or []:
        accepted = inspect.signature(callback.on_hyperopt_trial_end).parameters
        accepts_any = any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in accepted.values())
        supported_outcome = {name: value for name, value in outcome.items() if accepts_any or name in accepted}
        callback.on_hyperopt_trial_end(parameters, **supported_outcome)


class _PruningCallback(Callback):
    """Reports the metric to Optuna after every evaluation, and stops the trial if the pruner says so."""

    def __init__(self, trial, output_feature: str, metric: str, split: str = VALIDATION):
        self.trial = trial
        self.output_feature = output_feature
        self.metric = metric
        self.split = split

    def on_eval_end(self, trainer, progress_tracker, save_path: str, **kwargs):
        import optuna

        metrics = {
            TRAINING: progress_tracker.train_metrics,
            VALIDATION: progress_tracker.validation_metrics,
            TEST: progress_tracker.test_metrics,
        }[self.split]
        history = metrics.get(self.output_feature, {}).get(self.metric)
        if not history:
            return
        num_evaluations = len(history)
        self.trial.report(float(history[-1].value), step=num_evaluations)
        if self.trial.should_prune():
            raise optuna.TrialPruned(f"Pruned after {num_evaluations} evaluations.")


class OptunaExecutor:
    """Native Optuna hyperparameter optimization executor.

    Runs trials sequentially on the local machine. Each trial trains a full Ludwig model with parameters suggested by
    Optuna, then reports the validation metric back.
    """

    def __init__(
        self,
        parameters: dict,
        output_feature: str,
        metric: str,
        goal: str,
        split: str,
        search_alg: dict | None = None,
        num_samples: int = 10,
        sampler: str = "auto",
        pruner: str | None = None,
        study_name: str | None = None,
        storage: str | None = None,
        time_budget_s: float | None = None,
        **kwargs,
    ) -> None:
        try:
            import optuna  # noqa: F401
        except ImportError:
            raise ImportError("Optuna is required for the optuna executor. Install with: pip install optuna")

        self.parameters = parameters
        self.output_feature = output_feature
        self.metric = metric
        self.goal = goal
        self.split = split
        self.num_samples = num_samples
        self.sampler_type = sampler
        self.pruner_type = pruner
        self.study_name = study_name or "ludwig_hyperopt"
        self.storage = storage
        self.time_budget_s = time_budget_s

    def _check_same_search(self, study) -> None:
        """Raises an error if the stored study optimizes something else, as its scores could not be compared."""
        objective = {
            "output_feature": self.output_feature,
            "metric": self.metric,
            "goal": self.goal,
            "split": self.split,
        }
        stored_objective = study.user_attrs.get("ludwig_objective", objective)
        if stored_objective != objective:
            raise ValueError(
                f"The study '{self.study_name}' in '{self.storage}' was created to optimize {stored_objective}, but "
                f"this search optimizes {objective}. Set `hyperopt.executor.study_name` to another name."
            )
        study.set_user_attr("ludwig_objective", objective)

        # A changed search space is a legitimate way to refine a search, but the results also have the earlier trials.
        if study.user_attrs.get("ludwig_parameters", self.parameters) != self.parameters:
            logger.warning(
                f"The search space differs from that of the earlier trials of the study '{self.study_name}'. The "
                "results include trials of both."
            )
        study.set_user_attr("ludwig_parameters", self.parameters)

    def execute(
        self,
        config,
        dataset=None,
        training_set=None,
        validation_set=None,
        test_set=None,
        training_set_metadata=None,
        data_format=None,
        experiment_name="hyperopt",
        model_name="run",
        resume=None,
        skip_save_training_description=False,
        skip_save_training_statistics=False,
        skip_save_model=False,
        skip_save_progress=False,
        skip_save_log=False,
        skip_save_processed_input=True,
        skip_save_unprocessed_output=False,
        skip_save_predictions=False,
        skip_save_eval_stats=False,
        output_directory="results",
        gpus=None,
        gpu_memory_limit=None,
        allow_parallel_threads=True,
        callbacks=None,
        tune_callbacks=None,
        backend=None,
        random_seed=default_random_seed,
        debug=False,
        hyperopt_log_verbosity=3,
        **kwargs,
    ) -> HyperoptResults:
        import optuna

        pruner_obj = _create_pruner(self.pruner_type)

        direction = "minimize" if self.goal != MAXIMIZE else "maximize"
        study = optuna.create_study(
            study_name=self.study_name,
            direction=direction,
            pruner=pruner_obj,
            storage=self.storage,
            load_if_exists=True,
        )
        self._check_same_search(study)
        # A resumed study must not sample the parameters of its first trials again, so the seed moves on with it.
        earlier_trials = study.get_trials(states=(optuna.trial.TrialState.COMPLETE,))
        study.sampler = _create_sampler(self.sampler_type, seed=random_seed + len(study.get_trials(deepcopy=False)))

        trial_results = []
        metric_name = f"{self.output_feature}/{self.metric}"

        output_dir = os.path.join(output_directory, experiment_name)
        os.makedirs(output_dir, exist_ok=True)

        def objective(trial):
            sampled_params = _suggest_params(trial, self.parameters)

            for cb in callbacks or []:
                cb.on_hyperopt_trial_start(sampled_params)

            # Substitute sampled parameters into config
            trial_config = substitute_parameters(copy.deepcopy(config), sampled_params)

            trial_callbacks = list(callbacks or [])
            if pruner_obj is not None:
                trial_callbacks.append(_PruningCallback(trial, self.output_feature, self.metric, self.split))

            trial_dir = os.path.join(output_dir, f"trial_{trial.number}")
            os.makedirs(trial_dir, exist_ok=True)

            try:
                model = LudwigModel(
                    config=trial_config,
                    backend=backend,
                    gpus=gpus,
                    gpu_memory_limit=gpu_memory_limit,
                    allow_parallel_threads=allow_parallel_threads,
                    callbacks=trial_callbacks,
                )

                train_result = model.train(
                    dataset=dataset,
                    training_set=training_set,
                    validation_set=validation_set,
                    test_set=test_set,
                    training_set_metadata=training_set_metadata,
                    data_format=data_format,
                    experiment_name=f"trial_{trial.number}",
                    model_name=model_name,
                    skip_save_training_description=skip_save_training_description,
                    skip_save_training_statistics=skip_save_training_statistics,
                    skip_save_model=skip_save_model,
                    skip_save_progress=skip_save_progress,
                    skip_save_log=skip_save_log,
                    skip_save_processed_input=skip_save_processed_input,
                    output_directory=trial_dir,
                    # The seed also draws the split. With one seed for all trials, as in the Ray executor, they are scored
                    # on the same rows and differ only by their parameters.
                    random_seed=random_seed,
                )
                train_stats = train_result.train_stats
                preprocessed_data = train_result.preprocessed_data

                # Evaluate on the target split
                eval_split = self.split
                eval_dataset = None
                if eval_split == TRAINING:
                    eval_dataset = preprocessed_data.training_set
                elif eval_split == VALIDATION:
                    eval_dataset = preprocessed_data.validation_set
                elif eval_split == TEST:
                    eval_dataset = preprocessed_data.test_set

                eval_stats = {}
                if eval_dataset is not None:
                    eval_stats_list, _, _ = model.evaluate(
                        dataset=eval_dataset,
                        skip_save_unprocessed_output=True,
                        skip_save_predictions=True,
                        skip_save_eval_stats=True,
                        callbacks=callbacks,
                    )
                    eval_stats = eval_stats_list

                # Extract the target metric
                metric_value = None
                if self.output_feature in eval_stats:
                    feature_stats = eval_stats[self.output_feature]
                    if self.metric in feature_stats:
                        metric_value = feature_stats[self.metric]
                elif "combined" in eval_stats and self.metric in eval_stats["combined"]:
                    metric_value = eval_stats["combined"][self.metric]

                if metric_value is None:
                    raise ValueError(
                        f"Could not find metric '{self.metric}' for output feature "
                        f"'{self.output_feature}' in evaluation stats: {list(eval_stats.keys())}"
                    )
                metric_value = float(metric_value)
                if math.isnan(metric_value):
                    # Optuna discards NaN trials, so a NaN score must not enter the ranking of the results either.
                    raise ValueError(f"Metric '{metric_name}' is NaN.")

            except optuna.TrialPruned as e:
                logger.info(f"Trial {trial.number}: {e}")
                _notify_trial_end(callbacks, sampled_params, metric_name, error=e)
                raise
            except Exception as e:
                logger.error(f"Trial {trial.number} failed: {e}\n{traceback.format_exc()}")
                _notify_trial_end(callbacks, sampled_params, metric_name, error=e)
                raise optuna.TrialPruned(f"Trial failed: {e}") from e

            trial_results.append(
                TrialResults(
                    parameters=sampled_params,
                    metric_score=metric_value,
                    training_stats=train_stats,
                    eval_stats=eval_stats,
                )
            )

            logger.info(
                f"Trial {trial.number}: {self.output_feature}.{self.metric} = {metric_value:.6f} "
                f"(params: {sampled_params})"
            )

            _notify_trial_end(callbacks, sampled_params, metric_name, metric_score=metric_value)
            return metric_value

        logger.info(
            f"Starting Optuna hyperopt: {self.num_samples} trials, "
            f"{self.goal} {self.output_feature}.{self.metric}, sampler={self.sampler_type}"
        )

        # The budget is checked between trials: the trial that is running when it ends is completed.
        study.optimize(objective, n_trials=self.num_samples, timeout=self.time_budget_s)

        # Only the parameters and scores of trials from earlier runs of a stored study are known.
        trial_results.extend(
            TrialResults(parameters=trial.params, metric_score=trial.value, training_stats={}, eval_stats={})
            for trial in earlier_trials
        )

        # Sort results by metric score
        trial_results.sort(key=lambda t: t.metric_score, reverse=(self.goal == MAXIMIZE))

        # `study.best_value` raises when no trial completed. Checking the study rather than `trial_results` also counts
        # the trials of earlier runs when resuming from a storage.
        if study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,)):
            logger.info(
                f"Optuna hyperopt complete. Best {self.output_feature}.{self.metric}: "
                f"{study.best_value:.6f}, params: {study.best_params}"
            )
        else:
            logger.error(
                f"Optuna hyperopt complete, but none of the {self.num_samples} trials succeeded, so there is no best "
                "trial. See the errors logged for each trial above."
            )

        return HyperoptResults(ordered_trials=trial_results, experiment_analysis=study)
