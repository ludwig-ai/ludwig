import contextlib
import copy
import datetime
import glob
import json
import logging
import os
import shutil
import sys
import tempfile
import threading
import time
import traceback
import uuid
from collections.abc import Callable
from functools import lru_cache
from inspect import signature
from pathlib import Path
from typing import Any

try:
    import ray
    from ray import tune
    from ray.tune import ExperimentAnalysis, PlacementGroupFactory, register_trainable, Stopper
    from ray.tune.schedulers.resource_changing_scheduler import DistributeResources, ResourceChangingScheduler
    from ray.tune.search import BasicVariantGenerator, ConcurrencyLimiter, SEARCH_ALG_IMPORT
    from ray.tune.utils import wait_for_gpu
    from ray.util.queue import Queue as RayQueue

    _RAY_AVAILABLE = True
except ImportError:
    _RAY_AVAILABLE = False
    ray = None  # type: ignore[assignment]

from ludwig.api import LudwigModel
from ludwig.backend import initialize_backend, RAY

try:
    from ludwig.backend.ray import initialize_ray
except ImportError:
    initialize_ray = None  # type: ignore[assignment]
from ludwig.callbacks import Callback
from ludwig.constants import MAXIMIZE, TEST, TRAINER, TRAINING, TYPE, VALIDATION
from ludwig.hyperopt.results import HyperoptResults, TrialResults
from ludwig.hyperopt.search_algos import get_search_algorithm
from ludwig.hyperopt.utils import load_json_values, substitute_parameters
from ludwig.modules.metric_modules import get_best_function
from ludwig.schema.model_types.utils import merge_with_defaults
from ludwig.utils import metric_utils
from ludwig.utils.data_utils import hash_dict, NumpyEncoder
from ludwig.utils.defaults import default_random_seed
from ludwig.utils.fs_utils import has_remote_protocol, safe_move_file
from ludwig.utils.misc_utils import get_from_registry

logger = logging.getLogger(__name__)


def _patch_bohb_configspace_conversion():
    """Monkey-patch TuneBOHB.convert_search_space for ConfigSpace 1.x compatibility.

    ConfigSpace 1.x removed the `q` (quantization) parameter from hyperparameter classes.
    Ray Tune's BOHB integration still passes `q=...`, so we patch the converter to drop it.
    """
    try:
        # Check if ConfigSpace 1.x (no 'q' parameter)
        import inspect
        import math

        import ConfigSpace
        from ray.tune.search.bohb.bohb_search import TuneBOHB
        from ray.tune.search.sample import Categorical, Float, Integer, LogUniform, Normal, Quantized, Uniform
        from ray.tune.search.variant_generator import parse_spec_vars
        from ray.tune.utils import flatten_dict

        sig = inspect.signature(ConfigSpace.UniformFloatHyperparameter.__init__)
        if "q" in sig.parameters:
            return  # Old ConfigSpace, no patching needed

        @staticmethod
        def convert_search_space(spec):
            resolved_vars, domain_vars, grid_vars = parse_spec_vars(spec)
            if grid_vars:
                raise ValueError("Grid search parameters cannot be automatically converted to a TuneBOHB search space.")
            spec = flatten_dict(spec, prevent_delimiter=True)
            resolved_vars, domain_vars, grid_vars = parse_spec_vars(spec)

            def resolve_value(par, domain):
                quantize = None
                sampler = domain.get_sampler()
                if isinstance(sampler, Quantized):
                    quantize = sampler.q
                    sampler = sampler.sampler

                if isinstance(domain, Float):
                    if isinstance(sampler, LogUniform):
                        lower = domain.lower
                        upper = domain.upper
                        if quantize:
                            lower = math.ceil(domain.lower / quantize) * quantize
                            upper = math.floor(domain.upper / quantize) * quantize
                        return ConfigSpace.UniformFloatHyperparameter(par, lower=lower, upper=upper, log=True)
                    elif isinstance(sampler, Uniform):
                        lower = domain.lower
                        upper = domain.upper
                        if quantize:
                            lower = math.ceil(domain.lower / quantize) * quantize
                            upper = math.floor(domain.upper / quantize) * quantize
                        return ConfigSpace.UniformFloatHyperparameter(par, lower=lower, upper=upper, log=False)
                    elif isinstance(sampler, Normal):
                        return ConfigSpace.hyperparameters.NormalFloatHyperparameter(
                            par, mu=sampler.mean, sigma=sampler.sd, log=False
                        )
                elif isinstance(domain, Integer):
                    if isinstance(sampler, LogUniform):
                        lower = domain.lower
                        upper = domain.upper
                        if quantize:
                            lower = math.ceil(domain.lower / quantize) * quantize
                            upper = math.floor(domain.upper / quantize) * quantize
                        else:
                            upper -= 1
                        return ConfigSpace.UniformIntegerHyperparameter(par, lower=lower, upper=upper, log=True)
                    elif isinstance(sampler, Uniform):
                        lower = domain.lower
                        upper = domain.upper
                        if quantize:
                            lower = math.ceil(domain.lower / quantize) * quantize
                            upper = math.floor(domain.upper / quantize) * quantize
                        else:
                            upper -= 1
                        return ConfigSpace.UniformIntegerHyperparameter(par, lower=lower, upper=upper, log=False)
                elif isinstance(domain, Categorical):
                    if isinstance(sampler, Uniform):
                        return ConfigSpace.CategoricalHyperparameter(par, choices=domain.categories)

                raise ValueError(
                    "TuneBOHB does not support parameters of type "
                    f"`{type(domain).__name__}` with samplers of type `{type(domain.sampler).__name__}`"
                )

            cs = ConfigSpace.ConfigurationSpace()
            for path, domain in domain_vars:
                par = "/".join(str(p) for p in path)
                value = resolve_value(par, domain)
                cs.add(value)
            return cs

        TuneBOHB.convert_search_space = convert_search_space
        logger.info("Patched TuneBOHB.convert_search_space for ConfigSpace 1.x compatibility")

    except ImportError:
        pass  # BOHB not installed


_patch_bohb_configspace_conversion()


try:
    from ludwig.backend.ray import RayBackend

    # TODO: refactor this into an interface
    def _is_ray_backend(backend) -> bool:
        if isinstance(backend, str):
            return backend == RAY
        return isinstance(backend, RayBackend)

except ImportError as e:
    logger.warning(
        f"ImportError (execution.py) failed to import RayBackend with error: \n\t{e}. "
        "The LocalBackend will be used instead. If you want to use the RayBackend, please install ludwig[distributed]."
    )

    class RayBackend:
        pass

    def _is_ray_backend(backend) -> bool:
        return False


def identity(x):
    return x


def _get_relative_checkpoints_dir_parts(path: Path):
    return path.parts[-2:]


# Follwing disabled at the moment, expect to be re-enabled pending https://github.com/ludwig-ai/ludwig/issues/2039
def ray_resource_allocation_function(
    trial_runner: "trial_runner.TrialRunner",  # noqa
    trial: "Trial",  # noqa
    result: dict[str, Any],
    scheduler: "ResourceChangingScheduler",
):
    """Determine resources to allocate to running trials."""
    pgf = DistributeResources(trial_runner, trial, result, scheduler)
    # restore original base trial resources

    # create bundles
    if scheduler.base_trial_resources.required_resources.get("GPU", 0):
        bundles = [{"CPU": 1, "GPU": 1}] * int(pgf.required_resources["GPU"])
    else:
        bundles = [{"CPU": 1}] * (int(pgf.required_resources["CPU"] - 0.001))
    # we can't set Trial actor's CPUs to 0 so we just go very low
    bundles = [{"CPU": 0.001}] + bundles
    pgf = PlacementGroupFactory(bundles)
    return pgf


def _create_tune_checkpoint(save_path):
    """Create a Ray Tune Checkpoint from a model save path."""

    def ignore_dot_files(src, files):
        return [f for f in files if f.startswith(".")]

    tmpdir = tempfile.mkdtemp()
    checkpoint_model = os.path.join(tmpdir, "model")
    if os.path.exists(save_path):
        copy_id = uuid.uuid4()
        tmp_dst = f"{checkpoint_model}.{copy_id}.tmp"
        shutil.copytree(save_path, tmp_dst, ignore=ignore_dot_files)
        try:
            os.rename(tmp_dst, checkpoint_model)
        except OSError:
            shutil.rmtree(tmp_dst)

    return tune.Checkpoint.from_directory(tmpdir)


class RayTuneExecutor:
    def __init__(
        self,
        parameters: dict,
        output_feature: str,
        metric: str,
        goal: str,
        split: str,
        search_alg: dict | None = None,
        cpu_resources_per_trial: int | None = None,
        gpu_resources_per_trial: int | None = None,
        kubernetes_namespace: str | None = None,
        time_budget_s: int | float | datetime.timedelta | None = None,
        max_concurrent_trials: int | None = None,
        num_samples: int = 1,
        scheduler: dict | None = None,
        **kwargs,
    ) -> None:
        if ray is None:
            raise ImportError("ray module is not installed. To install it, try running pip install ray")
        self.output_feature = output_feature
        self.metric = metric
        self.split = split
        initialize_ray()
        self.search_space, self.decode_ctx = self._get_search_space(parameters)
        self.num_samples = num_samples
        self.goal = goal
        self.search_algorithm = get_search_algorithm(search_alg)
        self.scheduler = None if scheduler is None else tune.create_scheduler(scheduler[TYPE], **scheduler)
        self.output_feature = output_feature
        self.metric = metric
        self.split = split
        self.trial_id = 0
        self.cpu_resources_per_trial = cpu_resources_per_trial
        self.gpu_resources_per_trial = gpu_resources_per_trial
        self.kubernetes_namespace = kubernetes_namespace
        self.time_budget_s = time_budget_s
        self.max_concurrent_trials = max_concurrent_trials
        self.sync_config = None
        self.sync_client = None
        # Head node is the node to which all checkpoints are synced if running on a K8s cluster.
        self.head_node_ip = ray.util.get_node_ip_address()

    def _get_search_space(self, parameters: dict) -> tuple[dict, dict]:
        """Encode search space parameters as JSON with context for decoding."""
        config = {}
        ctx = {}
        for param, values in parameters.items():
            # Encode list and dict types as JSON encoded strings to
            # workaround type limitations of the underlying frameworks
            values = self.encode_values(param, values, ctx)

            param_search_type = values["space"].lower()
            if hasattr(tune, param_search_type):
                param_search_space = getattr(tune, param_search_type)
            else:
                raise ValueError(f"'{param_search_type}' is not a supported Ray Tune search space")

            param_search_input_args = {}
            param_search_space_sig = signature(param_search_space)
            for arg in param_search_space_sig.parameters.values():
                if arg.name == "base":
                    # Log-uniform samples do not depend on the base of the logarithm, so Ray Tune ignores it.
                    continue
                if arg.name in values:
                    param_search_input_args[arg.name] = values[arg.name]
                else:
                    if arg.default is arg.empty:
                        raise ValueError(f"Parameter '{arg}' not defined for {param}")
            config[param] = param_search_space(**param_search_input_args)
        return config, ctx

    @staticmethod
    def encode_values(param: str, values: dict, ctx: dict) -> dict:
        """JSON encodes any search spaces whose values are lists / dicts.

        Only applies to grid search and choice options.  See here for details:

        https://docs.ray.io/en/master/tune/api_docs/search_space.html#random-distributions-api
        """
        values = values.copy()
        for key in ["values", "categories"]:
            if key in values and not isinstance(values[key][0], (int, float)):
                values[key] = [json.dumps(v) for v in values[key]]
                ctx[param] = json.loads
        return values

    @staticmethod
    def decode_values(config: dict, ctx: dict) -> dict:
        """Decode config values with the decode function in the context.

        Uses the identity function if no encoding is needed.
        """
        return {key: ctx.get(key, identity)(value) for key, value in config.items()}

    def _has_metric(self, stats, split):
        if not stats:
            return False

        if split is not None:
            if split not in stats:
                return False
            stats = stats[split]

        if self.output_feature not in stats:
            return False
        stats = stats[self.output_feature]

        if self.metric not in stats:
            return False
        stats = stats[self.metric]
        return len(stats) > 0

    def _has_eval_metric(self, stats):
        if stats is None:
            return False

        if self.output_feature not in stats:
            return False
        stats = stats[self.output_feature]

        for metric_part in self.metric.split("."):
            if not isinstance(stats, dict) or metric_part not in stats:
                return False
            stats = stats[metric_part]
        return isinstance(stats, float)

    def get_metric_score(self, train_stats) -> float:
        if self.split != VALIDATION and self._has_metric(train_stats, self.split):
            logger.info(f"Returning metric score from {self.split} split statistics")
            return self.get_metric_score_from_train_stats(train_stats, self.split)
        elif self._has_metric(train_stats, VALIDATION):
            logger.info("Returning metric score from training (validation) statistics")
            return self.get_metric_score_from_train_stats(train_stats, VALIDATION)
        elif self._has_metric(train_stats, TRAINING):
            logger.info("Returning metric score from training split statistics, as no validation was given")
            return self.get_metric_score_from_train_stats(train_stats, TRAINING)
        else:
            raise RuntimeError("Unable to obtain metric score from missing training (validation) statistics")

    def get_metric_score_from_eval_stats(self, eval_stats) -> float | list:
        stats = eval_stats[self.output_feature]
        for metric_part in self.metric.split("."):
            if isinstance(stats, dict):
                if metric_part in stats:
                    stats = stats[metric_part]
                else:
                    raise ValueError(f"Evaluation statistics do not contain the metric {self.metric}")
            else:
                raise ValueError(f"Evaluation statistics do not contain the metric {self.metric}")

        if not isinstance(stats, float):
            raise ValueError(f"The metric {self.metric} in evaluation statistics is not a numerical value: {stats}")
        return stats

    def get_metric_score_from_train_stats(self, train_stats, select_split=None) -> float:
        select_split = select_split or VALIDATION

        # grab the results of the model with highest validation test performance
        train_valiset_stats = train_stats[select_split]

        validation_field_result = train_valiset_stats[self.output_feature]
        best_function = get_best_function(self.metric)

        # results of the model with highest validation test performance
        epoch_best_validation_metric, best_validation_metric = best_function(
            enumerate(validation_field_result[self.metric]), key=lambda pair: pair[1]
        )

        return best_validation_metric

    def sort_hyperopt_results(self, hyperopt_results):
        return sorted(
            hyperopt_results, key=lambda hp_res: hp_res.metric_score, reverse=self.hyperopt_sampler.goal == MAXIMIZE
        )

    @property
    def _cpu_resources_per_trial_non_none(self):
        return self.cpu_resources_per_trial if self.cpu_resources_per_trial is not None else 1

    @property
    def _gpu_resources_per_trial_non_none(self):
        return self.gpu_resources_per_trial if self.gpu_resources_per_trial is not None else 0

    def _get_remote_checkpoint_dir(self, trial_dir: Path) -> str | tuple[str, str] | None:
        """Get the path to remote checkpoint directory."""
        if self.sync_config is None:
            return None

        if self.sync_config.upload_dir is not None:
            # Cloud storage sync config
            remote_checkpoint_dir = os.path.join(
                self.sync_config.upload_dir, *_get_relative_checkpoints_dir_parts(trial_dir)
            )
            return remote_checkpoint_dir
        elif self.kubernetes_namespace is not None:
            # Kubernetes sync config. Returns driver node name and path.
            # When running on kubernetes, each trial is rsynced to the node running the main process.
            node_name = self._get_kubernetes_node_address_by_ip()(self.head_node_ip)
            return (node_name, trial_dir)
        else:
            logger.warning(
                "Checkpoint syncing disabled as syncing is only supported to remote cloud storage or on Kubernetes "
                "clusters is supported. To use syncing, set the kubernetes_namespace in the config or use a cloud URI "
                "as the output directory."
            )
            return None

    @lru_cache(maxsize=1)
    def _get_kubernetes_node_address_by_ip(self) -> Callable:
        """Returns a method to get the node name by IP address within a K8s cluster."""
        if self.kubernetes_namespace is None:
            raise ValueError(
                "kubernetes_namespace is required for Kubernetes-based hyperopt syncing.\n"
                "Fix: set kubernetes_namespace in your hyperopt backend config."
            )
        from ray.tune.integration.kubernetes import KubernetesSyncer

        # Initialized with null local and remote directories as we only need to use get_node_address_by_ip.
        kubernetes_syncer = KubernetesSyncer(None, None)

        return kubernetes_syncer.get_node_address_by_ip

    # For specified [stopped] trial, remove checkpoint marker on any partial checkpoints
    @staticmethod
    def _remove_partial_checkpoints(trial_path: str):
        marker_paths = glob.glob(os.path.join(glob.escape(trial_path), "checkpoint_*/.is_checkpoint"))
        for marker_path in marker_paths:
            chkpt_dir = os.path.dirname(marker_path)
            metadata_file = glob.glob(os.path.join(glob.escape(chkpt_dir), "*.tune_metadata"))
            # glob.glob: filenames starting with a dot are special cases
            # that are not matched by '*' and '?' patterns.
            metadata_file += glob.glob(os.path.join(glob.escape(chkpt_dir), ".tune_metadata"))
            metadata_file = list(set(metadata_file))  # avoid duplication
            if len(metadata_file) < 1:
                # Remove checkpoint marker on incomplete directory
                os.remove(marker_path)

    @contextlib.contextmanager
    def _get_best_model_path(self, trial_or_path, analysis: ExperimentAnalysis) -> str:
        # Accept either a Trial object or a path string
        from ray.tune.experiment.trial import Trial

        if isinstance(trial_or_path, str):
            trial_path = trial_or_path
        else:
            trial_path = trial_or_path.local_path

        remote_checkpoint_dir = self._get_remote_checkpoint_dir(Path(trial_path))
        if remote_checkpoint_dir is not None and self.sync_client is not None:
            self.sync_client.sync_down(remote_checkpoint_dir, trial_path)
            self.sync_client.wait_or_retry()
        self._remove_partial_checkpoints(trial_path)  # needed by get_best_checkpoint

        # get_best_checkpoint requires a Trial object in Ray 2.x
        if isinstance(trial_or_path, Trial):
            trial = trial_or_path
        else:
            # Try to find the trial by matching its path
            trial = None
            for t in analysis.trials:
                if t.local_path and t.local_path.rstrip("/") == trial_path.rstrip("/"):
                    trial = t
                    break

        try:
            if trial is not None:
                checkpoint = analysis.get_best_checkpoint(trial)
            else:
                checkpoint = None
        except Exception:
            logger.warning(
                f"Cannot get best model path for {trial_path} due to exception below:\n{traceback.format_exc()}"
            )
            yield None
            return

        if checkpoint is not None:
            with checkpoint.as_directory() as path:
                yield path
        else:
            yield checkpoint

    @staticmethod
    def _evaluate_best_model(
        trial,
        trial_path,
        best_model_path,
        dataset,
        data_format,
        skip_save_unprocessed_output,
        skip_save_predictions,
        skip_save_eval_stats,
        gpus,
        gpu_memory_limit,
        allow_parallel_threads,
        backend,
        debug,
    ):
        model_path = os.path.join(best_model_path, "model")
        if not os.path.isdir(model_path):
            logger.warning(
                f"Best model path {model_path} does not exist or is incomplete. "
                "This can happen when time budget expires mid-checkpoint. Skipping evaluation."
            )
            return
        best_model = LudwigModel.load(
            model_path,
            backend=backend,
            gpus=gpus,
            gpu_memory_limit=gpu_memory_limit,
            allow_parallel_threads=allow_parallel_threads,
            from_checkpoint=True,
        )
        if best_model.config[TRAINER]["eval_batch_size"]:
            batch_size = best_model.config[TRAINER]["eval_batch_size"]
        else:
            batch_size = best_model.config[TRAINER]["batch_size"]
        try:
            eval_stats, _, _ = best_model.evaluate(
                dataset=dataset,
                data_format=data_format,
                batch_size=batch_size,
                output_directory=trial_path,
                skip_save_unprocessed_output=skip_save_unprocessed_output,
                skip_save_predictions=skip_save_predictions,
                skip_save_eval_stats=skip_save_eval_stats,
                collect_predictions=False,
                collect_overall_stats=True,
                return_type="dict",
                debug=debug,
            )
            trial["eval_stats"] = json.dumps(eval_stats, cls=NumpyEncoder)
        except NotImplementedError:
            logger.warning(
                "Skipping evaluation as the necessary methods are not "
                "supported. Full exception below:\n"
                f"{traceback.format_exc()}"
            )

    def _run_experiment(
        self,
        config,
        checkpoint_dir,
        hyperopt_dict,
        decode_ctx,
        is_using_ray_backend=False,
    ):
        # Ray Tune redirects stdout/stderr through a Tee object that may not
        # implement isatty(), which ray.data's progress bar code requires.
        # Patch it to avoid AttributeError.
        for stream in (sys.stdout, sys.stderr):
            if not hasattr(stream, "isatty"):
                stream.isatty = lambda: False

        for gpu_id in ray.get_gpu_ids():
            # Previous trial may not have freed its memory yet, so wait to avoid OOM
            wait_for_gpu(gpu_id)

        # Some config values may be JSON encoded as strings, so decode them here
        config = self.decode_values(config, decode_ctx)

        # Remove mlflow injected config parameters: https://github.com/ludwig-ai/ludwig/issues/2288
        if "mlflow" in config:
            del config["mlflow"]

        trial_id = tune.get_context().get_trial_id()
        trial_dir = Path(tune.get_context().get_trial_dir())

        modified_config = substitute_parameters(copy.deepcopy(hyperopt_dict["config"]), config)

        modified_config = merge_with_defaults(modified_config)

        hyperopt_dict["config"] = modified_config
        hyperopt_dict["experiment_name "] = f"{hyperopt_dict['experiment_name']}_{trial_id}"
        hyperopt_dict["output_directory"] = str(trial_dir)

        tune_executor = self
        if is_using_ray_backend:
            ray_queue = RayQueue(actor_options={"num_cpus": 0})
        else:
            ray_queue = None

        def report(progress_tracker, save_path=None):
            # The progress tracker's metrics are nested dictionaries of TrainerMetrics: feature_name -> metric_name ->
            # List[TrainerMetric], with one entry per training checkpoint, according to steps_per_checkpoint.
            # We reduce the dictionary of TrainerMetrics to a simple list of floats for interfacing with Ray Tune.
            train_stats = {
                TRAINING: metric_utils.reduce_trainer_metrics_dict(progress_tracker.train_metrics),
                VALIDATION: metric_utils.reduce_trainer_metrics_dict(progress_tracker.validation_metrics),
                TEST: metric_utils.reduce_trainer_metrics_dict(progress_tracker.test_metrics),
            }

            metric_score = tune_executor.get_metric_score(train_stats)
            report_kwargs = {
                "metrics": {
                    "parameters": json.dumps(config, cls=NumpyEncoder),
                    "metric_score": metric_score,
                    "training_stats": json.dumps(train_stats, cls=NumpyEncoder),
                    "eval_stats": "{}",
                    "trial_id": tune.get_context().get_trial_id(),
                    "trial_dir": str(tune.get_context().get_trial_dir()),
                }
            }
            if save_path is not None:
                report_kwargs["checkpoint"] = _create_tune_checkpoint(save_path)
            tune.report(**report_kwargs)

        class RayTuneReportCallback(Callback):
            def __init__(self):
                super().__init__()
                self.last_steps = 0
                self.resume_ckpt_dir = None

            def _get_remote_checkpoint_dir(self) -> str | tuple[str, str] | None:
                # sync client has to be recreated to avoid issues with serialization
                return tune_executor._get_remote_checkpoint_dir(trial_dir)

            def _checkpoint_progress(self, trainer, progress_tracker, save_path) -> None:
                """Checkpoints the progress tracker."""
                if is_using_ray_backend:
                    # Pass the save_path directly through the queue. On single-node clusters,
                    # the trial driver and training workers share the same filesystem.
                    # For multi-node, the checkpoint should be on shared storage.
                    ray_queue.put((progress_tracker, save_path))
                    return
                # For non-Ray backend, report metrics + checkpoint together
                report(progress_tracker, save_path=save_path)

            def on_train_start(self, model, config: dict[str, Any], config_fp: str | None):
                if is_using_ray_backend and checkpoint_dir:
                    # Store the checkpoint directory path for syncing to the trainer worker.
                    self.resume_ckpt_dir = checkpoint_dir

            def on_trainer_train_setup(self, trainer, save_path, is_coordinator):
                # Check local rank before manipulating files, as otherwise there will be a race condition
                # between multiple workers running on the same node.
                if self.resume_ckpt_dir is not None and trainer.local_rank == 0:
                    # Resume from a previous checkpoint by syncing files from the checkpoint
                    # directory to the save_path.
                    ckpt_path = self.resume_ckpt_dir
                    # Attempt an atomic move from the ckpt_path to the save_path
                    # This may first require removing the existing save_path
                    tmp_path = save_path + ".tmp"
                    if os.path.exists(save_path):
                        os.rename(save_path, tmp_path)

                    try:
                        model_path = os.path.join(ckpt_path, "model")
                        if os.path.exists(model_path):
                            safe_move_file(model_path, save_path)
                        elif os.path.exists(ckpt_path):
                            safe_move_file(ckpt_path, save_path)
                    except OSError:
                        # Rollback from partial changes. Remove the save_path
                        # and move the original save_path back.
                        if os.path.exists(save_path):
                            shutil.rmtree(save_path)
                        if os.path.exists(tmp_path):
                            os.rename(tmp_path, save_path)
                        raise

                    # Cleanup the backup save_path as it's no longer needed
                    if os.path.exists(tmp_path):
                        shutil.rmtree(tmp_path)

                # Sync all workers here before continuing to training
                trainer.barrier()

            def on_eval_end(self, trainer, progress_tracker, save_path):
                progress_tracker.tune_checkpoint_num += 1
                self.last_steps = progress_tracker.steps
                self._checkpoint_progress(trainer, progress_tracker, save_path)

            def on_trainer_train_teardown(self, trainer, progress_tracker, save_path, is_coordinator):
                if is_coordinator and progress_tracker.steps > self.last_steps:
                    # Note: Calling tune.report in both on_eval_end() and here can cause multiprocessing issues
                    # for some ray samplers if not steps have happened since the last eval.
                    self._checkpoint_progress(trainer, progress_tracker, save_path)

        callbacks = hyperopt_dict.get("callbacks") or []
        hyperopt_dict["callbacks"] = callbacks + [RayTuneReportCallback()]

        # set tune resources
        if is_using_ray_backend:
            resources = tune.get_context().get_trial_resources()
            # check if we are using at least 1 gpu per trial
            use_gpu = bool(self._gpu_resources_per_trial_non_none)
            # get the resources assigned to the current trial
            num_gpus = resources.required_resources.get("GPU", 0)
            num_cpus = resources.required_resources.get("CPU", 1) if num_gpus == 0 else 0

            distributed_kwargs = {
                "num_workers": int(num_gpus) if use_gpu else 1,
                "use_gpu": use_gpu,
                "resources_per_worker": {
                    "CPU": num_cpus,
                    "GPU": 1 if use_gpu else 0,
                },
            }
            hyperopt_dict["backend"].set_distributed_kwargs(**distributed_kwargs)

            logger.debug(f"Trial distributed kwargs: {distributed_kwargs}")

        stats = []
        thread_error = [None]  # Use list to allow mutation from nested function

        def _run():
            try:
                train_stats, eval_stats = run_experiment(
                    **hyperopt_dict,
                    model_resume_path=checkpoint_dir,
                    parameters=config,
                )
                stats.append((train_stats, eval_stats))
            except Exception as e:
                thread_error[0] = e
                logger.error(f"Error in hyperopt trial thread: {e}")

        if is_using_ray_backend:
            # We have to pull the results to the trial actor
            # from worker actors, as the Tune session is running
            # only on the trial actor
            thread = threading.Thread(target=_run)
            thread.daemon = True
            thread.start()

            def check_queue():
                qsize = ray_queue.qsize()
                if qsize:
                    results = ray_queue.get_nowait_batch(qsize)
                    for progress_tracker, save_path in results:
                        report(progress_tracker, save_path=save_path)

            while thread.is_alive():
                thread.join(timeout=0)
                check_queue()
                time.sleep(0.1)
            thread.join()
            check_queue()
        else:
            # remove threading overhead
            _run()

        if thread_error[0] is not None:
            raise RuntimeError(f"Experiment failed: {thread_error[0]}") from thread_error[0]
        if not stats:
            raise RuntimeError(
                "Hyperopt trial did not produce any results — the experiment did not complete.\n"
                "Check the trial logs for errors. This can happen if the trial was killed by the scheduler "
                "or ran out of time before reporting any metrics."
            )
        train_stats, eval_stats = stats.pop()

        metric_score = self.get_metric_score(train_stats)
        tune.report(
            metrics={
                "parameters": json.dumps(config, cls=NumpyEncoder),
                "metric_score": metric_score,
                "training_stats": json.dumps(train_stats, cls=NumpyEncoder),
                "eval_stats": json.dumps(eval_stats, cls=NumpyEncoder),
                "trial_id": tune.get_context().get_trial_id(),
                "trial_dir": str(tune.get_context().get_trial_dir()),
            }
        )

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
        if isinstance(dataset, str) and not has_remote_protocol(dataset) and not os.path.isabs(dataset):
            dataset = os.path.abspath(dataset)

        # Ray Tune / PyArrow requires absolute paths or URIs for storage_path
        if not has_remote_protocol(output_directory) and not os.path.isabs(output_directory):
            output_directory = os.path.abspath(output_directory)

        if isinstance(backend, str):
            backend = initialize_backend(backend)

        if gpus is not None:
            raise ValueError(
                "Parameter `gpus` is not supported when using Ray Tune. "
                "Configure GPU resources with Ray and set `gpu_resources_per_trial` in your "
                "hyperopt config."
            )

        if gpu_memory_limit is None and 0 < self._gpu_resources_per_trial_non_none < 1:
            # Enforce fractional GPU utilization
            gpu_memory_limit = self.gpu_resources_per_trial

        hyperopt_dict = {
            "config": config,
            "dataset": dataset,
            "training_set": training_set,
            "validation_set": validation_set,
            "test_set": test_set,
            "training_set_metadata": training_set_metadata,
            "data_format": data_format,
            "experiment_name": experiment_name,
            "model_name": model_name,
            "eval_split": self.split,
            "skip_save_training_description": skip_save_training_description,
            "skip_save_training_statistics": skip_save_training_statistics,
            "skip_save_model": skip_save_model,
            "skip_save_progress": skip_save_progress,
            "skip_save_log": skip_save_log,
            "skip_save_processed_input": skip_save_processed_input,
            "skip_save_unprocessed_output": skip_save_unprocessed_output,
            "skip_save_predictions": skip_save_predictions,
            "skip_save_eval_stats": skip_save_eval_stats,
            "output_directory": output_directory,
            "gpus": gpus,
            "gpu_memory_limit": gpu_memory_limit,
            "allow_parallel_threads": allow_parallel_threads,
            "callbacks": callbacks,
            "backend": backend,
            "random_seed": random_seed,
            "debug": debug,
        }

        mode = "min" if self.goal != MAXIMIZE else "max"
        metric = "metric_score"
        # if random seed not set, use Ludwig seed
        self.search_algorithm.check_for_random_seed(random_seed)
        if self.search_algorithm.search_alg_dict is not None:
            if TYPE not in self.search_algorithm.search_alg_dict:
                candiate_search_algs = list(SEARCH_ALG_IMPORT.keys())
                logger.warning(
                    "WARNING: search_alg type parameter missing, using 'variant_generator' as default. "
                    f"These are possible values for the type parameter: {candiate_search_algs}."
                )
                search_alg = None
            else:
                search_alg_type = self.search_algorithm.search_alg_dict[TYPE]
                search_alg = tune.create_searcher(
                    search_alg_type, metric=metric, mode=mode, **self.search_algorithm.search_alg_dict
                )
        else:
            search_alg = None

        if self.max_concurrent_trials:
            if self.max_concurrent_trials <= 0:
                raise ValueError(
                    f"`max_concurrent_trials` must be greater than 0, got {self.max_concurrent_trials}.\n"
                    f"Fix: set max_concurrent_trials to a positive integer."
                )
            if isinstance(search_alg, BasicVariantGenerator) or search_alg is None:
                search_alg = BasicVariantGenerator(max_concurrent=self.max_concurrent_trials)
            elif isinstance(search_alg, ConcurrencyLimiter):
                raise ValueError(
                    "You have specified `max_concurrent_trials`, but the search "
                    "algorithm is already a `ConcurrencyLimiter`. FIX THIS "
                    "by setting `max_concurrent_trials=None`."
                )
            else:
                search_alg = ConcurrencyLimiter(search_alg, max_concurrent=self.max_concurrent_trials)

        resources_per_trial = {
            "cpu": self._cpu_resources_per_trial_non_none,
            "gpu": self._gpu_resources_per_trial_non_none,
        }

        def run_experiment_trial(config, local_hyperopt_dict, checkpoint_dir=None):
            return self._run_experiment(
                config,
                checkpoint_dir,
                local_hyperopt_dict,
                self.decode_ctx,
                _is_ray_backend(backend),
            )

        tune_config = {}
        _tune_callbacks = list(tune_callbacks or [])
        for callback in callbacks or []:
            run_experiment_trial, tune_config = callback.prepare_ray_tune(
                run_experiment_trial,
                tune_config,
                _tune_callbacks,
            )
        tune_callbacks = _tune_callbacks

        if _is_ray_backend(backend):
            # for now, we do not do distributed training on cpu (until spread scheduling is implemented for Ray Train)
            # but we do want to enable it when GPUs are specified
            resources_per_trial = PlacementGroupFactory(
                [{}] + ([{"CPU": 0, "GPU": 1}] * self._gpu_resources_per_trial_non_none)
                if self._gpu_resources_per_trial_non_none
                else [{}] + [{"CPU": self._cpu_resources_per_trial_non_none}]
            )

        if has_remote_protocol(output_directory):
            # In Ray 2.x, remote storage is handled via RunConfig storage_path
            self.sync_config = tune.SyncConfig()
            self.sync_client = None
            # output_directory will be used as storage_path
        elif self.kubernetes_namespace:
            logger.warning(
                "Kubernetes-specific syncing is no longer supported in Ray 2.x. "
                "Use cloud storage (S3, GCS) as the output directory instead."
            )

        run_experiment_trial_params = tune.with_parameters(run_experiment_trial, local_hyperopt_dict=hyperopt_dict)

        @ray.remote
        def _register(name, trainable):
            register_trainable(name, trainable)

        ray.get(_register.remote(f"trainable_func_f{hash_dict(config).decode('ascii')}", run_experiment_trial_params))

        # Note that resume="AUTO" will attempt to resume the experiment if possible, and
        # otherwise will start a new experiment:
        # https://docs.ray.io/en/latest/tune/tutorials/tune-stopping.html
        should_resume = "AUTO" if resume is None else resume

        # If the output directory is an S3 path and AWS_ENDPOINT_URL is set,
        # configure a custom S3 filesystem for Ray Tune. We use fsspec's s3fs
        # wrapped in PyArrow's FSSpecHandler because PyArrow's native S3 C++
        # client doesn't read AWS_ENDPOINT_URL and its chunked transfer encoding
        # is incompatible with some S3-compatible stores (e.g. MinIO).
        storage_filesystem = None
        if output_directory and str(output_directory).startswith("s3://"):
            endpoint_url = os.environ.get("AWS_ENDPOINT_URL")
            if endpoint_url:
                import pyarrow.fs
                import s3fs

                s3 = s3fs.S3FileSystem(
                    endpoint_url=endpoint_url,
                    key=os.environ.get("AWS_ACCESS_KEY_ID"),
                    secret=os.environ.get("AWS_SECRET_ACCESS_KEY"),
                )
                storage_filesystem = pyarrow.fs.PyFileSystem(pyarrow.fs.FSSpecHandler(s3))
                # When storage_filesystem is set, storage_path must be a plain
                # path (bucket/key...), not a URI (s3://bucket/key...).
                output_directory = str(output_directory).removeprefix("s3://")

        try:
            analysis = tune.run(
                f"trainable_func_f{hash_dict(config).decode('ascii')}",
                name=experiment_name,
                config={
                    **self.search_space,
                    **tune_config,
                },
                scheduler=self.scheduler,
                search_alg=search_alg,
                num_samples=self.num_samples,
                checkpoint_config=tune.CheckpointConfig(num_to_keep=1),
                max_failures=1,  # retry a trial failure once
                resources_per_trial=resources_per_trial,
                time_budget_s=self.time_budget_s,
                sync_config=self.sync_config,
                storage_path=output_directory,
                storage_filesystem=storage_filesystem,
                metric=metric,
                mode=mode,
                trial_name_creator=lambda trial: f"trial_{trial.trial_id}",
                trial_dirname_creator=lambda trial: f"trial_{trial.trial_id}",
                callbacks=tune_callbacks,
                stop=CallbackStopper(callbacks),
                verbose=hyperopt_log_verbosity,
                resume=should_resume,
                log_to_file=True,
            )
        except Exception as e:
            # Explicitly raise a RuntimeError if an error is encountered during a Ray trial.
            # NOTE: Cascading the exception with "raise _ from e" still results in hanging.
            raise RuntimeError(f"Encountered Ray Tune error: {e}")

        if "metric_score" in analysis.results_df.columns:
            ordered_trials = analysis.results_df.sort_values("metric_score", ascending=self.goal != MAXIMIZE)

            # Catch nans in edge case where the trial doesn't complete
            temp_ordered_trials = []
            for kwargs in ordered_trials.to_dict(orient="records"):
                for key in ["parameters", "training_stats", "eval_stats"]:
                    if isinstance(kwargs[key], float):
                        kwargs[key] = {}
                temp_ordered_trials.append(kwargs)

            # Trials with empty eval_stats but non-empty training_stats were terminated before
            # post-train evaluation (e.g., time budget or early stopping). Evaluate the best
            # checkpoint on the split of the search so results are recorded in hyperopt_statistics.json.
            eval_set = {TRAINING: training_set, VALIDATION: validation_set, TEST: test_set}[self.split]
            for trial in temp_ordered_trials:
                if trial["eval_stats"] != "{}" or trial["training_stats"] == "{}":
                    continue
                if eval_set is None or eval_set.size == 0:
                    logger.warning(f"Skipping evaluation as no {self.split} set was provided")
                    continue
                trial_path = trial["trial_dir"]
                with self._get_best_model_path(trial_path, analysis) as best_model_path:
                    if best_model_path is None:
                        logger.warning("Skipping evaluation as no model checkpoints were available")
                        continue
                    try:
                        self._evaluate_best_model(
                            trial,
                            trial_path,
                            best_model_path,
                            eval_set,
                            data_format,
                            skip_save_unprocessed_output,
                            skip_save_predictions,
                            skip_save_eval_stats,
                            gpus,
                            gpu_memory_limit,
                            allow_parallel_threads,
                            backend,
                            debug,
                        )
                    except Exception:
                        logger.warning(
                            f"Failed to evaluate best model for trial {trial_path}. "
                            "This can happen with incomplete checkpoints from early stopping. "
                            f"Full exception:\n{traceback.format_exc()}"
                        )

            ordered_trials = [TrialResults.from_dict(load_json_values(kwargs)) for kwargs in temp_ordered_trials]
        else:
            logger.warning("No trials reported results; check if time budget lower than epoch latency")
            ordered_trials = []

        return HyperoptResults(ordered_trials=ordered_trials, experiment_analysis=analysis)


_StopperBase = Stopper if _RAY_AVAILABLE else object  # type: ignore[misc]


class CallbackStopper(_StopperBase):
    """Ray Tune Stopper that triggers the entire job to stop if one callback returns True."""

    def __init__(self, callbacks: list[Callback] | None):
        self.callbacks = callbacks or []

    def __call__(self, trial_id, result):
        return False

    def stop_all(self):
        for callback in self.callbacks:
            if callback.should_stop_hyperopt():
                return True
        return False


def get_build_hyperopt_executor(executor_type):
    return get_from_registry(executor_type, executor_registry)


def _get_optuna_executor():
    from ludwig.hyperopt.optuna_executor import OptunaExecutor

    return OptunaExecutor


class _LazyRegistry(dict):
    """Registry that lazily imports executor classes to avoid import errors when optional deps are missing."""

    def __init__(self, eager, lazy):
        super().__init__(eager)
        self._lazy = lazy

    def __getitem__(self, key):
        if key in self._lazy:
            cls = self._lazy[key]()
            self[key] = cls
            del self._lazy[key]
            return cls
        return super().__getitem__(key)

    def __contains__(self, key):
        return key in self._lazy or super().__contains__(key)

    def keys(self):
        return list(super().keys()) + list(self._lazy.keys())


executor_registry = _LazyRegistry({"ray": RayTuneExecutor}, {"optuna": _get_optuna_executor})


def set_values(params: dict[str, Any], model_dict: dict[str, Any]):
    for key, value in params.items():
        if isinstance(value, dict):
            for sub_key, sub_value in value.items():
                if key not in model_dict:
                    model_dict[key] = {}
                model_dict[key][sub_key] = sub_value
        else:
            model_dict[key] = value


def run_experiment(
    config,
    parameters=None,
    dataset=None,
    training_set=None,
    validation_set=None,
    test_set=None,
    training_set_metadata=None,
    data_format=None,
    experiment_name="hyperopt",
    model_name="run",
    model_resume_path=None,
    eval_split=VALIDATION,
    skip_save_training_description=False,
    skip_save_training_statistics=False,
    skip_save_model=False,
    skip_save_progress=False,
    skip_save_log=False,
    skip_save_processed_input=False,
    skip_save_unprocessed_output=False,
    skip_save_predictions=False,
    skip_save_eval_stats=False,
    output_directory="results",
    gpus=None,
    gpu_memory_limit=None,
    allow_parallel_threads=True,
    callbacks=None,
    backend=None,
    random_seed=default_random_seed,
    debug=False,
    **kwargs,
):
    for callback in callbacks or []:
        callback.on_hyperopt_trial_start(parameters)

    # Collect training and validation losses and metrics
    # & append it to `results`
    model = LudwigModel(
        config=config,
        backend=backend,
        gpus=gpus,
        gpu_memory_limit=gpu_memory_limit,
        allow_parallel_threads=allow_parallel_threads,
        callbacks=callbacks,
    )

    eval_stats, train_stats, _, _ = model.experiment(
        dataset=dataset,
        training_set=training_set,
        validation_set=validation_set,
        test_set=test_set,
        training_set_metadata=training_set_metadata,
        data_format=data_format,
        experiment_name=experiment_name,
        model_name=model_name,
        model_resume_path=model_resume_path,
        eval_split=eval_split,
        skip_save_training_description=skip_save_training_description,
        skip_save_training_statistics=skip_save_training_statistics,
        skip_save_model=skip_save_model,
        skip_save_progress=skip_save_progress,
        skip_save_log=skip_save_log,
        skip_save_processed_input=skip_save_processed_input,
        skip_save_unprocessed_output=skip_save_unprocessed_output,
        skip_save_predictions=skip_save_predictions,
        skip_save_eval_stats=skip_save_eval_stats,
        output_directory=output_directory,
        skip_collect_predictions=True,
        skip_collect_overall_stats=False,
        random_seed=random_seed,
        debug=debug,
    )

    for callback in callbacks or []:
        callback.on_hyperopt_trial_end(parameters)

    return train_stats, eval_stats


def _run_experiment_unary(kwargs):
    """Unary function is needed by Fiber to map a list of args."""
    return run_experiment(**kwargs)
