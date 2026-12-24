import re
from abc import ABC

import torch
from packaging.version import parse as parse_version

from ludwig.api_annotations import DeveloperAPI
from ludwig.constants import (
    AUTO,
    EFFECTIVE_BATCH_SIZE,
    LOSS,
    MAX_BATCH_SIZE,
    MAX_POSSIBLE_BATCH_SIZE,
    MODEL_ECD,
    MODEL_LLM,
    TRAINING,
)
from ludwig.error import ConfigValidationError
from ludwig.schema import utils as schema_utils
from ludwig.schema.lr_scheduler import LRSchedulerConfig, LRSchedulerDataclassField
from ludwig.schema.metadata import TRAINER_METADATA
from ludwig.schema.optimizers import (
    BaseOptimizerConfig,
    GradientClippingConfig,
    GradientClippingDataclassField,
    OptimizerDataclassField,
)
from ludwig.schema.profiler import ProfilerConfig, ProfilerDataclassField
from ludwig.utils.registry import Registry

_torch_200 = parse_version(torch.__version__) >= parse_version("2.0")


trainer_schema_registry = Registry()
_llm_trainer_schema_registry = Registry()


@DeveloperAPI
def register_trainer_schema(model_type: str):
    def wrap(trainer_config: BaseTrainerConfig):
        trainer_schema_registry[model_type] = trainer_config
        return trainer_config

    return wrap


@DeveloperAPI
def register_llm_trainer_schema(trainer_type: str):
    def wrap(trainer_config: BaseTrainerConfig):
        _llm_trainer_schema_registry[trainer_type] = trainer_config
        return trainer_config

    return wrap


@DeveloperAPI
def get_llm_trainer_cls(trainer_type: str):
    """Returns the adapter config class registered with the given name."""
    return _llm_trainer_schema_registry[trainer_type]


@DeveloperAPI
class BaseTrainerConfig(schema_utils.LudwigBaseConfig, ABC):
    """Common trainer parameter values."""

    validation_field: str = schema_utils.String(
        default=None,
        allow_none=True,
        description="The field for which the `validation_metric` is used for validation-related mechanics like early "
        "stopping, parameter change plateaus, as well as what hyperparameter optimization uses to determine the best "
        "trial. If unset (default), the first output feature is used. If explicitly specified, neither "
        "`validation_field` nor `validation_metric` are overwritten.",
    )

    validation_metric: str = schema_utils.String(
        default=None,
        allow_none=True,
        description=(
            "Metric from `validation_field` that is used. If validation_field is not explicitly specified, this is "
            "overwritten to be the first output feature type's `default_validation_metric`, consistent with "
            "validation_field. If the validation_metric is specified, then we will use the first output feature that "
            "produces this metric as the `validation_field`."
        ),
    )

    early_stop: int = schema_utils.IntegerRange(
        default=5,
        min=-1,
        description=(
            "Number of consecutive rounds of evaluation without any improvement on the `validation_metric` that "
            "triggers training to stop. Can be set to -1, which disables early stopping entirely."
        ),
    )

    skip_all_evaluation: bool = schema_utils.Boolean(
        default=False,
        description=(
            "Whether to skip evaluation entirely. If you are training a model with a well-known configuration on a "
            "well-known dataset and are confident about the expected results, you might skip all evaluation. Moreover, "
            "evaluating a model, especially on large validation or test sets, can be time-consuming."
        ),
    )

    enable_profiling: bool = schema_utils.Boolean(
        default=False,
        description="Whether to enable profiling of the training process using torch.profiler.profile.",
    )

    profiler: ProfilerConfig | None = ProfilerDataclassField(
        description="Parameter values for profiling config.",
        default={},
    )

    def can_tune_batch_size(self) -> bool:
        return True


@DeveloperAPI
@register_trainer_schema(MODEL_ECD)
class ECDTrainerConfig(BaseTrainerConfig):
    """Dataclass that configures most of the hyperparameters used for ECD model training."""

    def __post_init__(self):
        if self.compile and not _torch_200:
            raise ConfigValidationError(
                "Trainer param `compile: true` requires PyTorch 2.0.0 or higher. Please upgrade PyTorch and try again."
            )

        if self.effective_batch_size != AUTO and self.max_batch_size < self.effective_batch_size:
            raise ConfigValidationError(
                f"`max_batch_size` ({self.max_batch_size}) must be greater than or equal to "
                f"`effective_batch_size` ({self.effective_batch_size})."
            )

        if self.effective_batch_size != AUTO and self.batch_size != AUTO:
            if self.effective_batch_size < self.batch_size:
                raise ConfigValidationError(
                    f"`effective_batch_size` ({self.effective_batch_size}) "
                    f"must be greater than or equal to `batch_size` ({self.batch_size})."
                )

            if self.effective_batch_size % self.batch_size != 0:
                raise ConfigValidationError(
                    f"`effective_batch_size` ({self.effective_batch_size}) "
                    f"must be divisible by `batch_size` ({self.batch_size})."
                )

        if self.effective_batch_size != AUTO and self.gradient_accumulation_steps != AUTO:
            if self.effective_batch_size < self.gradient_accumulation_steps:
                raise ConfigValidationError(
                    f"`effective_batch_size` ({self.effective_batch_size}) must be greater than or equal to "
                    f"`gradient_accumulation_steps` ({self.gradient_accumulation_steps})."
                )

            if self.effective_batch_size % self.gradient_accumulation_steps != 0:
                raise ConfigValidationError(
                    f"`effective_batch_size` ({self.effective_batch_size}) must be divisible by "
                    f"`gradient_accumulation_steps` ({self.gradient_accumulation_steps})."
                )

        if self.layers_to_freeze_regex:
            try:
                re.compile(self.layers_to_freeze_regex)
            except re.error:
                raise ConfigValidationError(
                    f"`layers_to_freeze_regex` ({self.layers_to_freeze_regex}) must be a valid regular expression."
                )

    learning_rate: float | str = schema_utils.OneOfOptionsField(
        default=0.001,
        allow_none=False,
        description=(
            "Controls how much to change the model in response to the estimated error each time the model weights are "
            "updated. If 'auto', the optimal learning rate is estimated by choosing the learning rate that produces "
            "the smallest non-diverging gradient update."
        ),
        parameter_metadata=TRAINER_METADATA[MODEL_ECD]["learning_rate"],
        field_options=[
            schema_utils.FloatRange(default=0.001, allow_none=False, min=0, max=1),
            schema_utils.StringOptions(options=["auto"], default="auto", allow_none=False),
        ],
    )

    learning_rate_scheduler: LRSchedulerConfig = LRSchedulerDataclassField(
        description="Parameter values for learning rate scheduler.",
        default=None,
    )

    epochs: int = schema_utils.PositiveInteger(
        default=100,
        description="Number of epochs the algorithm is intended to be run over. Overridden if `train_steps` is set",
        parameter_metadata=TRAINER_METADATA[MODEL_ECD]["epochs"],
    )

    checkpoints_per_epoch: int = schema_utils.NonNegativeInteger(
        default=0,
        description=(
            "Number of checkpoints per epoch. For example, 2 -> checkpoints are written every half of an epoch. Note "
            "that it is invalid to specify both non-zero `steps_per_checkpoint` and non-zero `checkpoints_per_epoch`."
        ),
        parameter_metadata=TRAINER_METADATA[MODEL_ECD]["checkpoints_per_epoch"],
    )

    train_steps: int = schema_utils.PositiveInteger(
        default=None,
        allow_none=True,
        description=(
            "Maximum number of training steps the algorithm is intended to be run over. Unset by default. "
            "If set, will override `epochs` and if left unset then `epochs` is used to determine training length."
        ),
        parameter_metadata=TRAINER_METADATA[MODEL_ECD]["train_steps"],
    )

    eval_steps: int = schema_utils.NonNegativeInteger(
        default=None,
        allow_none=True,
        description="The number of steps to use for evaluation. If None, the entire evaluation set will be used.",
        parameter_metadata=TRAINER_METADATA[MODEL_ECD]["eval_steps"],
    )

    steps_per_checkpoint: int = schema_utils.NonNegativeInteger(
        default=0,
        description=(
            "How often the model is checkpointed. Also dictates maximum evaluation frequency. If 0 the model is "
            "checkpointed after every epoch."
        ),
        parameter_metadata=TRAINER_METADATA[MODEL_ECD]["steps_per_checkpoint"],
    )

    effective_batch_size: int | str = schema_utils.OneOfOptionsField(
        default=AUTO,
        allow_none=False,
        description=(
            "The effective batch size is the total number of samples used to compute a single gradient update "
            "to the model weights. This differs from `batch_size` by taking `gradient_accumulation_steps` and number "
            "of training worker processes into account. In practice, "
            "`effective_batch_size = batch_size * gradient_accumulation_steps * num_workers`. "
            "If 'auto', the effective batch size is derivied implicitly from `batch_size`, but if set explicitly, then "
            "one of `batch_size` or `gradient_accumulation_steps` must be set to something other than 'auto', and "
            "consequently will be set following the formula given above."
        ),
        parameter_metadata=TRAINER_METADATA[MODEL_ECD][EFFECTIVE_BATCH_SIZE],
        field_options=[
            schema_utils.PositiveInteger(default=128, description="", allow_none=False),
            schema_utils.StringOptions(options=["auto"], default="auto", allow_none=False),
        ],
    )

    batch_size: int | str = schema_utils.OneOfOptionsField(
        default=AUTO,
        allow_none=False,
        description=(
            "The number of training examples utilized in one training step of the model. If ’auto’, the "
            "batch size that maximized training throughput (samples / sec) will be used. For CPU training, the "
            "tuned batch size is capped at 128 as throughput benefits of large batch sizes are less noticeable without "
            "a GPU."
        ),
        parameter_metadata=TRAINER_METADATA[MODEL_ECD]["batch_size"],
        field_options=[
            schema_utils.PositiveInteger(default=128, description="", allow_none=False),
            schema_utils.StringOptions(options=["auto"], default="auto", allow_none=False),
        ],
    )

    max_batch_size: int = schema_utils.PositiveInteger(
        default=MAX_POSSIBLE_BATCH_SIZE,
        allow_none=True,
        description=(
            "Auto batch size tuning and increasing batch size on plateau will be capped at this value. The default "
            "value is 2^40."
        ),
        parameter_metadata=TRAINER_METADATA[MODEL_ECD][MAX_BATCH_SIZE],
    )

    gradient_accumulation_steps: int | str = schema_utils.OneOfOptionsField(
        default=AUTO,
        allow_none=False,
        description="Number of steps to accumulate gradients over before performing a weight update.",
        parameter_metadata=TRAINER_METADATA[MODEL_ECD]["gradient_accumulation_steps"],
        field_options=[
            schema_utils.PositiveInteger(default=1, description="", allow_none=False),
            schema_utils.StringOptions(options=["auto"], default="auto", allow_none=False),
        ],
    )

    early_stop: int = schema_utils.IntegerRange(
        default=5,
        min=-1,
        description=(
            "Number of consecutive rounds of evaluation without any improvement on the `validation_metric` that "
            "triggers training to stop. Can be set to -1, which disables early stopping entirely."
        ),
        parameter_metadata=TRAINER_METADATA[MODEL_ECD]["early_stop"],
    )

    eval_batch_size: int | str | None = schema_utils.OneOfOptionsField(
        default=None,
        allow_none=True,
        description=(
            "Size of batch to pass to the model for evaluation. If it is `0` or `None`, the same value of `batch_size` "
            "is used. This is useful to speedup evaluation with a much bigger batch size than training, if enough "
            "memory is available. If ’auto’, the biggest batch size (power of 2) that can fit in memory will be used."
        ),
        parameter_metadata=TRAINER_METADATA[MODEL_ECD]["eval_batch_size"],
        field_options=[
            schema_utils.PositiveInteger(default=128, description="", allow_none=False),
            schema_utils.StringOptions(options=["auto"], default="auto", allow_none=False),
        ],
    )

    evaluate_training_set: bool = schema_utils.Boolean(
        default=False,
        description=(
            "Whether to evaluate on the entire training set during evaluation. By default, training metrics will be "
            "computed at the end of each training step, and accumulated up to the evaluation phase. In practice, "
            "computing training set metrics during training is up to 30% faster than running a separate evaluation "
            "pass over the training set, but results in more noisy training metrics, particularly during the earlier "
            "epochs. It's recommended to only set this to True if you need very exact training set metrics, and are "
            "willing to pay a significant performance penalty for them."
        ),
        parameter_metadata=TRAINER_METADATA[MODEL_ECD]["evaluate_training_set"],
    )

    validation_field: str = schema_utils.String(
        default=None,
        allow_none=True,
        description="The field for which the `validation_metric` is used for validation-related mechanics like early "
        "stopping, parameter change plateaus, as well as what hyperparameter optimization uses to determine the best "
        "trial. If unset (default), the first output feature is used. If explicitly specified, neither "
        "`validation_field` nor `validation_metric` are overwritten.",
        parameter_metadata=TRAINER_METADATA[MODEL_ECD]["validation_field"],
    )

    validation_metric: str = schema_utils.String(
        default=None,
        allow_none=True,
        description=(
            "Metric from `validation_field` that is used. If validation_field is not explicitly specified, this is "
            "overwritten to be the first output feature type's `default_validation_metric`, consistent with "
            "validation_field. If the validation_metric is specified, then we will use the first output feature that "
            "produces this metric as the `validation_field`."
        ),
        parameter_metadata=TRAINER_METADATA[MODEL_ECD]["validation_metric"],
    )

    optimizer: BaseOptimizerConfig = OptimizerDataclassField(
        default="adam",
        description=(
            "Optimizer type and its parameters. The optimizer is responsble for applying the gradients computed "
            "from the loss during backpropagation as updates to the model weights."
        ),
        parameter_metadata=TRAINER_METADATA[MODEL_ECD]["optimizer"],
    )

    regularization_type: str | None = schema_utils.RegularizerOptions(
        default="l2",
        allow_none=True,
        description="Type of regularization.",
        parameter_metadata=TRAINER_METADATA[MODEL_ECD]["regularization_type"],
    )

    regularization_lambda: float = schema_utils.FloatRange(
        default=0.0,
        min=0,
        max=1,
        description="Strength of the regularization.",
        parameter_metadata=TRAINER_METADATA[MODEL_ECD]["regularization_lambda"],
    )

    should_shuffle: bool = schema_utils.Boolean(
        default=True,
        description="Whether to shuffle batches during training when true.",
        parameter_metadata=TRAINER_METADATA[MODEL_ECD]["should_shuffle"],
    )

    increase_batch_size_on_plateau: int = schema_utils.NonNegativeInteger(
        default=0,
        description="The number of times to increase the batch size on a plateau.",
        parameter_metadata=TRAINER_METADATA[MODEL_ECD]["increase_batch_size_on_plateau"],
    )

    increase_batch_size_on_plateau_patience: int = schema_utils.NonNegativeInteger(
        default=5,
        description="How many epochs to wait for before increasing the batch size.",
        parameter_metadata=TRAINER_METADATA[MODEL_ECD]["increase_batch_size_on_plateau_patience"],
    )

    increase_batch_size_on_plateau_rate: float = schema_utils.NonNegativeFloat(
        default=2.0,
        description="Rate at which the batch size increases.",
        parameter_metadata=TRAINER_METADATA[MODEL_ECD]["increase_batch_size_on_plateau_rate"],
    )

    increase_batch_size_eval_metric: str = schema_utils.String(
        default=LOSS,
        description="Which metric to listen on for increasing the batch size.",
        parameter_metadata=TRAINER_METADATA[MODEL_ECD]["increase_batch_size_eval_metric"],
    )

    increase_batch_size_eval_split: str = schema_utils.String(
        default=TRAINING,
        description="Which dataset split to listen on for increasing the batch size.",
        parameter_metadata=TRAINER_METADATA[MODEL_ECD]["increase_batch_size_eval_split"],
    )

    gradient_clipping: GradientClippingConfig | None = GradientClippingDataclassField(
        description="Parameter values for gradient clipping.",
        default={},
    )

    learning_rate_scaling: str = schema_utils.StringOptions(
        ["constant", "sqrt", "linear"],
        default="linear",
        description="Scale by which to increase the learning rate as the number of distributed workers increases. "
        "Traditionally the learning rate is scaled linearly with the number of workers to reflect the "
        "proportion by"
        " which the effective batch size is increased. For very large batch sizes, a softer square-root "
        "scale can "
        "sometimes lead to better model performance. If the learning rate is hand-tuned for a given "
        "number of "
        "workers, setting this value to constant can be used to disable scale-up.",
        parameter_metadata=TRAINER_METADATA[MODEL_ECD]["learning_rate_scaling"],
    )

    bucketing_field: str = schema_utils.String(
        default=None,
        allow_none=True,
        description="Feature to use for bucketing datapoints",
        parameter_metadata=TRAINER_METADATA[MODEL_ECD]["bucketing_field"],
    )

    use_mixed_precision: bool = schema_utils.Boolean(
        default=False,
        description="Enable automatic mixed-precision (AMP) during training.",
        parameter_metadata=TRAINER_METADATA[MODEL_ECD]["use_mixed_precision"],
    )

    compile: bool = schema_utils.Boolean(
        default=False,
        description="Whether to compile the model before training.",
        parameter_metadata=TRAINER_METADATA[MODEL_ECD]["compile"],
    )

    enable_gradient_checkpointing: bool = schema_utils.Boolean(
        default=False,
        description="Whether to enable gradient checkpointing, which trades compute for memory."
        "This is useful for training very deep models with limited memory.",
        parameter_metadata=TRAINER_METADATA[MODEL_ECD]["enable_gradient_checkpointing"],
    )

    layers_to_freeze_regex: str = schema_utils.String(
        default=None,
        allow_none=True,
        description=(
            "Freeze specific layers based on provided regex. Freezing specific layers can improve a  "
            "pretrained model's performance in a number of ways. At a basic level, freezing early layers can  "
            "prevent overfitting by retaining more general features (beneficial for small datasets). Also can  "
            "reduce computational resource use and lower overall training time due to less gradient calculations. "
        ),
    )

    # ================ Loss Balancing ================

    loss_balancing: str = schema_utils.StringOptions(
        options=["none", "log_transform", "uncertainty", "famo", "gradnorm", "nash_mtl", "pareto_mtl"],
        default="none",
        allow_none=False,
        description=(
            "Multi-task loss balancing strategy for models with multiple output features. "
            "'none': static weighted sum (default). "
            "'log_transform': log(1+loss) compression (DB-MTL). "
            "'uncertainty': learnable homoscedastic uncertainty weighting (Kendall et al., CVPR 2018). "
            "'famo': fast adaptive multitask optimization (Liu et al., NeurIPS 2023). "
            "'gradnorm': gradient normalization (Chen et al., ICML 2018). "
            "'nash_mtl': Nash bargaining solution for multi-task weighting (Navon et al., ICML 2022). "
            "'pareto_mtl': Pareto-optimal multi-task learning with preference vectors "
            "(Lin et al., NeurIPS 2019)."
        ),
    )

    loss_balancing_alpha: float = schema_utils.Float(
        default=1.5,
        description="Asymmetry parameter for gradnorm and smoothing for famo loss balancing.",
    )

    loss_balancing_lr: float = schema_utils.Float(
        default=0.01,
        description="Learning rate for famo loss balancing weight updates.",
    )

    loss_balancing_preference_vector: list | None = schema_utils.List(
        default=None,
        allow_none=True,
        description=(
            "Preference vector used by `loss_balancing: pareto_mtl`. One entry per output feature "
            "(in the order they appear in `output_features`), non-negative, normalised internally "
            "to sum to 1. Training is steered toward the Pareto-optimal point where the task losses "
            "are inversely proportional to this vector. When null, a uniform preference is used."
        ),
    )

    loss_balancing_tchebycheff_weight: float = schema_utils.FloatRange(
        default=0.5,
        min=0.0,
        max=1.0,
        description=(
            "Mixing weight for `pareto_mtl` between the linear-scalarised term (weight = "
            "1 - tchebycheff_weight) and the Tchebycheff max term (weight = tchebycheff_weight). "
            "Pure Tchebycheff (1.0) enforces exact preference adherence but is rough to train; "
            "pure linear (0.0) trains smoothly but diverges from the exact preference. "
            "Default 0.5 matches Mahapatra & Rajan's 'mixed-exact' scalarisation (ICML 2020)."
        ),
    )

    # ================ Contrastive Pre-alignment ================

    contrastive_pretrain_epochs: int = schema_utils.NonNegativeInteger(
        default=0,
        description=(
            "Number of epochs of contrastive pre-alignment between per-feature encoders to "
            "run before the main training loop. 0 disables pre-alignment (default). A brief "
            "warmup (1-3 epochs) is usually enough to pull encoder output spaces into "
            "alignment so the downstream combiner sees already-comparable representations. "
            "It uses the Adam optimizer with `learning_rate`, and needs at least two input features. "
            "Inspired by CLIP-style alignment (Radford et al., ICML 2021) adapted to Ludwig's "
            "multi-encoder ECD architecture."
        ),
    )

    contrastive_pretrain_temperature: float = schema_utils.FloatRange(
        default=0.07,
        min=0.0,
        min_inclusive=False,
        description=(
            "Initial InfoNCE temperature for contrastive pre-alignment. Lower values sharpen "
            "the softmax. 0.07 matches CLIP's initial value."
        ),
    )

    contrastive_pretrain_projection_dim: int = schema_utils.PositiveInteger(
        default=128,
        description=(
            "Width of the shared projection space used during contrastive pre-alignment. "
            "The per-feature projection heads are discarded after pre-alignment — only the "
            "updated encoder weights carry forward into the main training loop."
        ),
    )

    contrastive_pretrain_learnable_temperature: bool = schema_utils.Boolean(
        default=True,
        description=(
            "When True (default), the InfoNCE log-temperature is a trainable parameter "
            "following the CLIP convention. Set to False to fix the temperature at "
            "contrastive_pretrain_temperature throughout pre-alignment."
        ),
    )

    # ================ Modality Dropout ================

    modality_dropout: float = schema_utils.FloatRange(
        default=0.0,
        min=0.0,
        max=1.0,
        description=(
            "Probability of dropping each input feature's encoder output during training. "
            "Dropped features are replaced with learnable missing-modality embeddings. "
            "Set to 0.0 to disable (default). Improves robustness to missing inputs at inference."
        ),
    )

    # ================ Model Soup ================

    model_soup: str | None = schema_utils.StringOptions(
        options=["uniform", "greedy"],
        default=None,
        allow_none=True,
        description=(
            "Model soup strategy for averaging top-K checkpoint weights after training. "
            "'uniform': average all top-K checkpoints. "
            "'greedy': greedily add checkpoints that improve validation metric. "
            "None to disable (default)."
        ),
    )

    model_soup_top_k: int = schema_utils.PositiveInteger(
        default=5,
        description="Number of top checkpoints to keep for model soup.",
    )

    def update_batch_size_grad_accum(self, num_workers: int):
        from ludwig.utils.trainer_utils import get_rendered_batch_size_grad_accum

        self.batch_size, self.gradient_accumulation_steps = get_rendered_batch_size_grad_accum(self, num_workers)


@DeveloperAPI
class LLMTrainerConfig(BaseTrainerConfig):
    """Base class for all LLM trainer configs."""

    learning_rate: float | str = schema_utils.OneOfOptionsField(
        default=0.0002,
        allow_none=False,
        description=(
            "Controls how much to change the model in response to the estimated error each time the model weights are "
            "updated. If 'auto', the optimal learning rate is estimated by choosing the learning rate that produces "
            "the smallest non-diverging gradient update."
        ),
        parameter_metadata=TRAINER_METADATA[MODEL_ECD]["learning_rate"],
        field_options=[
            schema_utils.FloatRange(default=0.001, allow_none=False, min=0, max=1),
            schema_utils.StringOptions(options=["auto"], default="auto", allow_none=False),
        ],
    )

    batch_size: int = schema_utils.PositiveInteger(
        default=1,
        description="Batch size used for training in the LLM trainer.",
    )

    base_learning_rate: float = schema_utils.NonNegativeFloat(
        default=0.0,
        description="Base learning rate used for training in the LLM trainer.",
    )

    should_shuffle: bool = schema_utils.Boolean(
        default=True,
        description="Whether to shuffle the training data in the LLM trainer.",
    )

    epochs: int = schema_utils.PositiveInteger(
        default=3,
        description="Number of epochs to train in the LLM trainer.",
    )

    train_steps: int = schema_utils.PositiveInteger(
        default=None,
        allow_none=True,
        description="Number of training steps to train in the LLM trainer.",
    )

    eval_steps: int = schema_utils.NonNegativeInteger(
        default=None,
        allow_none=True,
        description="The number of steps to evaluate in the LLM trainer.",
    )

    steps_per_checkpoint: int = schema_utils.NonNegativeInteger(
        default=0,
        description="Number of steps per checkpoint in the LLM trainer.",
    )

    checkpoints_per_epoch: int = schema_utils.NonNegativeInteger(
        default=0,
        description="Number of checkpoints per epoch in the LLM trainer.",
    )

    early_stop: int = schema_utils.IntegerRange(
        default=-1,
        min=-1,
        description=(
            "Number of consecutive rounds of evaluation without any improvement on the `validation_metric` that "
            "triggers training to stop. Can be set to -1, which disables early stopping entirely."
        ),
    )

    eval_batch_size: int = schema_utils.PositiveInteger(
        default=2,
        description="Batch size used for evaluation in the LLM trainer.",
    )

    evaluate_training_set: bool = schema_utils.Boolean(
        default=False,
        description="Whether to evaluate the training set in the LLM trainer. Note: this operation may be slow.",
    )


@DeveloperAPI
@register_llm_trainer_schema("none")
class InferenceOnlyTrainerConfig(LLMTrainerConfig):
    """Dataclass that configures most of the hyperparameters used for zero-shot / few-shot LLM model training."""

    # Required for lookup during trainer initialization
    type: str = schema_utils.ProtectedString(
        "none",
        description="The type of trainer used to train the model. ",
        parameter_metadata=TRAINER_METADATA[MODEL_LLM]["type"],
    )

    def can_tune_batch_size(self) -> bool:
        return False


@DeveloperAPI
@register_llm_trainer_schema("finetune")
class FineTuneTrainerConfig(ECDTrainerConfig):
    """Dataclass that configures most of the hyperparameters used for fine-tuning LLM model training."""

    # Required for lookup during trainer initialization
    type: str = schema_utils.ProtectedString("finetune")

    base_learning_rate: float = schema_utils.NonNegativeFloat(
        default=0.0,
        description="Base learning rate used for training in the LLM trainer.",
    )

    batch_size: int | str | None = schema_utils.OneOfOptionsField(
        default=1,
        allow_none=False,
        description=(
            "The number of training examples utilized in one training step of the model. If `auto`, the "
            "batch size that maximized training throughput (samples / sec) will be used."
        ),
        field_options=[
            schema_utils.PositiveInteger(default=1, description="", allow_none=False),
            schema_utils.StringOptions(options=["auto"], default="auto", allow_none=False),
        ],
    )

    eval_batch_size: int | str | None = schema_utils.OneOfOptionsField(
        default=2,
        allow_none=True,
        description=(
            "Size of batch to pass to the model for evaluation. If it is `0` or `None`, the same value of `batch_size` "
            "is used. This is useful to speedup evaluation with a much bigger batch size than training, if enough "
            "memory is available. If `auto`, the biggest batch size (power of 2) that can fit in memory will be used."
        ),
        field_options=[
            schema_utils.PositiveInteger(default=2, description="", allow_none=False),
            schema_utils.StringOptions(options=["auto"], default="auto", allow_none=False),
        ],
    )

    packing: bool = schema_utils.Boolean(
        default=False,
        description=(
            "Enable sequence packing for LLM training. Packs multiple short sequences into "
            "a single batch entry with block-diagonal attention masks to prevent cross-sequence "
            "attention. Typically provides 2-4x training throughput improvement by eliminating "
            "wasted computation on pad tokens."
        ),
    )

    packing_max_sequences_per_pack: int = schema_utils.PositiveInteger(
        default=8,
        description="Maximum number of sequences to pack into a single batch entry.",
    )


@DeveloperAPI
@register_llm_trainer_schema("dpo")
class DPOTrainerConfig(FineTuneTrainerConfig):
    """Configuration for Direct Preference Optimization (DPO) training.

    DPO trains a model to prefer chosen completions over rejected ones without a separate reward model. Based on
    Rafailov et al., NeurIPS 2023.

    The output feature is the chosen response; `rejected_column` names the column with the rejected one.
    """

    type: str = schema_utils.ProtectedString("dpo")

    dpo_beta: float = schema_utils.FloatRange(
        default=0.1,
        min=0,
        min_inclusive=False,
        description=(
            "Temperature parameter for DPO loss. Controls how much the policy "
            "can deviate from the reference model. Higher values keep the policy "
            "closer to the reference. Typical range: 0.05 to 0.5."
        ),
    )

    dpo_loss_type: str = schema_utils.StringOptions(
        options=["sigmoid", "ipo"],
        default="sigmoid",
        allow_none=False,
        description=(
            "DPO loss variant. 'sigmoid' is the standard DPO loss. "
            "'ipo' is Identity Preference Optimization, a squared loss that pushes the average per-token margin over "
            "the reference model towards 1 / (2 * dpo_beta)."
        ),
    )

    dpo_label_smoothing: float = schema_utils.FloatRange(
        default=0.0,
        min=0.0,
        max=0.5,
        description="Label smoothing for DPO preference targets. 0 means no smoothing.",
    )

    rejected_column: str = schema_utils.String(
        default="rejected",
        description="Name of the dataset column with the rejected response to each prompt.",
    )


@DeveloperAPI
@register_llm_trainer_schema("kto")
class KTOTrainerConfig(FineTuneTrainerConfig):
    """Kahneman-Tversky Optimization (Ethayarajh et al., 2024).

    Learns from unpaired feedback: the output feature is a response, `label_column` says whether it is desirable.
    """

    type: str = schema_utils.ProtectedString("kto")

    batch_size: int | str | None = schema_utils.OneOfOptionsField(
        default=2,
        allow_none=False,
        description=(
            "The number of training examples utilized in one training step of the model. KTO needs at least 2, because "
            "it estimates a KL divergence by pairing each prompt with the response of another example of the batch. If "
            "`auto`, the batch size that maximized training throughput (samples / sec) will be used."
        ),
        field_options=[
            schema_utils.PositiveInteger(default=2, description="", allow_none=False),
            schema_utils.StringOptions(options=["auto"], default="auto", allow_none=False),
        ],
    )

    kto_beta: float = schema_utils.FloatRange(
        default=0.1,
        min=0,
        min_inclusive=False,
        description="KTO temperature parameter. Higher values keep the policy closer to the reference model.",
    )

    kto_desirable_weight: float = schema_utils.NonNegativeFloat(
        default=1.0,
        description="Weight of the loss on desirable responses. Raise it when they are the minority.",
    )

    kto_undesirable_weight: float = schema_utils.NonNegativeFloat(
        default=1.0,
        description="Weight of the loss on undesirable responses. Raise it when they are the minority.",
    )

    label_column: str = schema_utils.String(
        default="label",
        description=(
            "Name of the dataset column that says whether each response is desirable, with boolean values "
            "(true/false, 1/0, yes/no)."
        ),
    )


@DeveloperAPI
@register_llm_trainer_schema("orpo")
class ORPOTrainerConfig(FineTuneTrainerConfig):
    """Odds Ratio Preference Optimization (Hong et al., 2024).

    The output feature is the chosen response; `rejected_column` names the column with the rejected one.
    """

    type: str = schema_utils.ProtectedString("orpo")

    orpo_beta: float = schema_utils.NonNegativeFloat(
        default=0.1,
        description="Weight of the odds ratio term, added to the supervised loss on the chosen response.",
    )

    rejected_column: str = schema_utils.String(
        default="rejected",
        description="Name of the dataset column with the rejected response to each prompt.",
    )


@DeveloperAPI
@register_llm_trainer_schema("grpo")
class GRPOTrainerConfig(FineTuneTrainerConfig):
    """Group Relative Policy Optimization (Shao et al., 2024, DeepSeek-R1)."""

    type: str = schema_utils.ProtectedString("grpo")
    grpo_beta: float = schema_utils.Float(default=0.04, description="KL penalty coefficient.")
    grpo_epsilon: float = schema_utils.FloatRange(default=0.2, min=0.0, max=1.0, description="PPO clipping parameter.")
    grpo_num_generations: int = schema_utils.PositiveInteger(
        default=4, description="Completions to generate per prompt."
    )
    grpo_reward_function: str | None = schema_utils.String(
        default=None,
        allow_none=True,
        description=(
            "Import path of the reward function, as `package.module:function` (`__main__:function` works for a "
            "function defined in the script that starts training). It is called once per generated completion as "
            "`function(prompt, completion, reference) -> float`, where `reference` is the row's output feature "
            "value, e.g. the expected answer. Required for GRPO."
        ),
    )


@DeveloperAPI
def get_model_type_jsonschema(model_type: str = MODEL_ECD):
    if model_type == MODEL_LLM:
        enum = [MODEL_LLM]
    else:
        enum = [MODEL_ECD]

    return {
        "type": "string",
        "enum": enum,
        "default": MODEL_ECD,
        "title": "model_type",
        "description": "Select the model type.",
    }


@DeveloperAPI
def get_trainer_jsonschema(model_type: str):
    trainer_cls = trainer_schema_registry[model_type]
    props = schema_utils.unload_jsonschema_from_config_class(trainer_cls)["properties"]

    return {
        "type": "object",
        "properties": props,
        "title": "trainer_options",
        "additionalProperties": False,
        "description": "Schema for trainer determined by Model Type",
    }


@DeveloperAPI
class ECDTrainerField(schema_utils.NestedConfigField):
    def __init__(self):
        super().__init__(ECDTrainerConfig)

    def _jsonschema_type_mapping(self):
        return get_trainer_jsonschema(MODEL_ECD)


@DeveloperAPI
def get_llm_trainer_conds():
    """Returns a JSON schema of conditionals to validate against adapter types."""
    conds = []
    for trainer in _llm_trainer_schema_registry:
        trainer_cls = _llm_trainer_schema_registry[trainer]
        other_props = schema_utils.unload_jsonschema_from_config_class(trainer_cls)["properties"]
        schema_utils.remove_duplicate_fields(other_props)
        preproc_cond = schema_utils.create_cond(
            {"type": trainer},
            other_props,
        )
        conds.append(preproc_cond)
    return conds


@DeveloperAPI
def LLMTrainerDataclassField(default="none", description=""):
    class LLMTrainerSelection(schema_utils.TypeSelection):
        def __init__(self):
            super().__init__(
                registry=_llm_trainer_schema_registry,
                default_value=default,
                description=description,
            )

        def get_schema_from_registry(self, key: str) -> type[schema_utils.LudwigBaseConfig]:
            return get_llm_trainer_cls(key)

        def _jsonschema_type_mapping(self):
            return {
                "type": "object",
                "properties": {
                    "type": {
                        "type": "string",
                        "enum": list(_llm_trainer_schema_registry.keys()),
                        "default": default,
                        "description": "The type of LLM trainer to use",
                    },
                },
                "title": "llm_trainer_options",
                "allOf": get_llm_trainer_conds(),
                "required": ["type"],
                "description": description,
            }

    return LLMTrainerSelection().get_default_field()
