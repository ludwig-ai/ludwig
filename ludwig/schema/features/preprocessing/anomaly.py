from ludwig.api_annotations import DeveloperAPI
from ludwig.constants import ANOMALY, DROP_ROW, FILL_WITH_CONST
from ludwig.schema import utils as schema_utils
from ludwig.schema.features.preprocessing.base import BasePreprocessingConfig
from ludwig.schema.features.preprocessing.utils import register_preprocessor

UNLABELED = -1.0


@DeveloperAPI
@register_preprocessor(ANOMALY)
class AnomalyPreprocessingConfig(BasePreprocessingConfig):
    """Configures the labels of an anomaly output feature: 0 (normal), 1 (anomaly) or -1 (unlabeled)."""

    missing_value_strategy: str = schema_utils.StringOptions(
        [FILL_WITH_CONST, DROP_ROW],
        default=FILL_WITH_CONST,
        allow_none=False,
        description="What to do with rows without label. By default, they are kept as unlabeled.",
    )

    fill_value: float = schema_utils.FloatRange(
        default=UNLABELED,
        min=-1,
        max=1,
        description="The label of rows without label if the missing_value_strategy is fill_with_const.",
    )

    computed_fill_value: float = schema_utils.FloatRange(
        default=UNLABELED,
        min=-1,
        max=1,
        description="The internally computed fill value.",
    )
