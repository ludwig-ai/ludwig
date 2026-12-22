"""Data handling for the LLM trainers that learn from preferences (DPO, ORPO, KTO).

An LLM has one input feature, the prompt, and one output feature, the response. These trainers need one more column of
the dataset, named in the trainer config:

- DPO and ORPO: ``rejected_column``, a worse response to the same prompt. The output feature is the chosen one.
- KTO: ``label_column``, whether the response is desirable.

The column is not a feature of the model, but it is preprocessed, split and cached like one: ``get_preference_features``
describes it as a feature config that preprocessing adds to the ones of the model.
"""

import copy
from collections.abc import Iterable, MutableMapping
from typing import TYPE_CHECKING

from ludwig.constants import (
    BINARY,
    COLUMN,
    LLM_PREFERENCE_TRAINER_TYPES,
    MODEL_LLM,
    MODEL_TYPE,
    NAME,
    OUTPUT_FEATURES,
    PREPROCESSING,
    PROC_COLUMN,
    TEXT,
    TRAINER,
    TYPE,
)
from ludwig.schema.features.preprocessing.binary import BinaryOutputPreprocessingConfig
from ludwig.types import FeatureConfigDict, ModelConfigDict
from ludwig.utils import strings_utils
from ludwig.utils.data_utils import get_sanitized_feature_name
from ludwig.utils.types import Series

if TYPE_CHECKING:
    from ludwig.data.dataframe.base import DataFrameEngine


def get_preference_features(config: ModelConfigDict) -> list[FeatureConfigDict]:
    """Describes the preference column of a DPO, ORPO or KTO config as a feature to preprocess.

    A rejected response is preprocessed exactly like the chosen one, a KTO label like a binary output feature.

    Args:
        config: Complete model config, i.e. ``ModelConfig.to_dict()``.

    Returns:
        A list with one feature config, or an empty list if the config does not use a preference trainer.

    Example:
        >>> config = ModelConfig.from_dict({..., "trainer": {"type": "dpo", "rejected_column": "worse"}}).to_dict()
        >>> [feature["column"] for feature in get_preference_features(config)]
        ['worse']
    """
    trainer = config.get(TRAINER) or {}
    if config.get(MODEL_TYPE) != MODEL_LLM or trainer.get(TYPE) not in LLM_PREFERENCE_TRAINER_TYPES:
        return []

    response_feature = config[OUTPUT_FEATURES][0]
    if trainer[TYPE] == "kto":
        name = get_sanitized_feature_name(trainer["label_column"])
        feature_type = BINARY
        preprocessing = BinaryOutputPreprocessingConfig().to_dict()
    else:
        name = get_sanitized_feature_name(trainer["rejected_column"])
        feature_type = TEXT
        preprocessing = copy.deepcopy(response_feature[PREPROCESSING])

    return [
        {
            NAME: name,
            COLUMN: name,
            TYPE: feature_type,
            PREPROCESSING: preprocessing,
            # Derived from the response's column rather than from a hash of the preprocessing above: training updates
            # the preprocessing in the config, and the trainer must still find the column.
            PROC_COLUMN: f"{name}_for_{response_feature[PROC_COLUMN]}",
        }
    ]


def check_preference_columns(config: ModelConfigDict, columns: Iterable[str]) -> None:
    """Raises if the dataset lacks the column a preference trainer learns from.

    Args:
        config: Complete model config.
        columns: Column names of the dataset, sanitized.

    Raises:
        ValueError: If the column is missing.

    Example:
        >>> check_preference_columns(dpo_config, ["prompt", "chosen"])
        Traceback (most recent call last):
        ValueError: The DPO trainer needs the column `rejected` (`trainer.rejected_column`), ...
    """
    columns = list(columns)
    for feature in get_preference_features(config):
        if feature[COLUMN] in columns:
            continue
        trainer_type = config[TRAINER][TYPE]
        parameter, meaning = (
            ("label_column", "whether each response is desirable")
            if trainer_type == "kto"
            else ("rejected_column", "the rejected response to each prompt")
        )
        raise ValueError(
            f"The {trainer_type.upper()} trainer needs the column `{feature[COLUMN]}` (`trainer.{parameter}`), "
            f"{meaning}, but the dataset only has the columns {columns}."
        )


def parse_preference_labels(
    config: ModelConfigDict, dataset_columns: MutableMapping[str, Series], df_engine: "DataFrameEngine"
) -> None:
    """Replaces the values of a KTO label column by booleans, in place.

    Binary features map two unknown values to true and false in alphabetical order, and any number but 0 to true. For
    a label that would silently train towards the undesirable responses ("bad"/"good", or -1/1), so only accept values
    whose meaning is certain.

    Args:
        config: Complete model config. Nothing happens unless it uses the KTO trainer.
        dataset_columns: Column name -> values.
        df_engine: Engine that owns the columns.

    Raises:
        ValueError: If a label is neither missing nor a conventional boolean.

    Example:
        >>> columns = {"label": pd.Series(["yes", "no", 1])}
        >>> parse_preference_labels(kto_config, columns, LOCAL_BACKEND.df_engine)
        >>> columns["label"].tolist()
        [True, False, True]
    """
    for feature in get_preference_features(config):
        if feature[TYPE] != BINARY or feature[COLUMN] not in dataset_columns:
            continue
        labels = dataset_columns[feature[COLUMN]].astype(object)
        distinct_labels = df_engine.compute(labels.dropna().drop_duplicates()).tolist()
        unknown_labels = [label for label in distinct_labels if not strings_utils.are_conventional_bools([label])]
        if unknown_labels:
            raise ValueError(
                f"The KTO label column `{feature[COLUMN]}` must hold booleans (true/false, 1/0, yes/no), "
                f"found: {unknown_labels[:10]}."
            )
        boolean_labels = {label: strings_utils.str2bool(str(label)) for label in distinct_labels}
        # Missing labels are not in the dict: they stay missing, so that their rows are dropped.
        dataset_columns[feature[COLUMN]] = df_engine.map_objects(labels, boolean_labels.get)
