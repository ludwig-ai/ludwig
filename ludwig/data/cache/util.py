import ludwig
from ludwig.constants import DEFAULTS, INPUT_FEATURES, OUTPUT_FEATURES, PREPROCESSING, PROC_COLUMN, TYPE
from ludwig.data.cache.types import CacheableDataset
from ludwig.types import ModelConfigDict
from ludwig.utils.data_utils import hash_dict
from ludwig.utils.defaults import default_random_seed


def calculate_checksum(
    original_dataset: CacheableDataset,
    config: ModelConfigDict,
    validation_set: CacheableDataset | None = None,
    test_set: CacheableDataset | None = None,
    random_seed: int = default_random_seed,
):
    """Calculates a checksum for a dataset and model config.

    The checksum is used to determine if the dataset and model config have changed since the last time the model was
    trained. If either has changed, a different checksum will be produced which will lead to a cache miss and force
    preprocessing to be performed again.

    Args:
        original_dataset: The whole dataset, or the training set if the splits are separate datasets.
        config: The model config.
        validation_set: The validation set, if it is a separate dataset.
        test_set: The test set, if it is a separate dataset.
        random_seed: The seed used to sample, split and balance the dataset.
    """
    features = config.get(INPUT_FEATURES, []) + config.get(OUTPUT_FEATURES, []) + config.get("features", [])
    info = {
        "ludwig_version": ludwig.globals.LUDWIG_VERSION,
        "dataset_checksum": original_dataset.checksum,
        "random_seed": random_seed,
        "global_preprocessing": config.get(PREPROCESSING, {}),
        "global_defaults": config.get(DEFAULTS, {}),
        # PROC_COLUMN contains both the feature name and the feature hash that is computed
        # based on each feature's preprocessing parameters and the feature's type.
        # creating a sorted list out of the dict because hash_dict requires all values
        # of the dict to be ordered object to ensure the creation fo the same hash
        "feature_proc_columns": sorted({feature[PROC_COLUMN] for feature in features}),
        "feature_types": [feature[TYPE] for feature in features],
        "feature_preprocessing": [feature.get(PREPROCESSING, {}) for feature in features],
    }

    # Only added when present, to keep the checksums of single datasets as they were.
    for split_name, split_dataset in (("validation_checksum", validation_set), ("test_checksum", test_set)):
        if split_dataset is not None:
            info[split_name] = split_dataset.checksum

    # LLM-specific params
    if "prompt" in config:
        info["prompt"] = config["prompt"]

    return hash_dict(info, max_length=None).decode("ascii")
