import hashlib
import json
import logging
import os

from ludwig.constants import CHECKSUM, META, TEST, TRAINING, VALIDATION
from ludwig.data.cache.types import alphanum, CacheableDataset, CacheablePath
from ludwig.data.cache.util import calculate_checksum
from ludwig.data.dataset.base import DatasetManager
from ludwig.utils import data_utils
from ludwig.utils.defaults import default_random_seed
from ludwig.utils.fs_utils import (
    delete,
    get_private_cache_location,
    get_private_temporary_location,
    has_remote_protocol,
    makedirs,
    open_and_replace,
    path_exists,
)

logger = logging.getLogger(__name__)


class DatasetCache:
    def __init__(self, config, checksum, cache_map, dataset_manager, is_usable=True):
        self.config = config
        self.checksum = checksum
        self.cache_map = cache_map
        self.dataset_manager = dataset_manager
        # Whether all workers can read and write the files.
        self.is_usable = is_usable

    def get(self):
        if not self.is_usable:
            return None

        training_set_metadata_fp = self.cache_map[META]
        if not path_exists(training_set_metadata_fp):
            return None

        try:
            cached_training_set_metadata = data_utils.load_json(training_set_metadata_fp)
        except Exception:
            logger.exception(f"Failed to load cached training set metadata at {training_set_metadata_fp}")
            return None

        cached_training_set = self.cache_map[TRAINING] if path_exists(self.cache_map[TRAINING]) else None
        if not cached_training_set:
            logger.warning(f"Failed to load cached training set at {self.cache_map[TRAINING]}")

        cached_validation_set = self.cache_map[VALIDATION] if path_exists(self.cache_map[VALIDATION]) else None
        if not cached_validation_set:
            logger.warning(f"Failed to load cached validation set at {self.cache_map[VALIDATION]}")

        cached_test_set = self.cache_map[TEST] if path_exists(self.cache_map[TEST]) else None
        if not cached_test_set:
            logger.warning(f"Failed to load cached test set at {self.cache_map[TEST]}")

        valid = self.checksum == cached_training_set_metadata.get(CHECKSUM) and cached_training_set is not None

        return valid, cached_training_set_metadata, cached_training_set, cached_test_set, cached_validation_set

    def put(self, training_set, test_set, validation_set, training_set_metadata):
        logger.info(f"Writing preprocessed training set cache to {self.cache_map[TRAINING]}")
        training_set = self.dataset_manager.save(
            self.cache_map[TRAINING],
            training_set,
            self.config,
            training_set_metadata,
            TRAINING,
        )

        if validation_set is not None:
            logger.info(f"Writing preprocessed validation set cache to {self.cache_map[VALIDATION]}")
            validation_set = self.dataset_manager.save(
                self.cache_map[VALIDATION],
                validation_set,
                self.config,
                training_set_metadata,
                VALIDATION,
            )

        if test_set is not None:
            logger.info(f"Writing preprocessed test set cache to {self.cache_map[TEST]}")
            test_set = self.dataset_manager.save(
                self.cache_map[TEST],
                test_set,
                self.config,
                training_set_metadata,
                TEST,
            )

        logger.info(f"Writing train set metadata to {self.cache_map[META]}")
        with open_and_replace(self.cache_map[META], "w") as file:
            json.dump(training_set_metadata, file, cls=data_utils.NumpyEncoder, sort_keys=True, indent=4)

        return training_set, test_set, validation_set, training_set_metadata

    def delete(self):
        for fname in self.cache_map.values():
            if path_exists(fname):
                # Parquet entries in the cache_map can be pointers to directories.
                delete(fname, recursive=True)
                # Also clean up shapes sidecar files (*.shapes.json) written alongside Parquet caches
                if fname.endswith(".parquet"):
                    import os

                    shapes_fp = os.path.splitext(fname)[0] + ".shapes.json"
                    if path_exists(shapes_fp):
                        delete(shapes_fp)

    def get_cached_obj_path(self, cached_obj_name: str) -> str:
        return self.cache_map.get(cached_obj_name)


class PreprocessedDataCache:
    def __init__(
        self,
        dataset_manager: DatasetManager,
        cache_dir: str | None = None,
    ):
        self._dataset_manager = dataset_manager
        self._cache_dir = cache_dir

    def get_dataset_cache(
        self,
        config: dict,
        dataset: CacheableDataset | None = None,
        training_set: CacheableDataset | None = None,
        test_set: CacheableDataset | None = None,
        validation_set: CacheableDataset | None = None,
        random_seed: int = default_random_seed,
    ) -> DatasetCache:
        if dataset is not None:
            key = self.get_cache_key(dataset, config, random_seed=random_seed)
            cache_map = {
                META: self.get_cache_path(dataset, key, META, "json"),
                TRAINING: self.get_cache_path(dataset, key, TRAINING),
                TEST: self.get_cache_path(dataset, key, TEST),
                VALIDATION: self.get_cache_path(dataset, key, VALIDATION),
            }
            return DatasetCache(config, key, cache_map, self._dataset_manager, self.is_usable(cache_map[META]))
        else:
            key = self.get_cache_key(training_set, config, validation_set, test_set, random_seed)
            cache_map = {
                META: self.get_cache_path(training_set, key, META, "json"),
                TRAINING: self.get_cache_path(training_set, key, TRAINING),
                TEST: self.get_cache_path(test_set, key, TEST),
                VALIDATION: self.get_cache_path(validation_set, key, VALIDATION),
            }
            return DatasetCache(config, key, cache_map, self._dataset_manager, self.is_usable(cache_map[META]))

    def get_cache_key(
        self,
        dataset: CacheableDataset,
        config: dict,
        validation_set: CacheableDataset | None = None,
        test_set: CacheableDataset | None = None,
        random_seed: int = default_random_seed,
    ) -> str:
        return calculate_checksum(dataset, config, validation_set, test_set, random_seed)

    def get_cache_path(self, dataset: CacheableDataset | None, key: str, tag: str, ext: str | None = None) -> str:
        if self._cache_dir is None and dataset is not None:
            # Use the input dataset filename (minus the extension) as the cache path
            stem = dataset.get_cache_path()
        else:
            # To avoid collisions across different directories, we use the unique checksum
            # as the cache path
            stem = alphanum(key)

        ext = ext or self.data_format
        cache_fname = f"{stem}.{tag}.{ext}"
        return os.path.join(self.get_cache_directory(dataset), cache_fname)

    def get_cache_directory(self, dataset: CacheableDataset | None) -> str:
        """Returns where the preprocessed splits of a dataset are cached.

        Cached files are trusted, so others must not be able to write them. Without a configured directory, those of a
        local dataset are in a directory of the user, because the one of the dataset can be shared.

        Args:
            dataset: The dataset, or `None` for a split that is missing.

        Example:
            >>> LocalBackend().cache.get_cache_directory(wrap("/shared/loans.csv"))  # doctest: +SKIP
            '/home/ada/.ludwig_cache/private-1000/preprocessed/shared-3f1c9a...'
        """
        if self._cache_dir is not None:
            return self._cache_dir
        if isinstance(dataset, CacheablePath):
            return self._get_default_directory(dataset.path)
        # Dataframes are preprocessed again every time.
        return get_private_temporary_location()

    @staticmethod
    def _get_default_directory(dataset_path: str) -> str:
        dataset_directory = os.path.dirname(dataset_path)
        if has_remote_protocol(dataset_path):
            return dataset_directory
        # Datasets with the same name in other directories need other files.
        dataset_directory = os.path.realpath(dataset_directory)
        digest = hashlib.sha256(dataset_directory.encode()).hexdigest()[:16]
        name = f"{alphanum(os.path.basename(dataset_directory))[:64]}-{digest}"
        directory = os.path.join(get_private_cache_location(), "preprocessed", name)
        os.makedirs(directory, exist_ok=True)
        return directory

    def is_usable(self, path: str) -> bool:
        """Whether all workers can read and write a file of the cache.

        Args:
            path: Path of the file.

        Example:
            >>> LocalBackend().cache.is_usable("/home/ada/.ludwig_cache/loans.meta.json")  # doctest: +SKIP
            True
        """
        if self._cache_dir is not None or has_remote_protocol(path) or not self._dataset_manager.has_remote_workers():
            return True
        logger.warning(
            "Not caching the preprocessed data, because other nodes of the cluster cannot read it. Set `cache_dir` in "
            "the backend config to a directory that all nodes can read, and that only trusted users can write to."
        )
        return False

    def create_directory(self) -> None:
        """Create the configured cache directory if it is missing.

        Object stores have no directories, and creating a bucket needs permissions that writing to it does not.

        Example:
            >>> LocalBackend(cache_dir="/data/cache").cache.create_directory()  # doctest: +SKIP
        """
        if self._cache_dir is not None and not has_remote_protocol(self._cache_dir):
            makedirs(self._cache_dir, exist_ok=True)

    def get_split_path(self, dataset_path: str) -> str:
        """Return where the splits of a dataset file are written: the cache directory, or next to the dataset.

        This file is for the user, for example for `ludwig visualize --split_file`. Ludwig does not read it by itself.

        Args:
            dataset_path: Path of the dataset.

        Example:
            >>> LocalBackend(cache_dir="/data/cache").cache.get_split_path("/shared/loans.csv")  # doctest: +SKIP
            '/data/cache/loans.split.parquet'
        """
        split_path = data_utils.get_split_path(dataset_path)
        if self._cache_dir is None:
            return split_path
        return os.path.join(self._cache_dir, os.path.basename(split_path))

    def can_cache(self, skip_save_processed_input: bool) -> bool:
        return self._dataset_manager.can_cache(skip_save_processed_input)

    @property
    def data_format(self) -> str:
        return self._dataset_manager.data_format
