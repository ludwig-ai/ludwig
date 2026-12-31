"""Lazy media column utilities for Ludwig's preprocessing pipeline.

``LazyColumn`` wraps an array of file paths together with a per-sample decode
function.  It exposes the same ``__getitem__`` / ``__len__`` interface as a
numpy array, so ``PandasDataset.get()`` works transparently — callers never
need to know whether data was decoded eagerly or lazily.

Decoding happens inside a ``ThreadPoolExecutor`` at batch-slice time, which
means:

* Only ``batch_size`` samples are ever in memory simultaneously.
* CPU decode runs in parallel with GPU forward pass (pipeline overlap).
* Throughput matches the existing eager ``read_binary_files`` path because
  both use the same thread-pool approach.
"""

from __future__ import annotations

import hashlib
import os
import threading
import uuid
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, NamedTuple

import numpy as np

from ludwig.utils.fs_utils import open_and_replace

# Cap at 16 workers; beyond this point thread-switching overhead dominates
# for typical audio/image decode workloads.
_DEFAULT_MAX_WORKERS = min(16, (os.cpu_count() or 4) + 4)


class LazyColumn:
    """Array-like wrapper that decodes file paths on demand per batch.

    Decoding runs in a ``ThreadPoolExecutor`` at batch-slice time, keeping peak
    memory bounded to ``batch_size`` samples at any one time.  The thread pool
    overlaps with the GPU forward pass when ``RandomAccessBatcher`` prefetch is
    enabled.

    .. warning::
        For audio FBANK features, each ``decode_fn`` call already spawns PyTorch's
        internal thread pool.  Creating many ``LazyColumn`` workers in parallel will
        over-subscribe CPUs (up to 5× slowdown).  ``PandasDataset._init_lazy_columns``
        caps ``max_workers`` at ``cpu_count // torch_num_threads`` for this case.

    Parameters
    ----------
    paths:
        1-D array (or list) of file paths (strings) or raw bytes objects.
    decode_fn:
        Callable that takes a single path/bytes and returns a numpy array.
        Must be thread-safe (stateless or using only thread-local state).
    max_workers:
        Number of threads to use for parallel decode.  Defaults to
        ``min(16, cpu_count + 4)`` to match Python's ThreadPoolExecutor
        default policy.
    """

    def __init__(
        self,
        paths: np.ndarray | list,
        decode_fn: Callable[[str], np.ndarray],
        max_workers: int = _DEFAULT_MAX_WORKERS,
    ) -> None:
        self._paths = np.asarray(paths, dtype=object)
        self._decode_fn = decode_fn
        self._max_workers = max_workers

    # ------------------------------------------------------------------
    # numpy-compatible interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._paths)

    def __getitem__(self, indices) -> np.ndarray:
        """Decode the requested samples in parallel and return a numpy array.

        ``indices`` may be an integer, a list of ints, a numpy integer array,
        a boolean mask, or a Python ``slice`` — matching numpy semantics.
        """
        selected = self._paths[indices]

        # Scalar index (int or 0-d array) → wrap so map always sees an iterable
        scalar = isinstance(indices, (int, np.integer)) or (isinstance(selected, np.ndarray) and selected.ndim == 0)
        if scalar:
            selected = np.array([selected], dtype=object)

        paths_list = selected.tolist()

        with ThreadPoolExecutor(max_workers=min(self._max_workers, len(paths_list))) as executor:
            decoded = list(executor.map(self._decode_fn, paths_list))

        result = np.stack(decoded)
        if scalar:
            return result[0]
        return result

    @property
    def dtype(self):
        return object  # paths are strings; callers that check dtype see 'object'

    @property
    def shape(self):
        # Only the batch dimension is known; sample shape requires a decode.
        return (len(self._paths),)

    def __repr__(self) -> str:
        return f"LazyColumn(n={len(self._paths)}, decode_fn={self._decode_fn.__name__!r})"


def _select(paths: np.ndarray, indices) -> tuple[list, list, bool]:
    """Normalise any index type to ``(paths_list, int_indices_list, is_scalar)``."""
    scalar = isinstance(indices, (int, np.integer))
    if not scalar and isinstance(indices, np.ndarray) and indices.ndim == 0:
        scalar = True

    if scalar:
        idx = int(indices)
        return [paths[idx]], [idx], True

    if isinstance(indices, slice):
        int_indices = list(range(*indices.indices(len(paths))))
    elif isinstance(indices, np.ndarray) and indices.dtype == bool:
        int_indices = list(np.where(indices)[0])
    elif isinstance(indices, np.ndarray):
        int_indices = indices.tolist()
    else:
        int_indices = list(indices)

    return [paths[i] for i in int_indices], int_indices, False


class CachedLazyColumn:
    """Like :class:`LazyColumn`, but writes decoded arrays to a numpy memmap for reuse.

    **First pass (epoch 1):** behaves identically to :class:`LazyColumn` — decodes via
    ``ThreadPoolExecutor`` — but also writes each decoded sample to a ``np.memmap`` file.
    A per-sample boolean array tracks which indices have been written.  When every sample
    has been written, the memmap is flushed and an empty ``.done`` sentinel file is created
    next to the memmap.

    **Subsequent passes (epoch 2+):** ``is_fully_cached()`` returns ``True`` and
    ``__getitem__`` reads directly from the memmap (~0.1 ms/batch), bypassing the thread
    pool entirely.  ``RandomAccessBatcher.set_epoch`` detects this via
    ``dataset.is_fully_cached()`` and automatically disables prefetch.

    If the ``.done`` file already exists when the object is constructed (e.g. a resumed
    run), the memmap is opened in read-only mode immediately — no decode occurs at all.

    Parameters
    ----------
    paths:
        1-D array or list of file paths.
    decode_fn:
        Callable ``path -> np.ndarray`` (same contract as :class:`LazyColumn`).
    cache_path:
        Full path for the memmap file (e.g. ``/data/audio_proc_decoded_n1000_8_23_f32.npy``).
    sample_shape:
        Shape of a single decoded sample, e.g. ``(max_length, feature_dim)``.
    dtype:
        Element dtype for the memmap. Default ``np.float32``.
    max_workers:
        Thread-pool size for parallel decode on cache-miss. Default ``_DEFAULT_MAX_WORKERS``.
    """

    def __init__(
        self,
        paths: np.ndarray | list,
        decode_fn: Callable[[str], np.ndarray],
        cache_path: str,
        sample_shape: tuple,
        dtype=np.float32,
        max_workers: int = _DEFAULT_MAX_WORKERS,
    ) -> None:
        self._paths = np.asarray(paths, dtype=object)
        self._decode_fn = decode_fn
        self._cache_path = cache_path
        self._done_path = cache_path + ".done"
        self._sample_shape = sample_shape
        self._dtype = dtype
        self._max_workers = max_workers
        self._n = len(self._paths)
        self._written = np.zeros(self._n, dtype=bool)
        self._lock = threading.Lock()
        self._memmap = None
        self._fully_cached = os.path.exists(self._done_path)
        if self._fully_cached:
            self._written[:] = True
            self._memmap = np.memmap(cache_path, dtype=dtype, mode="r", shape=(self._n, *sample_shape))

    # ------------------------------------------------------------------
    # numpy-compatible interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, indices) -> np.ndarray:
        _, int_indices, scalar = _select(self._paths, indices)

        if self._fully_cached:
            result = np.array(self._memmap[int_indices])
            return result[0] if scalar else result

        # Decode any samples not yet in the cache.
        need_decode = [i for i in int_indices if not self._written[i]]

        if need_decode:
            paths_list = [self._paths[i] for i in need_decode]
            with ThreadPoolExecutor(max_workers=min(self._max_workers, len(paths_list))) as ex:
                decoded = list(ex.map(self._decode_fn, paths_list))

            with self._lock:
                if self._memmap is None:
                    os.makedirs(os.path.dirname(self._cache_path) or ".", exist_ok=True)
                    # Another run can use the cache path at the same time, and it can be a link to another file.
                    partial_path = os.path.join(os.path.dirname(self._cache_path), f".{uuid.uuid4().hex}.tmp")
                    with open(partial_path, "xb+") as file:
                        self._memmap = np.memmap(
                            file, dtype=self._dtype, mode="w+", shape=(self._n, *self._sample_shape)
                        )
                    self._partial_path = partial_path
                    self._remove_partial_file = weakref.finalize(self, Path(partial_path).unlink, missing_ok=True)
                for i, arr in zip(need_decode, decoded):
                    if not self._written[i]:
                        self._memmap[i] = arr
                        self._written[i] = True

                if self._written.all() and not self._fully_cached:
                    self._memmap.flush()
                    os.replace(self._partial_path, self._cache_path)
                    self._remove_partial_file.detach()
                    with open_and_replace(self._done_path):
                        pass
                    self._fully_cached = True

        result = np.array(self._memmap[int_indices])
        return result[0] if scalar else result

    @property
    def dtype(self):
        return object

    @property
    def shape(self):
        return (self._n,)

    def is_fully_cached(self) -> bool:
        """Return True once every sample has been decoded and written to the memmap."""
        return self._fully_cached

    def __repr__(self) -> str:
        return f"CachedLazyColumn(n={self._n}, cached={self._fully_cached})"


def is_lazy_column(col) -> bool:
    """Return True if *col* is a ``LazyColumn`` or ``CachedLazyColumn`` instance."""
    return isinstance(col, (LazyColumn, CachedLazyColumn))


def is_cached_lazy_column(col) -> bool:
    """Return True if *col* is a ``CachedLazyColumn`` instance."""
    return isinstance(col, CachedLazyColumn)


class UndecodableFile(NamedTuple):
    """A media file that cannot be used for training, and the row of the dataset split that refers to it."""

    row: int
    path: str
    reason: str


def find_undecodable_files(column: LazyColumn | CachedLazyColumn) -> list[UndecodableFile]:
    """Decode all files of a lazy column, without keeping them, and return those that fail.

    Files that cannot be read count as failures here, whereas training replaces them with a default. Files are decoded
    even if their column is fully cached, because the cache can contain such defaults.

    Args:
        column: The column to check. Its decode function must accept ``strict=True``.

    Returns:
        The files that cannot be decoded, in the order of the rows.

    Example:
        >>> find_undecodable_files(dataset.dataset["photo_a1b2"])  # doctest: +SKIP
        [UndecodableFile(row=3, path='/data/3.png', reason='ValueError: The file cannot be read.')]
    """

    def get_failure(path) -> str | None:
        try:
            column._decode_fn(path, strict=True)
        except Exception as error:
            return f"{type(error).__name__}: {error}"
        return None

    with ThreadPoolExecutor(max_workers=column._max_workers) as executor:
        failures = list(executor.map(get_failure, column._paths))
    return [
        UndecodableFile(row, str(column._paths[row]), reason)
        for row, reason in enumerate(failures)
        if reason is not None
    ]


def cache_media_file(
    cache_dir: Path, feature_name: str, contents: list[bytes], suffix: str, write: Callable[[str], object]
) -> str:
    """Write a media file to the cache, under a name made of its contents, unless it is there already.

    Names must not depend on the position in the dataset: another dataset with a feature of the same name would then
    get the files of the first one.

    Args:
        cache_dir: Existing directory of the feature.
        feature_name: Prefix of the file name.
        contents: What identifies the file, such as its samples and their shape.
        suffix: Extension of the file.
        write: Writes the file to the path it is given.

    Returns:
        The path of the file.

    Example:
        >>> cache_media_file(cache_dir, "photo", [image.tobytes()], ".png", image.save)  # doctest: +SKIP
        '/home/user/.cache/ludwig/lazy_media/photo/photo_3f0a.png'
    """
    digest = hashlib.sha256()
    for part in contents:
        digest.update(len(part).to_bytes(8, "big"))
        digest.update(part)
    path = cache_dir / f"{feature_name}_{digest.hexdigest()[:40]}{suffix}"
    if not path.is_file():
        # A process that stops while it writes must not leave half a file under the final name.
        # Files of `tempfile` could not be read by the other users of a shared directory.
        temporary_path = cache_dir / f"{uuid.uuid4().hex}{suffix}"
        try:
            write(str(temporary_path))
            os.replace(temporary_path, path)
        except BaseException:
            temporary_path.unlink(missing_ok=True)
            raise
    return str(path)


def get_default_lazy_cache_dir() -> Path:
    """Return the root directory used for lazy media caches.

    Creates ``~/.cache/ludwig/lazy_media/`` on first call if it does not
    already exist.  All per-feature subdirectories are nested inside this root.

    Returns
    -------
    Path
        Absolute path to the root cache directory.
    """
    cache_root = Path.home() / ".cache" / "ludwig" / "lazy_media"
    cache_root.mkdir(parents=True, exist_ok=True)
    return cache_root


def resolve_lazy_cache_dir(cache_dir_param: str | None, feature_name: str) -> Path:
    """Resolve and create the per-feature lazy cache directory.

    If *cache_dir_param* is given, it is used as the parent directory and
    *feature_name* is appended as a subdirectory.  When *cache_dir_param* is
    ``None``, the default root returned by :func:`get_default_lazy_cache_dir`
    is used instead.

    Parameters
    ----------
    cache_dir_param:
        Explicit cache directory string from the preprocessing config, or
        ``None`` to use the default location.
    feature_name:
        Name of the Ludwig feature (e.g. ``"audio"`` or ``"image"``).  Used as
        the leaf directory name so that multiple features do not share a cache.

    Returns
    -------
    Path
        Absolute path to the per-feature cache directory.  The directory is
        guaranteed to exist after this call.

    Examples
    --------
    >>> resolve_lazy_cache_dir(None, "my_audio")
    PosixPath('/home/user/.cache/ludwig/lazy_media/my_audio')
    >>> resolve_lazy_cache_dir("/tmp/my_cache", "my_image")
    PosixPath('/tmp/my_cache/my_image')
    """
    if cache_dir_param is not None:
        feature_cache_dir = Path(cache_dir_param) / feature_name
    else:
        feature_cache_dir = get_default_lazy_cache_dir() / feature_name
    feature_cache_dir.mkdir(parents=True, exist_ok=True)
    return feature_cache_dir
