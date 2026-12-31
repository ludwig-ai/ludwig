import logging
import os
import platform
import tempfile
from pathlib import PurePosixPath
from urllib.parse import quote

import pytest

from ludwig.utils.fs_utils import (
    get_bytes_obj_from_path,
    get_fs_and_path,
    list_file_names_in_directory,
    makedirs,
    open_file,
    path_exists,
    safe_move_directory,
    to_url,
)

logger = logging.getLogger(__name__)
not_on_windows = pytest.mark.skipif(platform.system() == "Windows", reason="Not allowed in names on Windows.")


def create_file(url):
    _, path = get_fs_and_path(url)
    logger.info(f"saving url '{url}' to path '{path}'")
    with tempfile.TemporaryDirectory() as tmpdir:
        file_path = os.path.join(tmpdir, path)
        os.makedirs(os.path.dirname(file_path))
        with open(file_path, "w"):
            return path


@pytest.mark.filesystem
def test_get_fs_and_path_simple():
    assert create_file("http://a/b.jpg") == os.path.join("a", "b.jpg")


@pytest.mark.filesystem
def test_get_fs_and_path_query_string():
    assert create_file("http://a/b.jpg?c=d") == os.path.join("a", "b.jpg")


@pytest.mark.filesystem
def test_get_fs_and_path_decode():
    assert create_file("http://a//b%20c.jpg") == os.path.join("a", "b c.jpg")


@pytest.mark.filesystem
@pytest.mark.parametrize("name", ["run #1", "a%20b", "100%25", "a;b", pytest.param("a?b", marks=not_on_windows)])
def test_local_paths_with_special_characters(tmp_path, name: str):
    directory = tmp_path / name
    makedirs(str(directory))
    path = directory / f"{name}.csv"
    with open_file(str(path), "w") as f:
        f.write(name)

    assert path.read_text() == name
    assert path_exists(str(path))
    assert get_fs_and_path(str(path))[1] == str(path)
    # The special characters are escaped in URLs.
    with open_file(to_url(str(path)), "r") as f:
        assert f.read() == name


@pytest.mark.filesystem
@pytest.mark.parametrize("path", ["D:/data/a.csv", "data/a.csv", "/data/a.csv"])
def test_get_fs_and_path_keeps_local_paths(path: str):
    assert get_fs_and_path(path)[1] == os.fspath(PurePosixPath(path))


@pytest.mark.filesystem
def test_get_fs_and_path_unicode():
    assert create_file("http://a/æ.jpg") == "a/æ.jpg"


@pytest.mark.filesystem
@pytest.mark.skipif(platform.system() == "Windows", reason="Skipping if windows.")
def test_get_fs_and_path_invalid_linux():
    invalid_chars = {
        "\x00": ValueError,
        "/": FileExistsError,
    }
    for c, e in invalid_chars.items():
        url = f"http://a/{quote(c)}"
        with pytest.raises(e):
            create_file(url)


@pytest.mark.filesystem
@pytest.mark.skipif(platform.system() != "Windows", reason="Skipping if not windows.")
def test_get_fs_and_path_invalid_windows():
    invalid_chars = {
        "\x00": ValueError,
        "\\": FileExistsError,
        "/": OSError,
        ":": OSError,
        "*": OSError,
        "?": OSError,
        '"': OSError,
        "<": OSError,
        ">": OSError,
        "|": OSError,
    }
    for c, e in invalid_chars.items():
        url = f"http://a/{quote(c)}"
        with pytest.raises(e):
            create_file(url)


@pytest.mark.filesystem
def test_safe_move_directory(tmpdir):
    src_dir = os.path.join(tmpdir, "src")
    dst_dir = os.path.join(tmpdir, "dst")

    os.mkdir(src_dir)
    os.mkdir(dst_dir)

    with open(os.path.join(src_dir, "file.txt"), "w") as f:
        f.write("test")

    safe_move_directory(src_dir, dst_dir)

    assert not os.path.exists(src_dir)
    assert os.path.exists(os.path.join(dst_dir, "file.txt"))
    with open(os.path.join(dst_dir, "file.txt")) as f:
        assert f.read() == "test"


@pytest.mark.filesystem
def test_list_file_names_in_directory(tmpdir):
    my_dir = os.path.join(tmpdir, "my_dir")

    os.mkdir(my_dir)

    with open(os.path.join(my_dir, "my_file.txt"), "w") as f:
        f.write("test_0")

    with open(os.path.join(my_dir, "my_other_file.txt"), "w") as f:
        f.write("test_1")

    assert set(list_file_names_in_directory(directory_name=my_dir)) == {"my_file.txt", "my_other_file.txt"}


def test_changed_files_are_read_again(tmp_path):
    path = tmp_path / "photo.png"
    path.write_bytes(b"first")
    assert get_bytes_obj_from_path(str(path)) == b"first"
    path.write_bytes(b"changed")
    assert get_bytes_obj_from_path(str(path)) == b"changed"
    path.unlink()
    assert get_bytes_obj_from_path(str(path)) is None
