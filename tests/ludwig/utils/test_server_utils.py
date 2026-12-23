import json

import numpy as np
import pytest

from ludwig.utils.server_utils import deserialize_payload, json_media_error, NumpyJSONResponse, serialize_payload


def test_numpy_json_response():
    response = NumpyJSONResponse({"message": "Ludwig server is up"})

    # Test Python builtin data type encoding.
    assert response.render(None) == b"null"
    assert response.render({}) == b"{}"
    assert response.render(1) == b"1"
    assert response.render(1.0) == b"1.0"
    assert response.render("a") == b'"a"'
    assert response.render([0, 1, 2, 3, 4]) == b"[0,1,2,3,4]"
    assert response.render((0, 1, 2, 3, 4)) == b"[0,1,2,3,4]"
    assert response.render({0, 1, 2, 3, 4}) == b"[0,1,2,3,4]"
    assert response.render({"a": "b"}) == b'{"a":"b"}'

    # Test numpy data type encoding
    for dtype in [np.byte, np.ubyte, np.short, np.ushort, np.int32, np.int64, np.uint, np.longlong, np.ulonglong]:
        x = np.arange(5, dtype=dtype)
        assert response.render(x) == b"[0,1,2,3,4]"
        for i in x:
            assert response.render(i) == f"{i}".encode()

    for dtype in [np.half, np.single, np.double, np.longdouble]:
        x = np.arange(5, dtype=dtype)
        assert response.render(x) == b"[0.0,1.0,2.0,3.0,4.0]"
        for i in x:
            assert response.render(i) == f"{i}".encode()


def test_serialize_payload_rejects_unsupported_data_source():
    with pytest.raises(ValueError, match="must be either a pandas DataFrame or Series"):
        serialize_payload([{"a": 1}])


def test_deserialize_payload_rejects_unknown_source_type():
    payload = json.dumps({"raw_data": json.dumps({"a": 1}), "source_type": "list", "ndarray_dtype": {}})
    with pytest.raises(ValueError, match='Unknown "source_type" found'):
        deserialize_payload(payload)


@pytest.mark.parametrize(
    "column, is_refused", [("my_photo", True), ("my.photo", True), ("my:photo", True), ("caption", False), (0, False)]
)
def test_json_media_error_compares_names_like_preprocessing(column, is_refused):
    config = {
        "input_features": [
            {"name": "my_photo", "column": "my_photo", "type": "image"},
            {"name": "caption", "column": "caption", "type": "text"},
        ]
    }
    assert (json_media_error(config, [column]) is not None) == is_refused
