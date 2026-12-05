"""Tests for modernized serving."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from starlette.testclient import TestClient

from ludwig import serve_ray_serve, serve_v2
from ludwig.serve_v2 import build_request_schema, build_response_schema, ModelManager
from ludwig.utils.data_utils import numpy_to_python


class TestNumpySafe:
    def test_int(self):
        import numpy as np

        assert numpy_to_python(np.int64(42)) == 42
        assert isinstance(numpy_to_python(np.int64(42)), int)

    def test_float(self):
        import numpy as np

        assert isinstance(numpy_to_python(np.float32(3.14)), float)

    def test_array(self):
        import numpy as np

        result = numpy_to_python(np.array([1, 2, 3]))
        assert result == [1, 2, 3]

    def test_nested_dict(self):
        import numpy as np

        data = {"a": np.int64(1), "b": {"c": np.array([1.0, 2.0])}}
        result = numpy_to_python(data)
        assert result == {"a": 1, "b": {"c": [1.0, 2.0]}}

    def test_passthrough(self):
        assert numpy_to_python("hello") == "hello"
        assert numpy_to_python(42) == 42


class TestSchemaGeneration:
    def test_build_request_schema(self):
        config = {
            "input_features": [
                {"name": "age", "type": "number"},
                {"name": "name", "type": "text"},
            ]
        }
        schema = build_request_schema(config)
        assert "age" in schema.model_fields
        assert "name" in schema.model_fields

    def test_build_response_schema(self):
        config = {
            "output_features": [
                {"name": "price", "type": "number"},
                {"name": "category", "type": "category"},
            ]
        }
        schema = build_response_schema(config)
        assert "price_predictions" in schema.model_fields
        assert "category_predictions" in schema.model_fields


class TestModelManager:
    def test_initial_state(self):
        mm = ModelManager()
        assert mm.model is None
        assert mm.config is None

    def test_get_model_raises_when_not_loaded(self):
        import pytest

        mm = ModelManager()
        with pytest.raises(RuntimeError, match="Model not loaded"):
            mm.get_model()


def _media_model(feature_type):
    return Mock(
        config={
            "input_features": [{"name": "media", "column": "media", "type": feature_type}],
            "output_features": [],
        }
    )


@pytest.mark.parametrize("endpoint", ["/predict", "/batch_predict"])
def test_json_media_is_rejected(endpoint, monkeypatch):
    model = _media_model("image")
    manager = serve_v2.ModelManager()
    manager.model = model
    manager.config = model.config
    manager._input_features_set = {"media"}
    monkeypatch.setattr(serve_v2, "model_manager", manager)

    response = TestClient(serve_v2.create_app()).post(endpoint, json={"media": {"label": "attachment"}})

    assert response.status_code == 400
    model.predict.assert_not_called()


def test_ray_serve_rejects_json_media(monkeypatch):
    monkeypatch.setattr(
        serve_ray_serve, "_import_ray_serve", lambda: SimpleNamespace(deployment=lambda **_: lambda cls: cls)
    )
    deployment_cls = serve_ray_serve.make_ludwig_deployment_class()
    deployment = deployment_cls.__new__(deployment_cls)
    deployment._model = _media_model("audio")
    request = SimpleNamespace(json=AsyncMock(return_value=[{"media": "attachment"}]))

    response = asyncio.run(deployment(request))

    assert response.status_code == 400
    deployment._model.predict.assert_not_called()
