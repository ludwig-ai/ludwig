"""Tests for modernized serving."""

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest
from starlette.exceptions import HTTPException
from starlette.testclient import TestClient

from ludwig import serve_ray_serve, serve_v2
from ludwig.serve_v2 import build_request_schema, build_response_schema, ModelManager
from ludwig.utils import server_utils, serving_limits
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


@pytest.fixture
def client(monkeypatch):
    """Client of a server whose model returns the number `x` of each row."""
    model = Mock(config={"input_features": [{"name": "x", "column": "x", "type": "number"}], "output_features": []})
    model.predict.side_effect = lambda dataset, **_: (pd.DataFrame(dataset)[["x"]], None)
    manager = serve_v2.ModelManager()
    manager.model, manager.config, manager._input_features_set = model, model.config, {"x"}
    monkeypatch.setattr(serve_v2, "model_manager", manager)
    client = TestClient(serve_v2.create_app(prediction_timeout=0.2))
    client.model = model
    return client


def test_predictions_within_the_limits(client):
    assert client.post("/predict", json={"x": 1.5}).json() == {"x": 1.5}
    assert client.post("/batch_predict", json=[{"x": 1}, {"x": 2}]).json()["data"] == [[1], [2]]


@pytest.mark.parametrize("endpoint", ["/predict", "/batch_predict"])
def test_too_large_requests_are_rejected(client, endpoint, monkeypatch):
    monkeypatch.setattr(serving_limits, "MAX_REQUEST_BYTES", 32)
    assert client.post(endpoint, json={"x": 1}).status_code == 200
    client.model.predict.reset_mock()
    assert client.post(endpoint, json={"x": 1, "padding": "a" * 32}).status_code == 413
    client.model.predict.assert_not_called()


def test_too_many_rows_are_rejected(client, monkeypatch):
    monkeypatch.setattr(serving_limits, "MAX_BATCH_ROWS", 2)
    response = client.post("/batch_predict", json=[{"x": 1}] * 3)
    assert response.status_code == 413
    client.model.predict.assert_not_called()


def test_rows_with_different_columns_are_limited(client, monkeypatch):
    """The table of the rows has a cell for each of their columns, so a small body could need gigabytes."""
    monkeypatch.setattr(server_utils, "MAX_OTHER_COLUMNS", 2)
    assert client.post("/batch_predict", json=[{"x": 1, "a": 1}, {"x": 1, "b": 1}]).status_code == 200
    client.model.predict.reset_mock()
    response = client.post("/batch_predict", json=[{"x": 1, name: 1} for name in "abc"])
    assert response.status_code == 413
    # Names that preprocessing takes for the one of a feature are columns, too.
    aliases = ["a_b", "a.b", "a:b", "a[b", "a]b"]
    config = {"input_features": [{"name": "a_b", "column": "a_b", "type": "number"}]}
    with pytest.raises(serving_limits.RequestTooLarge):
        server_utils.check_records([{alias: 1} for alias in aliases], config)
    client.model.predict.assert_not_called()


def _run_limited(chunks, *, app=None):
    """Sends the chunks of a body, or waits forever for None, and returns the status of the middleware's exception."""

    async def read_all(scope, receive, send):
        while (await receive())["more_body"]:
            pass

    async def run():
        remaining = list(chunks)

        async def receive():
            if remaining[0] is None:
                await asyncio.Event().wait()
            return {"type": "http.request", "body": remaining.pop(0), "more_body": bool(remaining)}

        middleware = app or serving_limits.LimitRequestSize(read_all)
        try:
            await middleware({"type": "http"}, receive, None)
        except HTTPException as exc:
            return exc.status_code
        return 200

    return run()


def test_slow_bodies_are_given_up(monkeypatch):
    monkeypatch.setattr(serving_limits, "BODY_TIMEOUT", 0.05)
    assert asyncio.run(_run_limited([b"a", b"b"])) == 200
    assert asyncio.run(_run_limited([b"a", None])) == 408


def test_simultaneous_large_bodies_are_limited(monkeypatch):
    """Connections that send nothing do not count, so they cannot keep others from being served."""
    monkeypatch.setattr(serving_limits, "MAX_INCOMPLETE_BYTES", 12)
    monkeypatch.setattr(serving_limits, "SMALL_BODY_BYTES", 4)

    async def read_all(scope, receive, send):
        while (await receive())["more_body"]:
            pass

    async def run():
        app = serving_limits.LimitRequestSize(read_all)
        idle = [asyncio.create_task(_run_limited([None], app=app)) for _ in range(5)]
        await asyncio.sleep(0)
        assert await _run_limited([b"large body", b""], app=app) == 200
        waiting = asyncio.create_task(_run_limited([b"large", None], app=app))
        await asyncio.sleep(0.01)
        statuses = [await _run_limited([body, b""], app=app) for body in (b"large body", b"large", b"tiny")]
        for task in [waiting, *idle]:
            task.cancel()
        await asyncio.gather(waiting, *idle, return_exceptions=True)
        assert await _run_limited([b"large body", b""], app=app) == 200  # nothing stays reserved
        return statuses

    assert asyncio.run(run()) == [503, 200, 200]


def test_timed_out_predictions_keep_their_slot(client):
    """They cannot be interrupted, so new ones are refused instead of piling up behind them."""
    is_released = threading.Event()

    def predict(dataset, **_):
        is_released.wait(10)
        return pd.DataFrame(dataset), None

    client.model.predict.side_effect = predict
    with client:  # one event loop for all requests
        try:
            statuses = [client.post("/predict", json={"x": 1}).status_code for _ in range(3)]
        finally:
            is_released.set()
    assert statuses == [504, 504, 503]


def test_errors_of_the_model_are_not_sent_to_the_client(client):
    client.model.predict.side_effect = RuntimeError("secret path")
    response = client.post("/predict", json={"x": 1})
    assert response.status_code == 500
    assert "secret" not in response.text


def _ray_serve_deployment(monkeypatch, model):
    options = {}

    def deployment(**kwargs):
        options.update(kwargs)
        return lambda cls: cls

    monkeypatch.setattr(serve_ray_serve, "_import_ray_serve", lambda: SimpleNamespace(deployment=deployment))
    monkeypatch.setattr("ludwig.api.LudwigModel.load", lambda path, backend: model)
    return serve_ray_serve.make_ludwig_deployment_class()("model"), options


def _http_request(body: bytes):
    async def stream():
        yield body

    return SimpleNamespace(stream=stream)


def test_ray_serve_rejects_json_media(monkeypatch):
    model = _media_model("audio")
    deployment, _ = _ray_serve_deployment(monkeypatch, model)

    response = asyncio.run(deployment(_http_request(b'[{"media": "attachment"}]')))

    assert response.status_code == 400
    model.predict.assert_not_called()


def test_ray_serve_limits(monkeypatch):
    model = Mock(config={"input_features": [{"name": "x", "column": "x", "type": "number"}]})
    model.predict.side_effect = lambda dataset: (dataset, None)
    deployment, options = _ray_serve_deployment(monkeypatch, model)
    monkeypatch.setattr(serving_limits, "MAX_BATCH_ROWS", 2)
    monkeypatch.setattr(serving_limits, "MAX_REQUEST_BYTES", 40)

    def call(request):
        return asyncio.run(deployment(request))

    assert call(_http_request(b'{"x": 1}')) == call({"x": 1}) == {"x": 1}
    assert call(_http_request(b'[{"x": 1}]')) == call([{"x": 1}]) == {"predictions": [{"x": 1}]}
    assert call(_http_request(b'[{"x": 1}, {"x": 1}, {"x": 1}]')).status_code == 413
    assert call(_http_request(b'{"x": 1, "padding": "aaaaaaaaaaaaaaaaaaaaaaaaaaa"}')).status_code == 413
    assert call(_http_request(b"[1")).status_code == call(_http_request(b"[1]")).status_code == 400
    assert options["max_queued_requests"] > 0


def test_slow_clients_do_not_block_ray_serve(monkeypatch):
    """Every request that a replica receives takes one of its places, so each of them has to end."""
    model = Mock(config={"input_features": [{"name": "x", "column": "x", "type": "number"}]})
    model.predict.side_effect = lambda dataset: (dataset, None)
    deployment, options = _ray_serve_deployment(monkeypatch, model)
    assert options["max_ongoing_requests"] > serving_limits.MAX_CONCURRENT_PREDICTIONS
    monkeypatch.setattr(serving_limits, "BODY_TIMEOUT", 0.05)

    async def stalled():
        yield b"{"
        await asyncio.Event().wait()

    async def run():
        slow = [asyncio.create_task(deployment(SimpleNamespace(stream=stalled))) for _ in range(3)]
        # More than are predicted at the same time, which wait for each other.
        answers = await asyncio.gather(*(deployment(_http_request(b'{"x": 1}')) for _ in range(5)))
        return answers, [(await response).status_code for response in slow]

    assert asyncio.run(run()) == ([{"x": 1}] * 5, [408] * 3)


def test_waiting_for_a_slot_ends():
    async def run():
        slots = asyncio.Semaphore(1)
        await slots.acquire()
        with pytest.raises(serving_limits.WorkersBusy):
            await serving_limits.run_bounded(slots, Mock(), timeout=0.01, waits=True)

    asyncio.run(run())
