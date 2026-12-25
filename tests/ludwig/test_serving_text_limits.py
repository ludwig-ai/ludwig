"""Each server refuses values that are too long before a tokenizer reads them."""

import asyncio
import json
from unittest.mock import Mock

import pandas as pd
import pytest
from fastapi import HTTPException
from starlette.testclient import TestClient

from ludwig import serve, serve_v2
from ludwig.utils import serving_limits
from ludwig.utils.server_utils import check_text_size
from tests.ludwig.test_serve_kserve import predictor  # noqa: F401
from tests.ludwig.test_serve_v2 import _http_request, _ray_serve_deployment

CONFIG = {
    "input_features": [
        {"name": "review", "column": "review", "type": "text"},
        {"name": "load_kw", "column": "load_kw", "type": "timeseries"},
        {"name": "shared", "column": "shared", "type": "vector"},
        {"name": "shared_text", "column": "shared", "type": "text"},
    ],
    "output_features": [],
}
LIMIT = 8


@pytest.fixture(autouse=True)
def small_limit(monkeypatch):
    monkeypatch.setattr(serving_limits, "MAX_VALUE_CHARS", LIMIT)


@pytest.fixture
def model():
    model = Mock(config={"input_features": CONFIG["input_features"][:1], "output_features": []})
    model.predict.side_effect = lambda dataset, **_: (pd.DataFrame({"score": [0.5] * len(dataset)}), None)
    return model


@pytest.mark.parametrize(
    "column, value, is_allowed",
    [
        ("review", "a" * LIMIT, True),
        ("review", "a" * (LIMIT + 1), False),
        ("review", ["a" * LIMIT], False),
        ("other", "a" * (LIMIT + 1), False),
        ("load_kw", "1 " * LIMIT, True),
        ("load.kw", [1] * LIMIT, True),  # preprocessing takes it for the same column
        ("shared", "1 " * LIMIT, False),
    ],
)
def test_length_of_values(column, value, is_allowed):
    if is_allowed:
        check_text_size([(column, value)], CONFIG)
    else:
        with pytest.raises(serving_limits.RequestTooLarge, match=column):
            check_text_size([(column, value)], CONFIG)


def test_length_of_all_values(monkeypatch):
    monkeypatch.setattr(serving_limits, "MAX_REQUEST_CHARS", 20)
    check_text_size([("load_kw", "1" * 10)] * 2, CONFIG)
    with pytest.raises(serving_limits.RequestTooLarge):
        check_text_size([("load_kw", "1" * 10)] * 3, CONFIG)


@pytest.mark.parametrize("length, status", [(LIMIT, 200), (LIMIT + 1, 413)])
def test_servers(length, status, model, monkeypatch):
    row = {"review": "a" * length}
    manager = serve_v2.ModelManager()
    manager.model, manager.config, manager._input_features_set = model, model.config, {"review"}
    monkeypatch.setattr(serve_v2, "model_manager", manager)
    json_client = TestClient(serve_v2.create_app())
    form_client = TestClient(serve.server(model))
    table = json.dumps({"columns": ["review"], "data": [[row["review"]]]})

    responses = [
        json_client.post("/predict", json=row),
        json_client.post("/batch_predict", json=[row]),
        form_client.post("/predict", data=row),
        form_client.post("/batch_predict", data={"dataset": table}),
        asyncio.run(_ray_serve_deployment(monkeypatch, model)[0](_http_request(json.dumps(row).encode()))),
    ]

    # Ray Serve returns the predictions themselves, and errors as responses.
    assert [getattr(response, "status_code", 200) for response in responses] == [status] * len(responses)
    assert model.predict.called == (status == 200)


def test_kserve(predictor):
    asyncio.run(predictor.predict([{"review": "a" * LIMIT}]))
    predictor._model.predict.reset_mock()
    with pytest.raises(HTTPException) as error:
        asyncio.run(predictor.predict([{"review": "a" * (LIMIT + 1)}]))
    assert error.value.status_code == 400
    predictor._model.predict.assert_not_called()
