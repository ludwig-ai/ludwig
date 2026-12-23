import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException

from ludwig import serve_kserve
from ludwig.utils import serving_limits


class InferRequest:
    """The parts of `kserve.InferRequest` that the shim uses. KServe passes it for v2 and gRPC requests."""

    def __init__(self, *inputs, from_grpc=False):
        self.id = "request"
        self.from_grpc = from_grpc
        self.inputs = [
            SimpleNamespace(
                name=name,
                shape=list(np.shape(data)),
                datatype="FP32" if isinstance(data, np.ndarray) else "BYTES",
                data=data.ravel().tolist() if isinstance(data, np.ndarray) else data,
                as_numpy=lambda data=data: data,
            )
            for name, data in inputs
        ]


@pytest.fixture
def predictor(monkeypatch):
    class Model:
        def __init__(self, name):
            self.name = name

    kserve = SimpleNamespace(
        Model=Model, InferRequest=InferRequest, InferResponse=SimpleNamespace, InferOutput=SimpleNamespace
    )
    monkeypatch.setattr(serve_kserve, "_import_kserve", lambda: kserve)
    predictor = serve_kserve._build_model_class()("example", "unused")
    predictor._model = Mock(config={})
    predictor._model.predict.return_value = (pd.DataFrame({"score": [0.5]}), None)
    return predictor


@pytest.mark.parametrize("v2", [False, True])
def test_kserve_batch_limit(predictor, monkeypatch, v2):
    monkeypatch.setattr(serving_limits, "MAX_BATCH_ROWS", 2)
    payload = {"inputs": [{"name": "x", "data": [1, 2, 3]}]} if v2 else [{"x": n} for n in range(3)]
    with pytest.raises(HTTPException) as error:
        asyncio.run(predictor.predict(payload))
    assert error.value.status_code == 400
    predictor._model.predict.assert_not_called()


def test_kserve_preserves_v2_response(predictor):
    result = asyncio.run(predictor.predict({"inputs": [{"name": "x", "data": [1]}]}))
    assert result == {
        "model_name": "example",
        "outputs": [{"name": "score", "shape": [1], "datatype": "BYTES", "data": ["0.5"]}],
    }


def test_kserve_worker_stays_busy_after_timeout(predictor, monkeypatch):
    monkeypatch.setattr(serve_kserve, "PREDICTION_TIMEOUT", 0.1)
    release = threading.Event()
    started = threading.Event()
    predictor._prediction_slots = asyncio.Semaphore(1)

    def wait_for_release(**kwargs):
        started.set()
        assert release.wait(5)
        return pd.DataFrame({"score": [0.5]}), None

    predictor._model.predict.side_effect = wait_for_release

    async def exercise():
        try:
            with pytest.raises(HTTPException) as timeout:
                await predictor.predict({"x": 1})
            assert timeout.value.status_code == 504
            assert started.is_set()
            with pytest.raises(HTTPException) as busy:
                await predictor.predict({"x": 2})
            assert busy.value.status_code == 503
            assert predictor._model.predict.call_count == 1
        finally:
            release.set()
        async with asyncio.timeout(5):
            while predictor._prediction_slots.locked():
                await asyncio.sleep(0.01)

    asyncio.run(exercise())


@pytest.mark.parametrize("column", ["my_photo", "my.photo"])
@pytest.mark.parametrize("v2", [False, True])
def test_kserve_rejects_media(predictor, v2, column):
    # Preprocessing reads the value of both columns for the feature.
    predictor._model.config = {"input_features": [{"name": "my_photo", "column": "my_photo", "type": "image"}]}
    payload = {"inputs": [{"name": column, "data": ["attachment"]}]} if v2 else {column: "attachment"}
    with pytest.raises(HTTPException) as error:
        asyncio.run(predictor.predict(payload))
    assert error.value.status_code == 400
    predictor._model.predict.assert_not_called()


@pytest.mark.parametrize("from_grpc", [False, True])
def test_kserve_infer_request(predictor, from_grpc):
    request = InferRequest(("x", np.array([[1.0, 2.0]])), ("text", [b"hi"]), from_grpc=from_grpc)
    response = asyncio.run(predictor.predict(request))

    assert predictor._model.predict.call_args.kwargs["dataset"].to_dict("records") == [{"x": [1.0, 2.0], "text": "hi"}]
    assert (response.response_id, response.model_name) == ("request", "example")
    assert response.infer_outputs[0].data == [b"0.5" if from_grpc else "0.5"]


@pytest.mark.parametrize(
    "payload",
    [
        InferRequest(("x", np.ones(3))),
        InferRequest(("x", np.ones((1, 10**7, 0)))),
        InferRequest(("x", np.ones((1, 2) + (1,) * 30))),
        InferRequest(),
        {"instances": [{"x": 1}] * 3},
        [1, 2],
        [],
        b"text",
    ],
)
def test_kserve_rejects_invalid_batches(predictor, monkeypatch, payload):
    monkeypatch.setattr(serving_limits, "MAX_BATCH_ROWS", 2)
    with pytest.raises(HTTPException) as error:
        asyncio.run(predictor.predict(payload))
    assert error.value.status_code == 400
    predictor._model.predict.assert_not_called()


@pytest.mark.parametrize(
    "payload",
    [InferRequest(("photo", ["/etc/hosts"])), {"instances": [{"photo": "/etc/hosts"}]}, [{"x": 1}, {"photo": "a"}]],
)
def test_kserve_rejects_media_in_every_protocol(predictor, payload):
    predictor._model.config = {"input_features": [{"name": "photo", "column": "photo", "type": "image"}]}
    with pytest.raises(HTTPException) as error:
        asyncio.run(predictor.predict(payload))
    assert error.value.status_code == 400
    assert "photo" in error.value.detail
    predictor._model.predict.assert_not_called()


def test_kserve_does_not_send_errors_of_the_model(predictor):
    predictor._model.predict.side_effect = ValueError("/private/path")
    with pytest.raises(HTTPException) as error:
        asyncio.run(predictor.predict({"x": 1}))
    assert error.value.status_code == 500
    assert "private" not in error.value.detail
