import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest
from fastapi import HTTPException

from ludwig import serve_kserve
from ludwig.utils import serving_limits


@pytest.fixture
def predictor(monkeypatch):
    class Model:
        def __init__(self, name):
            self.name = name

    monkeypatch.setattr(serve_kserve, "_import_kserve", lambda: SimpleNamespace(Model=Model))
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
