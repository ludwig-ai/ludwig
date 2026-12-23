"""KServe v2 predictor shim for a Ludwig model (Phase 6.8).

KServe (and the successor ``llm-d`` project for LLM serving on Kubernetes) uses a
standard :class:`kserve.Model` class and an HTTP protocol called the
`Open Inference Protocol (v2) <https://kserve.github.io/website/modelserving/data_plane/v2_protocol/>`_.
This module provides a thin :class:`LudwigKServeModel` that wraps a trained
``LudwigModel`` and can be served via::

    python -m ludwig.serve_kserve --model_name=sentiment --model_path=/path/to/model

or by calling :func:`serve_ludwig_model`.

The shim keeps the Ludwig-side predict contract unchanged — input features are sent
either as named inputs (v2 protocol), or as one record, a list of records or
``{"instances": [records]}`` in the request body (v1 protocol), and predictions are
returned in the v2 response envelope. Image and audio inputs are refused, because a
request can only hold their paths and not the files.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from typing import Any

from ludwig.utils.serving_limits import (
    check_batch_rows,
    LimitRequestSize,
    MAX_CONCURRENT_PREDICTIONS,
    PREDICTION_TIMEOUT,
    run_bounded,
    WorkersBusy,
)

logger = logging.getLogger(__name__)


def _import_kserve():
    try:
        import kserve
    except ImportError as exc:
        raise ImportError("kserve is required for ludwig.serve_kserve. Install with: pip install kserve") from exc
    return kserve


def _build_model_class():
    """Construct the ``LudwigKServeModel`` class lazily so the module imports cleanly even when ``kserve`` isn't
    installed (e.g., during unit tests of the schema side)."""
    kserve = _import_kserve()
    from fastapi import HTTPException

    class LudwigKServeModel(kserve.Model):
        def __init__(self, name: str, model_path: str) -> None:
            super().__init__(name)
            self.model_path = model_path
            self.ready = False
            self._model = None
            self._prediction_slots = asyncio.Semaphore(MAX_CONCURRENT_PREDICTIONS)

        def load(self) -> bool:
            from ludwig.api import LudwigModel

            self._model = LudwigModel.load(self.model_path)
            self.ready = True
            logger.info("KServe loaded Ludwig model from %s", self.model_path)
            return self.ready

        async def predict(self, payload: dict | Any, headers: dict | None = None) -> Any:
            async def work():
                return await asyncio.to_thread(self._predict_sync, payload)

            try:
                return await run_bounded(self._prediction_slots, work, PREDICTION_TIMEOUT)
            except WorkersBusy as exc:
                raise HTTPException(status_code=503, detail="Prediction workers are busy.") from exc
            except TimeoutError as exc:
                raise HTTPException(status_code=504, detail="Prediction timed out.") from exc

        def _predict_sync(self, payload: dict | Any) -> Any:
            import pandas as pd

            from ludwig.utils.server_utils import check_records, InvalidRecords

            is_infer_request = isinstance(payload, kserve.InferRequest)
            try:
                records = _infer_request_to_records(payload) if is_infer_request else _payload_to_records(payload)
                check_records(records, self._model.config)
            except InvalidRecords as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except (AttributeError, KeyError, TypeError, ValueError) as exc:
                raise HTTPException(status_code=400, detail="Invalid or oversized prediction batch.") from exc

            try:
                preds, _ = self._model.predict(dataset=pd.DataFrame(records))
            except Exception as exc:
                logger.exception("Failed to run a prediction")
                # The message can hold paths or values of the training data, so it is only logged.
                raise HTTPException(status_code=500, detail="Could not run inference on the model.") from exc

            # All outputs serialised as BYTES (string) for simplicity.
            # A future improvement could infer FP32/INT64 etc. from the
            # Ludwig output feature type to comply more strictly with v2.
            outputs = [
                {
                    "name": column,
                    "shape": [len(preds)],
                    "datatype": "BYTES",
                    "data": [str(prediction) for prediction in preds[column]],
                }
                for column in preds.columns
            ]
            if not is_infer_request:
                return {"model_name": self.name, "outputs": outputs}

            if payload.from_grpc:
                for output in outputs:
                    output["data"] = [prediction.encode("utf-8") for prediction in output["data"]]
            return kserve.InferResponse(
                response_id=payload.id or str(uuid.uuid4()),
                model_name=self.name,
                infer_outputs=[kserve.InferOutput(**output) for output in outputs],
            )

    return LudwigKServeModel


def _payload_to_records(payload: Any) -> list[dict]:
    """Reads the rows of a JSON body, and raises a `ValueError` if it is not a batch within the limits.

    Example:
        >>> _payload_to_records({"instances": [{"text": "hi"}]})
        [{'text': 'hi'}]
    """
    if isinstance(payload, dict) and isinstance(payload.get("inputs"), list):
        return _v2_inputs_to_records(payload["inputs"])
    if isinstance(payload, dict) and isinstance(payload.get("instances"), list):
        payload = payload["instances"]
    records = payload if isinstance(payload, list) else [payload]
    check_batch_rows(len(records))
    if not records or not all(isinstance(record, dict) for record in records):
        raise ValueError("Expected a JSON object or a list of them.")
    return records


def _infer_request_to_records(request: Any) -> list[dict]:
    """Reads the rows of the `kserve.InferRequest` that KServe makes of v2 HTTP and gRPC requests."""
    inputs = []
    for infer_input in request.inputs:
        shape = infer_input.shape
        if shape:
            check_batch_rows(shape[0])
            # With a dimension of zero, a tensor without values can have others of any size.
            if min(shape) < 1:
                raise ValueError(f"Expected positive dimensions, found the shape {shape}.")
        if infer_input.datatype == "BYTES":
            values = [value.decode("utf-8") if isinstance(value, bytes) else value for value in infer_input.data]
        else:
            # Gives the rows of inputs with several dimensions, such as vectors, their shape.
            values = infer_input.as_numpy().tolist()
        inputs.append({"name": infer_input.name, "data": values})
    records = _v2_inputs_to_records(inputs)
    if not records:
        raise ValueError("Expected at least one input with a row.")
    return records


def _v2_inputs_to_records(inputs: list[dict]) -> list[dict]:
    """Transpose a v2-protocol input list into per-row records for Ludwig.

    v2 inputs look like::
        [{"name": "text", "shape": [2], "datatype": "BYTES", "data": ["hi", "bye"]},
         {"name": "num",  "shape": [2], "datatype": "INT64", "data": [1, 2]}]

    Ludwig wants::
        [{"text": "hi", "num": 1}, {"text": "bye", "num": 2}]
    """
    if not inputs:
        return []
    names = [inp["name"] for inp in inputs]
    datas = [inp["data"] for inp in inputs]
    lengths = [len(d) for d in datas]
    check_batch_rows(max(lengths))
    if len(set(lengths)) != 1:
        raise ValueError(f"v2 inputs have inconsistent lengths: {dict(zip(names, lengths))}")
    n = lengths[0]
    return [{name: data[i] for name, data in zip(names, datas)} for i in range(n)]


def serve_ludwig_model(model_name: str, model_path: str, http_port: int = 8080) -> None:
    """Launch a blocking KServe ``ModelServer`` hosting a Ludwig model.

    Args:
        model_name: name the model is registered under in the v2 protocol (used in
            the ``/v2/models/{name}/infer`` path).
        model_path: path to the trained Ludwig model directory.
        http_port: HTTP port to bind. Default matches KServe's convention.
    """
    kserve = _import_kserve()
    from kserve.model_server import app

    # KServe reads whole bodies into memory before it calls the model.
    app.add_middleware(LimitRequestSize)
    model_cls = _build_model_class()
    model = model_cls(model_name, model_path)
    model.load()
    server = kserve.ModelServer(http_port=http_port)
    server.start([model])


def cli(argv: list[str] | None = None) -> None:
    """Thin CLI entry point matching ``python -m ludwig.serve_kserve`` usage."""
    import argparse

    parser = argparse.ArgumentParser(prog="ludwig.serve_kserve", description="Run a Ludwig model under KServe.")
    parser.add_argument("--model_name", required=True, help="Model name exposed under /v2/models/<name>/infer")
    parser.add_argument("--model_path", required=True, help="Path to trained Ludwig model directory")
    parser.add_argument("--http_port", type=int, default=8080, help="HTTP port to bind")
    args = parser.parse_args(argv)

    serve_ludwig_model(args.model_name, args.model_path, http_port=args.http_port)


if __name__ == "__main__":  # pragma: no cover
    cli()
