#! /usr/bin/env python
# Copyright (c) 2023 Predibase, Inc., 2019 Uber Technologies, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
import argparse
import asyncio
import json
import logging
import os
import sys
import tempfile
import time
from contextlib import ExitStack
from typing import Any

import pandas as pd
from pydantic import BaseModel, create_model, Field
from scipy.io import wavfile

from ludwig.api import LudwigModel
from ludwig.constants import AUDIO, COLUMN, IMAGE, TYPE
from ludwig.contrib import add_contrib_callback_args
from ludwig.globals import LUDWIG_VERSION
from ludwig.utils.data_utils import get_sanitized_feature_name, numpy_to_python
from ludwig.utils.print_utils import get_logging_level_registry, print_ludwig
from ludwig.utils.serving_limits import (
    check_batch_rows,
    MAX_BATCH_ROWS,
    MAX_CONCURRENT_PREDICTIONS,
    MAX_REQUEST_BYTES,
    RequestTooLarge,
    run_bounded,
    WorkersBusy,
)
from ludwig.utils.serving_media import decode_audio_upload, decode_image_upload, InvalidMedia, MediaBudget, MediaCost
from ludwig.utils.serving_metrics import export_metrics, METRICS_AVAILABLE, record_error, record_success

logger = logging.getLogger(__name__)

try:
    import uvicorn
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse
    from starlette.datastructures import FormData, UploadFile
    from starlette.exceptions import HTTPException
    from starlette.formparsers import MultiPartException
    from starlette.middleware import Middleware
    from starlette.middleware.cors import CORSMiddleware
    from starlette.requests import Request
except ImportError as e:
    logger.error(e)
    logger.error(
        " fastapi and other serving dependencies cannot be loaded"
        "and may have not been installed. "
        "In order to install all serving dependencies run "
        "pip install ludwig[serve]"
    )
    sys.exit(-1)

# ---------------------------------------------------------------------------
# Error constants
# ---------------------------------------------------------------------------
ALL_FEATURES_PRESENT_ERROR = {"error": "entry must contain all input features"}
COULD_NOT_RUN_INFERENCE_ERROR = {"error": "Unexpected Error: could not run inference on model"}
MAX_UPLOAD_BYTES = 16 * 1024 * 1024


# ---------------------------------------------------------------------------
# Auto-generated Pydantic schemas from model config
# ---------------------------------------------------------------------------
_FEATURE_TYPE_TO_PYTHON: dict[str, type] = {
    "number": float,
    "binary": bool,
    "category": str,
    "text": str,
    "sequence": str,
    "set": str,
    "bag": str,
    "date": str,
    "h3": str,
    "vector": list,
    "image": bytes,
    "audio": bytes,
    "timeseries": list,
}


def _feature_python_type(ftype: str) -> type:
    return _FEATURE_TYPE_TO_PYTHON.get(ftype, Any)


def build_request_schema(config: dict) -> type[BaseModel]:
    """Dynamically create a Pydantic request model from Ludwig input feature configs.

    Each input feature becomes an optional field (None default) so that missing features can be detected and reported
    with a clear error message rather than a Pydantic validation error.
    """
    fields: dict[str, Any] = {}
    for feat in config.get("input_features", []):
        name = feat.get(COLUMN) or feat.get("name")
        ftype = feat.get("type", "")
        py_type = _feature_python_type(ftype)
        # Make every field Optional so callers get a descriptive error, not a 422
        fields[name] = (py_type | None, Field(default=None, description=f"Input feature '{name}' of type '{ftype}'"))

    return create_model("PredictRequest", **fields)


def build_response_schema(config: dict) -> type[BaseModel]:
    """Dynamically create a Pydantic response model from Ludwig output feature configs.

    The exact column names produced by Ludwig's post-processor (e.g. ``age_predictions``,
    ``churn_probabilities``) are declared as optional fields so extra columns don't break
    validation.
    """
    fields: dict[str, Any] = {}
    for feat in config.get("output_features", []):
        name = feat.get("name") or feat.get(COLUMN) or feat.get("column")
        ftype = feat.get("type", "")

        if ftype == "number":
            fields[f"{name}_predictions"] = (float | None, None)
        elif ftype == "binary":
            fields[f"{name}_predictions"] = (bool | None, None)
            fields[f"{name}_probabilities"] = (float | None, None)
        elif ftype in ("category", "text", "sequence", "set", "bag", "date", "h3"):
            fields[f"{name}_predictions"] = (str | None, None)
            fields[f"{name}_probabilities"] = (list | None, None)
        else:
            # Catch-all: accept anything
            fields[f"{name}_predictions"] = (Any, None)

    return create_model("PredictResponse", **fields)


# ---------------------------------------------------------------------------
# Structured logging helpers
# ---------------------------------------------------------------------------
def _log_request(endpoint: str, feature_names: list[str], batch_size: int) -> None:
    logger.info(
        "prediction_request endpoint=%s features=%s batch_size=%d",
        endpoint,
        ",".join(feature_names),
        batch_size,
    )


def _log_response(endpoint: str, output_feature_names: list[str], latency: float) -> None:
    logger.info(
        "prediction_response endpoint=%s outputs=%s latency_seconds=%.4f",
        endpoint,
        ",".join(output_feature_names),
        latency,
    )


# ---------------------------------------------------------------------------
# Server factory
# ---------------------------------------------------------------------------
def server(
    model: "LudwigModel",
    allowed_origins: list[str] | None = None,
    prediction_timeout: float = 30.0,
    max_batch_rows: int = MAX_BATCH_ROWS,
) -> "FastAPI":
    """Build a FastAPI application for serving a Ludwig model.

    Args:
        model: A loaded :class:`~ludwig.api.LudwigModel` instance.
        allowed_origins: List of CORS-allowed origins.  ``None`` disables CORS.
        prediction_timeout: Seconds to wait for a prediction before returning
            HTTP 504 Gateway Timeout.
        max_batch_rows: Rows that one ``/batch_predict`` request may have. Larger
            requests get HTTP 413.

    Returns:
        A :class:`fastapi.FastAPI` application ready to be served with uvicorn.
    """
    middleware = [Middleware(CORSMiddleware, allow_origins=allowed_origins)] if allowed_origins else None
    app = FastAPI(
        title="Ludwig Inference Server",
        description="Auto-generated schemas, Prometheus metrics, structured logging, and timeout handling.",
        middleware=middleware,
    )

    slots = asyncio.Semaphore(MAX_CONCURRENT_PREDICTIONS)
    config = model.config
    input_types = {feature[COLUMN]: feature[TYPE] for feature in config["input_features"]}
    output_feature_names = [f.get("name", f.get(COLUMN, "")) for f in config.get("output_features", [])]

    # Build typed Pydantic schemas for OpenAPI docs.
    # PredictResponse is wired into /predict as a response_model.
    # The request schema is attached via openapi_extra since the actual transport
    # is multipart/form-data rather than a JSON body.
    predict_request_schema = build_request_schema(config).model_json_schema()
    PredictResponse = build_response_schema(config)

    # ------------------------------------------------------------------ #
    # Health                                                               #
    # ------------------------------------------------------------------ #
    @app.get("/")
    def check_health():
        return JSONResponse({"message": "Ludwig server is up"})

    # ------------------------------------------------------------------ #
    # Prometheus metrics                                                   #
    # ------------------------------------------------------------------ #
    if METRICS_AVAILABLE:

        @app.get("/metrics")
        def metrics():
            from starlette.responses import Response

            content, media_type = export_metrics()
            return Response(content=content, media_type=media_type)

    def predict_form(form: FormData, endpoint: str) -> dict:
        with ExitStack() as files:
            if endpoint == "batch_predict":
                data = convert_batch_input(form, input_types, files, max_batch_rows)
                dataset = pd.DataFrame.from_records(data["data"], index=data.get("index"), columns=data["columns"])
                feature_names = set(dataset.columns)
                options = {}
                batch_size = len(dataset)
            else:
                entry = convert_input(form, input_types, files)
                dataset = [entry]
                feature_names = set(entry)
                options = {"data_format": dict}
                batch_size = 1

            if missing_features := input_types.keys() - feature_names:
                raise InvalidMediaInput(
                    f"Data received does not contain all input features. Missing features: {missing_features}."
                )
            _log_request(endpoint, sorted(feature_names), batch_size=batch_size)
            response, _ = model.predict(dataset=dataset, **options)
            if endpoint == "batch_predict":
                return numpy_to_python(response.to_dict("split"))
            return numpy_to_python(response.to_dict("records")[0])

    async def predict_request(request: Request, endpoint: str):
        start = time.monotonic()

        async def work():
            limited = _LimitedRequest(request.scope, request.receive)
            async with asyncio.timeout(prediction_timeout):
                form = await limited.form(max_files=128)
            try:
                return await asyncio.to_thread(predict_form, form, endpoint)
            finally:
                await form.close()

        try:
            response = await run_bounded(slots, work, prediction_timeout)
        except WorkersBusy:
            status, error = 503, "Prediction workers are busy."
        except TimeoutError:
            status, error = 504, f"Prediction timed out after {prediction_timeout}s"
        except PayloadTooLarge as exc:
            status, error = 413, exc.message
        except RequestTooLarge as exc:
            status, error = 413, str(exc)
        except (InvalidMedia, InvalidMediaInput) as exc:
            status, error = 400, str(exc)
        except HTTPException as exc:
            status = 413 if isinstance(exc.__cause__ or exc.__context__, PayloadTooLarge) else exc.status_code
            error = exc.detail
        except Exception:
            logger.exception("Failed to run %s", endpoint)
            record_error(endpoint)
            return JSONResponse(COULD_NOT_RUN_INFERENCE_ERROR, status_code=500)
        else:
            latency = time.monotonic() - start
            _log_response(endpoint, output_feature_names, latency)
            record_success(endpoint, latency)
            return JSONResponse(response)

        record_error(endpoint)
        return JSONResponse({"error": error}, status_code=status)

    @app.post(
        "/predict",
        response_model=PredictResponse,
        openapi_extra={"requestBody": {"content": {"multipart/form-data": {"schema": predict_request_schema}}}},
    )
    async def predict(request: Request):
        return await predict_request(request, "predict")

    @app.post("/batch_predict")
    async def batch_predict(request: Request):
        return await predict_request(request, "batch_predict")

    return app


# ---------------------------------------------------------------------------
# Form / file helpers
# ---------------------------------------------------------------------------
class InvalidMediaInput(ValueError):
    """A media feature needs an upload in the current request."""


class PayloadTooLarge(MultiPartException):
    """The request or an uploaded item exceeds a serving limit."""


class _LimitedRequest(Request):
    async def stream(self):
        size = 0
        async for chunk in super().stream():
            size += len(chunk)
            if size > MAX_REQUEST_BYTES:
                raise PayloadTooLarge("Prediction request exceeds the byte limit.")
            yield chunk


def _read_media_upload(
    upload: "UploadFile", feature_type: str, files: ExitStack, budget: MediaBudget
) -> tuple[Any, MediaCost]:
    """Decodes an upload to what preprocessing reads: a tensor for an image, and the path of a WAV file for audio."""
    upload.file.seek(0, os.SEEK_END)
    if upload.file.tell() > MAX_UPLOAD_BYTES:
        raise PayloadTooLarge("Uploaded file exceeds the byte limit.")
    upload.file.seek(0)
    contents = upload.file.read(MAX_UPLOAD_BYTES + 1)
    if feature_type == IMAGE:
        return decode_image_upload(bytearray(contents), budget)

    samples, sampling_rate, cost = decode_audio_upload(contents, budget)
    # Preprocessing decodes the file again. It gets the samples that were checked, and neither the name nor the contents
    # of the upload, which both influence how a file is decoded.
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as audio_file:
        files.callback(os.unlink, audio_file.name)
        wavfile.write(audio_file, sampling_rate, samples.numpy().T)
    return audio_file.name, cost


def _get_input_type(column: str, input_types: dict[str, str]) -> str | None:
    """Type of the input feature that preprocessing reads from a column, which it finds by the sanitized name."""
    return input_types.get(get_sanitized_feature_name(str(column)))


def convert_input(form: "FormData", input_types: dict[str, str], files: ExitStack) -> dict:
    """Read media only from uploaded files and keep scalar form fields unchanged."""
    entry = {}
    budget = MediaBudget()
    for column, value in form.multi_items():
        feature_type = _get_input_type(column, input_types)
        if feature_type in (AUDIO, IMAGE):
            if not isinstance(value, UploadFile):
                raise InvalidMediaInput(f"Upload a file for media input '{column}'.")
            entry[column], _ = _read_media_upload(value, feature_type, files, budget)
        elif isinstance(value, UploadFile):
            raise InvalidMediaInput(f"Unexpected file upload for input '{column}'.")
        else:
            entry[column] = value
    return entry


def convert_batch_input(
    form: "FormData", input_types: dict[str, str], files: ExitStack, max_batch_rows: int = MAX_BATCH_ROWS
) -> dict:
    """Resolve media file names against uploads from the same multipart request."""
    file_index = {value.filename: value for _, value in form.multi_items() if isinstance(value, UploadFile)}
    data = json.loads(form["dataset"])
    check_batch_rows(len(data["data"]), max_batch_rows)
    converted = {}
    budget = MediaBudget()
    for i, column in enumerate(data["columns"]):
        feature_type = _get_input_type(column, input_types)
        if feature_type not in (AUDIO, IMAGE):
            continue
        for row in data["data"]:
            filename = row[i] if i < len(row) else None
            if not isinstance(filename, str) or filename not in file_index:
                raise InvalidMediaInput(f"Upload a file for media input '{column}'.")
            key = (feature_type, filename)
            if key in converted:
                # Preprocessing works on the upload once for each row that names it.
                budget.spend(converted[key][1])
            else:
                converted[key] = _read_media_upload(file_index[filename], feature_type, files, budget)
            row[i] = converted[key][0]
    return data


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------
def run_server(
    model_path: str,
    host: str,
    port: int,
    allowed_origins: list,
    prediction_timeout: float = 30.0,
    max_batch_rows: int = MAX_BATCH_ROWS,
) -> None:
    """Load a pre-trained model and serve it on an HTTP server.

    Args:
        model_path: Filepath to pre-trained model.
        host: Host IP address for the server to use.
        port: Port number for the server to use.
        allowed_origins: List of origins allowed to make cross-origin requests.
        prediction_timeout: Seconds before a prediction request returns HTTP 504.
        max_batch_rows: Rows that one batch request may have before it returns HTTP 413.
    """
    # Use local backend for serving to use pandas DataFrames.
    model = LudwigModel.load(model_path, backend="local")
    app = server(model, allowed_origins, prediction_timeout=prediction_timeout, max_batch_rows=max_batch_rows)
    uvicorn.run(app, host=host, port=port)


def cli(sys_argv):
    parser = argparse.ArgumentParser(
        description="This script serves a pretrained model", prog="ludwig serve", usage="%(prog)s [options]"
    )

    # ----------------
    # Model parameters
    # ----------------
    parser.add_argument("-m", "--model_path", help="model to load", required=True)

    parser.add_argument(
        "-l",
        "--logging_level",
        default="info",
        help="the level of logging to use",
        choices=["critical", "error", "warning", "info", "debug", "notset"],
    )

    # ----------------
    # Server parameters
    # ----------------
    parser.add_argument(
        "-p",
        "--port",
        help="port for server (default: 8000)",
        default=8000,
        type=int,
    )

    parser.add_argument("-H", "--host", help="host for server (default: 0.0.0.0)", default="0.0.0.0")

    parser.add_argument(
        "-ao",
        "--allowed_origins",
        nargs="*",
        help="A list of origins that should be permitted to make cross-origin requests. "
        'Use "*" to allow any origin. See https://www.starlette.io/middleware/#corsmiddleware.',
    )

    parser.add_argument(
        "-t",
        "--prediction_timeout",
        help="Maximum seconds to wait for a prediction before returning HTTP 504 (default: 30.0)",
        default=30.0,
        type=float,
    )

    parser.add_argument(
        "-r",
        "--max_batch_rows",
        help=f"Maximum rows of a batch prediction request before returning HTTP 413 (default: {MAX_BATCH_ROWS})",
        default=MAX_BATCH_ROWS,
        type=int,
    )

    add_contrib_callback_args(parser)
    args = parser.parse_args(sys_argv)

    args.callbacks = args.callbacks or []
    for callback in args.callbacks:
        callback.on_cmdline("serve", *sys_argv)

    args.logging_level = get_logging_level_registry()[args.logging_level]
    logging.getLogger("ludwig").setLevel(args.logging_level)
    global logger
    logger = logging.getLogger("ludwig.serve")

    print_ludwig("Serve", LUDWIG_VERSION)

    run_server(
        args.model_path, args.host, args.port, args.allowed_origins, args.prediction_timeout, args.max_batch_rows
    )


if __name__ == "__main__":
    cli(sys.argv[1:])
