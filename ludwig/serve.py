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
import io
import json
import logging
import os
import shutil
import sys
import tempfile
import time
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Any

import pandas as pd
import torch
from PIL import Image
from pydantic import BaseModel, create_model, Field
from torchvision.io import decode_image

from ludwig.api import LudwigModel
from ludwig.constants import AUDIO, COLUMN, IMAGE, TYPE
from ludwig.contrib import add_contrib_callback_args
from ludwig.globals import LUDWIG_VERSION
from ludwig.utils.data_utils import get_sanitized_feature_name, numpy_to_python
from ludwig.utils.print_utils import get_logging_level_registry, print_ludwig
from ludwig.utils.serving_limits import run_bounded, WorkersBusy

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
# Prometheus metrics (optional dependency)
# ---------------------------------------------------------------------------
try:
    from prometheus_client import CONTENT_TYPE_LATEST, Counter, generate_latest, Histogram

    _REQUEST_COUNT = Counter(
        "ludwig_requests_total",
        "Total prediction requests",
        ["endpoint", "status"],
    )
    _REQUEST_LATENCY = Histogram(
        "ludwig_request_latency_seconds",
        "Request latency in seconds",
        ["endpoint"],
    )
    _ERROR_COUNT = Counter(
        "ludwig_errors_total",
        "Total prediction errors",
        ["endpoint"],
    )
    _PROMETHEUS_AVAILABLE = True
except ImportError:
    _PROMETHEUS_AVAILABLE = False

# ---------------------------------------------------------------------------
# Error constants
# ---------------------------------------------------------------------------
ALL_FEATURES_PRESENT_ERROR = {"error": "entry must contain all input features"}
COULD_NOT_RUN_INFERENCE_ERROR = {"error": "Unexpected Error: could not run inference on model"}
MAX_REQUEST_BYTES = 64 * 1024 * 1024
MAX_UPLOAD_BYTES = 16 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_000_000
MAX_BATCH_PIXELS = 32_000_000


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
# Prometheus helpers
# ---------------------------------------------------------------------------
def _record_success(endpoint: str, latency: float) -> None:
    if _PROMETHEUS_AVAILABLE:
        _REQUEST_COUNT.labels(endpoint=endpoint, status="success").inc()
        _REQUEST_LATENCY.labels(endpoint=endpoint).observe(latency)


def _record_error(endpoint: str) -> None:
    if _PROMETHEUS_AVAILABLE:
        _REQUEST_COUNT.labels(endpoint=endpoint, status="error").inc()
        _ERROR_COUNT.labels(endpoint=endpoint).inc()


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
) -> "FastAPI":
    """Build a FastAPI application for serving a Ludwig model.

    Args:
        model: A loaded :class:`~ludwig.api.LudwigModel` instance.
        allowed_origins: List of CORS-allowed origins.  ``None`` disables CORS.
        prediction_timeout: Seconds to wait for a prediction before returning
            HTTP 504 Gateway Timeout.

    Returns:
        A :class:`fastapi.FastAPI` application ready to be served with uvicorn.
    """
    middleware = [Middleware(CORSMiddleware, allow_origins=allowed_origins)] if allowed_origins else None
    app = FastAPI(
        title="Ludwig Inference Server",
        description="Auto-generated schemas, Prometheus metrics, structured logging, and timeout handling.",
        middleware=middleware,
    )

    slots = asyncio.Semaphore(2)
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
    if _PROMETHEUS_AVAILABLE:

        @app.get("/metrics")
        def metrics():
            from starlette.responses import Response

            return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    def predict_form(form: FormData, endpoint: str) -> dict:
        with ExitStack() as files:
            if endpoint == "batch_predict":
                data = convert_batch_input(form, input_types, files)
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
        except InvalidMediaInput as exc:
            status, error = 400, str(exc)
        except HTTPException as exc:
            status = 413 if isinstance(exc.__cause__ or exc.__context__, PayloadTooLarge) else exc.status_code
            error = exc.detail
        except Exception:
            logger.exception("Failed to run %s", endpoint)
            _record_error(endpoint)
            return JSONResponse(COULD_NOT_RUN_INFERENCE_ERROR, status_code=500)
        else:
            latency = time.monotonic() - start
            _log_response(endpoint, output_feature_names, latency)
            _record_success(endpoint, latency)
            return JSONResponse(response)

        _record_error(endpoint)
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


@dataclass
class _ImageBudget:
    remaining: int = MAX_BATCH_PIXELS


class _LimitedRequest(Request):
    async def stream(self):
        size = 0
        async for chunk in super().stream():
            size += len(chunk)
            if size > MAX_REQUEST_BYTES:
                raise PayloadTooLarge("Prediction request exceeds the byte limit.")
            yield chunk


def _read_media_upload(upload: "UploadFile", feature_type: str, files: ExitStack, budget: _ImageBudget):
    upload.file.seek(0, os.SEEK_END)
    if upload.file.tell() > MAX_UPLOAD_BYTES:
        raise PayloadTooLarge("Uploaded file exceeds the byte limit.")
    upload.file.seek(0)
    if feature_type == AUDIO:
        suffix = os.path.splitext(upload.filename or "")[1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as audio_file:
            files.callback(os.unlink, audio_file.name)
            shutil.copyfileobj(upload.file, audio_file)
        return audio_file.name

    image_bytes = bytearray(upload.file.read(MAX_UPLOAD_BYTES + 1))
    try:
        # Restrict the header reader to formats supported by the upload decoder.
        with Image.open(io.BytesIO(image_bytes), formats=["JPEG", "PNG", "GIF", "WEBP"]) as header:
            pixels = header.width * header.height
            if pixels > min(MAX_IMAGE_PIXELS, budget.remaining):
                raise PayloadTooLarge("Uploaded images exceed the pixel limit.")
            if getattr(header, "is_animated", False):
                raise InvalidMediaInput("Upload a single-frame image.")
    except Image.DecompressionBombError as exc:
        raise PayloadTooLarge("Uploaded image exceeds the pixel limit.") from exc
    except (OSError, ValueError) as exc:
        raise InvalidMediaInput("Upload a supported image file.") from exc

    budget.remaining -= pixels
    try:
        return decode_image(torch.frombuffer(image_bytes, dtype=torch.uint8))
    except RuntimeError as exc:
        raise InvalidMediaInput("Upload a supported image file.") from exc


def _get_input_type(column: str, input_types: dict[str, str]) -> str | None:
    """Type of the input feature that preprocessing reads from a column, which it finds by the sanitized name."""
    return input_types.get(get_sanitized_feature_name(str(column)))


def convert_input(form: "FormData", input_types: dict[str, str], files: ExitStack) -> dict:
    """Read media only from uploaded files and keep scalar form fields unchanged."""
    entry = {}
    pixel_budget = _ImageBudget()
    for column, value in form.multi_items():
        feature_type = _get_input_type(column, input_types)
        if feature_type in (AUDIO, IMAGE):
            if not isinstance(value, UploadFile):
                raise InvalidMediaInput(f"Upload a file for media input '{column}'.")
            entry[column] = _read_media_upload(value, feature_type, files, pixel_budget)
        elif isinstance(value, UploadFile):
            raise InvalidMediaInput(f"Unexpected file upload for input '{column}'.")
        else:
            entry[column] = value
    return entry


def convert_batch_input(form: "FormData", input_types: dict[str, str], files: ExitStack) -> dict:
    """Resolve media file names against uploads from the same multipart request."""
    file_index = {value.filename: value for _, value in form.multi_items() if isinstance(value, UploadFile)}
    data = json.loads(form["dataset"])
    converted = {}
    pixel_budget = _ImageBudget()
    for i, column in enumerate(data["columns"]):
        feature_type = _get_input_type(column, input_types)
        if feature_type not in (AUDIO, IMAGE):
            continue
        for row in data["data"]:
            filename = row[i] if i < len(row) else None
            if not isinstance(filename, str) or filename not in file_index:
                raise InvalidMediaInput(f"Upload a file for media input '{column}'.")
            key = (feature_type, filename)
            if key not in converted:
                converted[key] = _read_media_upload(file_index[filename], feature_type, files, pixel_budget)
            row[i] = converted[key]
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
) -> None:
    """Load a pre-trained model and serve it on an HTTP server.

    Args:
        model_path: Filepath to pre-trained model.
        host: Host IP address for the server to use.
        port: Port number for the server to use.
        allowed_origins: List of origins allowed to make cross-origin requests.
        prediction_timeout: Seconds before a prediction request returns HTTP 504.
    """
    # Use local backend for serving to use pandas DataFrames.
    model = LudwigModel.load(model_path, backend="local")
    app = server(model, allowed_origins, prediction_timeout=prediction_timeout)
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

    run_server(args.model_path, args.host, args.port, args.allowed_origins, args.prediction_timeout)


if __name__ == "__main__":
    cli(sys.argv[1:])
