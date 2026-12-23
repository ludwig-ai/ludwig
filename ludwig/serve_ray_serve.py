"""Ray Serve deployment wrapper for a Ludwig model (Phase 6.8).

Exposes a :class:`LudwigDeployment` class that wraps a trained ``LudwigModel`` behind a
Ray Serve HTTP endpoint with the same ``/predict`` and ``/batch_predict`` payload shape
as the FastAPI server (``ludwig.serve_v2``).  This lets operators deploy Ludwig models
across a Ray cluster with autoscaling, traffic splitting, and rolling rollout, rather
than managing single-process FastAPI instances by hand.

Usage (inside a Ray-aware process)::

    from ludwig.serve_ray_serve import deploy_ludwig_model

    handle = deploy_ludwig_model(
        model_path="/path/to/model",
        name="sentiment",
        num_replicas=2,
        ray_actor_options={"num_gpus": 1},
    )

The deployment can then be called programmatically via ``handle.remote(payload)`` or
through the HTTP endpoint that Ray Serve spins up automatically.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from ludwig.utils.serving_limits import (
    MAX_CONCURRENT_PREDICTIONS,
    PREDICTION_TIMEOUT,
    read_body,
    RequestTooLarge,
    RequestTooSlow,
    run_bounded,
    WorkersBusy,
)

logger = logging.getLogger(__name__)

# Requests that wait for a replica in each HTTP proxy. Ray Serve answers further ones with status 503.
MAX_QUEUED_REQUESTS = 100
# Requests that a replica receives or predicts. More than it can predict at once, so slow clients do not block it.
MAX_ONGOING_REQUESTS = 8


def _import_ray_serve():
    """Import ``ray.serve`` lazily with a clear error if unavailable."""
    try:
        from ray import serve
    except ImportError as exc:
        raise ImportError(
            "Ray Serve is required for ludwig.serve_ray_serve. Install with: pip install 'ludwig[distributed]'"
        ) from exc
    return serve


def _format_predictions(predictions: list[dict], is_batch: bool) -> dict:
    if is_batch:
        return {"predictions": predictions}
    return predictions[0] if predictions else {}


def make_ludwig_deployment_class(num_replicas: int = 1, ray_actor_options: dict | None = None):
    """Build a Ray Serve deployment class wrapping ``LudwigModel.load`` + ``predict``.

    The class is constructed at call time so that importing this module on a machine
    without ray.serve installed does not fail — only :func:`deploy_ludwig_model` and
    this helper actually touch the Ray Serve API.

    Args:
        num_replicas: number of actor replicas to run.
        ray_actor_options: ``@serve.deployment(ray_actor_options=...)`` overrides for
            per-replica resources (e.g. ``{"num_gpus": 1}``).

    Returns:
        A ``@serve.deployment``-decorated class ready to ``.bind(model_path)``.
    """
    serve = _import_ray_serve()

    @serve.deployment(
        num_replicas=num_replicas,
        ray_actor_options=ray_actor_options or {},
        max_ongoing_requests=MAX_ONGOING_REQUESTS,
        max_queued_requests=MAX_QUEUED_REQUESTS,
    )
    class LudwigDeployment:
        def __init__(self, model_path: str) -> None:
            from ludwig.api import LudwigModel

            # Each replica predicts by itself. By default, it would start Ray jobs that need resources of the cluster.
            self._model = LudwigModel.load(model_path, backend="local")
            self._slots = asyncio.Semaphore(MAX_CONCURRENT_PREDICTIONS)
            logger.info("Ray Serve replica loaded Ludwig model from %s", model_path)

        async def __call__(self, request: Any) -> Any:
            """Answers an HTTP request, or a call through a handle, with one record or a list of them."""
            if not hasattr(request, "stream"):
                records = await self.predict(request)
                return _format_predictions(records, is_batch=isinstance(request, list))

            from starlette.responses import JSONResponse

            from ludwig.utils.server_utils import InvalidRecords, read_records

            def predict_body(body: bytes) -> tuple[list[dict], bool]:
                records, is_batch = read_records(body, self._model.config)
                return self._predict_records(records), is_batch

            try:
                body = await read_body(request.stream())

                async def work():
                    return await asyncio.to_thread(predict_body, body)

                predictions, is_batch = await run_bounded(self._slots, work, PREDICTION_TIMEOUT, waits=True)
            except RequestTooLarge as exc:
                return JSONResponse({"error": str(exc)}, status_code=413)
            except RequestTooSlow as exc:
                return JSONResponse({"error": str(exc)}, status_code=408)
            except InvalidRecords as exc:
                return JSONResponse({"error": str(exc)}, status_code=400)
            except WorkersBusy:
                return JSONResponse({"error": "Prediction workers are busy."}, status_code=503)
            except TimeoutError:
                return JSONResponse({"error": "Prediction timed out."}, status_code=504)
            return _format_predictions(predictions, is_batch=is_batch)

        async def predict(self, payload: dict | list[dict]) -> list[dict]:
            """Programmatic entry point for Ray Serve ``handle.predict.remote(...)`` calls."""
            records = payload if isinstance(payload, list) else [payload]
            # In a thread, so that the replica still answers the health checks of Ray Serve.
            async with self._slots:
                return await asyncio.to_thread(self._predict_records, records)

        def _predict_records(self, records: list[dict]) -> list[dict]:
            import pandas as pd

            predictions, _ = self._model.predict(dataset=pd.DataFrame(records))
            return predictions.to_dict(orient="records")

    return LudwigDeployment


def deploy_ludwig_model(
    model_path: str,
    *,
    name: str = "ludwig",
    num_replicas: int = 1,
    ray_actor_options: dict | None = None,
    route_prefix: str | None = None,
):
    """Deploy a trained Ludwig model as a Ray Serve application.

    Args:
        model_path: path to the trained Ludwig model directory.
        name: Ray Serve application name; also the HTTP route suffix (``/{name}``).
        num_replicas: number of replicas for the deployment.
        ray_actor_options: per-replica resources (e.g. ``{"num_gpus": 1}``).
        route_prefix: explicit URL prefix; defaults to ``/{name}``.

    Returns:
        The deployed application's handle (a ``DeploymentHandle``). Call
        ``handle.predict.remote(payload)`` to issue predictions programmatically.
    """
    serve = _import_ray_serve()
    deployment_cls = make_ludwig_deployment_class(num_replicas=num_replicas, ray_actor_options=ray_actor_options)

    app = deployment_cls.bind(model_path)
    handle = serve.run(app, name=name, route_prefix=route_prefix or f"/{name}")
    logger.info(
        "Deployed Ludwig model %r as Ray Serve app %r (%d replica(s))",
        model_path,
        name,
        num_replicas,
    )
    return handle
