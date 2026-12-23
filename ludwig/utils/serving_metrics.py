"""Prometheus metrics of the prediction servers.

They are registered once per process, so all servers have to share them. Without `prometheus_client`, nothing is recorded.
"""

try:
    from prometheus_client import CONTENT_TYPE_LATEST, Counter, generate_latest, Histogram

    _REQUEST_COUNT = Counter("ludwig_requests_total", "Total prediction requests", ["endpoint", "status"])
    _REQUEST_LATENCY = Histogram("ludwig_request_latency_seconds", "Request latency in seconds", ["endpoint"])
    _ERROR_COUNT = Counter("ludwig_errors_total", "Total prediction errors", ["endpoint"])
    METRICS_AVAILABLE = True
except ImportError:
    METRICS_AVAILABLE = False


def record_success(endpoint: str, latency: float) -> None:
    """Counts a request that was answered with a prediction.

    Args:
        endpoint: Name of the endpoint.
        latency: Seconds it took to answer.

    Example:
        >>> record_success("predict", latency=0.02)
    """
    if METRICS_AVAILABLE:
        _REQUEST_COUNT.labels(endpoint=endpoint, status="success").inc()
        _REQUEST_LATENCY.labels(endpoint=endpoint).observe(latency)


def record_error(endpoint: str) -> None:
    """Counts a request that failed.

    Args:
        endpoint: Name of the endpoint.

    Example:
        >>> record_error("predict")
    """
    if METRICS_AVAILABLE:
        _REQUEST_COUNT.labels(endpoint=endpoint, status="error").inc()
        _ERROR_COUNT.labels(endpoint=endpoint).inc()


def export_metrics() -> tuple[bytes, str]:
    """Exports all metrics for Prometheus. Only call it if `METRICS_AVAILABLE`.

    Returns:
        The metrics and their media type.

    Example:
        >>> content, media_type = export_metrics()
    """
    return generate_latest(), CONTENT_TYPE_LATEST
