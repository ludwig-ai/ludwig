"""Settings of Ray that have to be in the environment before connecting to it."""

import os


def disable_ray_metrics_export() -> None:
    """Keeps Ray from exporting its internal metrics, unless the user set `RAY_enable_open_telemetry`.

    It exports them from a thread that still runs while the process exits. If the thread logs a message after the logger
    was destroyed, the process crashes with a segmentation fault although everything succeeded. Ray reads the variable
    when it connects, for this process and for those that it starts.

    Example:
        >>> disable_ray_metrics_export()
        >>> ray.init()
    """
    os.environ.setdefault("RAY_enable_open_telemetry", "false")
