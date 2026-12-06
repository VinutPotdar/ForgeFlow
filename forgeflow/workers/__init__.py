"""Worker process and process pool management for ForgeFlow."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from forgeflow.workers.worker_pool import WorkerPool

if TYPE_CHECKING:
    from forgeflow.workers.worker_process import WorkerProcess

__all__ = ["WorkerPool", "WorkerProcess"]


def __getattr__(name: str) -> Any:
    if name == "WorkerProcess":
        from forgeflow.workers.worker_process import WorkerProcess

        return WorkerProcess
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
