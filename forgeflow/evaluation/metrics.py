"""Evaluation and telemetry metrics computation for ForgeFlow."""

from __future__ import annotations

import time
from typing import Any

from forgeflow.controller.state_manager import WorkflowStateManager
from forgeflow.models import TaskStatus, WorkflowMetrics


def compute_workflow_metrics(
    state_manager: WorkflowStateManager,
    now: float | None = None,
) -> WorkflowMetrics:
    """Compute aggregated performance and reliability metrics from state_manager."""
    snapshot = state_manager.get_snapshot()

    start_time = snapshot.get("workflow_start_time")
    end_time = snapshot.get("workflow_end_time")
    finished = bool(snapshot.get("finished", False))

    if start_time is None:
        completion_time_sec = 0.0
    elif finished and end_time is not None:
        completion_time_sec = max(0.0, float(end_time) - float(start_time))
    else:
        current_time = time.time() if now is None else float(now)
        completion_time_sec = max(0.0, current_time - float(start_time))

    tasks: dict[str, dict[str, Any]] = snapshot.get("tasks", {})
    total_tasks = len(tasks)
    completed_tasks = sum(
        1 for task in tasks.values() if task.get("status") == TaskStatus.COMPLETED.value
    )
    failed_tasks = sum(
        1 for task in tasks.values() if task.get("status") == TaskStatus.FAILED.value
    )
    success_rate = (completed_tasks / total_tasks) if total_tasks > 0 else 0.0

    total_retries = sum(int(task.get("retry_count", 0)) for task in tasks.values())
    estimated_data_movement_mb = float(
        sum(float(task.get("data_moved_mb", 0.0)) for task in tasks.values())
    )

    recovery_times_sec = [float(sample) for sample in snapshot.get("recovery_times_sec", [])]
    avg_recovery_time_sec = (
        sum(recovery_times_sec) / len(recovery_times_sec) if recovery_times_sec else 0.0
    )

    workers: dict[str, dict[str, Any]] = snapshot.get("workers", {})
    worker_utilization: dict[str, float] = {}
    for worker_id, worker in workers.items():
        busy_time_sec = max(0.0, float(worker.get("busy_time_sec", 0.0)))
        if completion_time_sec > 0.0:
            worker_utilization[worker_id] = min(1.0, busy_time_sec / completion_time_sec)
        else:
            worker_utilization[worker_id] = 0.0

    controller_overhead_sec = max(0.0, float(snapshot.get("controller_overhead_sec", 0.0)))

    return WorkflowMetrics(
        completion_time_sec=completion_time_sec,
        total_tasks=total_tasks,
        completed_tasks=completed_tasks,
        failed_tasks=failed_tasks,
        success_rate=success_rate,
        total_retries=total_retries,
        recovery_times_sec=recovery_times_sec,
        avg_recovery_time_sec=avg_recovery_time_sec,
        estimated_data_movement_mb=estimated_data_movement_mb,
        worker_utilization=worker_utilization,
        controller_overhead_sec=controller_overhead_sec,
    )


def metrics_to_dict(metrics: WorkflowMetrics) -> dict[str, Any]:
    """Serialize a WorkflowMetrics instance into a JSON-compatible dictionary."""
    util_values = list(metrics.worker_utilization.values())
    avg_worker_utilization = sum(util_values) / len(util_values) if util_values else 0.0

    return {
        "completion_time_sec": float(metrics.completion_time_sec),
        "total_tasks": int(metrics.total_tasks),
        "completed_tasks": int(metrics.completed_tasks),
        "failed_tasks": int(metrics.failed_tasks),
        "success_rate": float(metrics.success_rate),
        "total_retries": int(metrics.total_retries),
        "recovery_times_sec": [float(x) for x in metrics.recovery_times_sec],
        "avg_recovery_time_sec": float(metrics.avg_recovery_time_sec),
        "estimated_data_movement_mb": float(metrics.estimated_data_movement_mb),
        "worker_utilization": {
            str(wid): float(util) for wid, util in metrics.worker_utilization.items()
        },
        "avg_worker_utilization": float(avg_worker_utilization),
        "controller_overhead_sec": float(metrics.controller_overhead_sec),
    }
