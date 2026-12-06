"""Fault detection, heartbeat monitoring, and recovery tracking for ForgeFlow."""

from __future__ import annotations

import threading
import time
from typing import Any

from forgeflow.controller.state_manager import WorkflowStateManager
from forgeflow.models import EngineConfig, TaskStatus, WorkerRecord, WorkerStatus


class WorkflowMonitor:
    """Monitors worker heartbeats, processes task outcomes, and tracks recovery times."""

    def __init__(
        self,
        state_manager: WorkflowStateManager,
        config: EngineConfig | None = None,
    ) -> None:
        self.state_manager = state_manager
        self.config: EngineConfig = config or state_manager.config
        self._lock = threading.RLock()
        self._failure_timestamps: dict[str, float] = {}
        self._all_unavailable_since: float | None = None

    def reset_recovery_watch(self) -> None:
        """Reset any open cluster-wide unavailability timer for a fresh workflow run."""
        with self._lock:
            self._all_unavailable_since = None

    def all_workers_unavailable(self) -> bool:
        """Return True when no registered workers remain outside FAILED status."""
        workers = self.state_manager.get_all_workers()
        if not workers:
            return True
        return all(w.status == WorkerStatus.FAILED for w in workers)

    def check_all_workers_unavailable(
        self,
        now: float | None = None,
    ) -> tuple[bool, float | None]:
        """Track cluster-wide worker unavailability and report recovery timeout expiry."""
        ts_now = now if now is not None else time.time()
        timeout = max(0.0, float(self.config.worker_recovery_timeout_sec))

        with self._lock:
            if not self.all_workers_unavailable():
                if self._all_unavailable_since is not None:
                    self._all_unavailable_since = None
                    self.state_manager.record_event(
                        "worker_pool_recovered",
                        "Worker availability restored within recovery window.",
                        timestamp=ts_now,
                    )
                return False, None

            if self._all_unavailable_since is None:
                self._all_unavailable_since = ts_now
                self.state_manager.record_event(
                    "all_workers_unavailable",
                    f"All workers unavailable; waiting up to {timeout:.1f}s for recovery.",
                    timestamp=ts_now,
                )

            elapsed = max(0.0, ts_now - self._all_unavailable_since)
            remaining = max(0.0, timeout - elapsed)
            return (elapsed >= timeout), remaining

    def get_recovery_wait_remaining(self, now: float | None = None) -> float | None:
        """Return remaining seconds in the recovery wait window if active, else None."""
        ts_now = now if now is not None else time.time()
        timeout = max(0.0, float(self.config.worker_recovery_timeout_sec))
        with self._lock:
            if self._all_unavailable_since is None or not self.all_workers_unavailable():
                return None
            elapsed = max(0.0, ts_now - self._all_unavailable_since)
            return max(0.0, timeout - elapsed)

    def handle_heartbeat(
        self,
        worker_id: str,
        timestamp: float | None = None,
        pid: int | None = None,
    ) -> WorkerRecord:
        """Record a worker heartbeat and optional OS process ID."""
        return self.state_manager.update_heartbeat(worker_id, timestamp=timestamp, pid=pid)

    def handle_task_result(
        self,
        task_id: str,
        worker_id: str,
        attempt_id: int,
        success: bool,
        result: Any = None,
        error: str | None = None,
        duration_sec: float | None = None,
    ) -> bool:
        """Apply a task completion or failure reported by a worker."""
        if success:
            return self.state_manager.complete_task(
                task_id,
                attempt_id,
                result=result,
                duration_sec=duration_sec,
            )

        err_msg = error or "Task execution error"
        accepted = self.state_manager.fail_task_attempt(
            task_id,
            attempt_id,
            err_msg,
            allow_retry=True,
        )
        if accepted:
            updated = self.state_manager.get_task(task_id)
            if updated is not None and updated.status == TaskStatus.READY:
                with self._lock:
                    self._failure_timestamps[task_id] = time.time()
        return accepted

    def check_heartbeats(self, now: float | None = None) -> list[str]:
        """Fail any non-FAILED worker whose heartbeat exceeded heartbeat_timeout_sec."""
        ts_now = now if now is not None else time.time()
        timeout = float(self.config.heartbeat_timeout_sec)
        newly_failed: list[str] = []

        for worker in self.state_manager.get_all_workers():
            if worker.status == WorkerStatus.FAILED:
                continue
            if (ts_now - worker.last_heartbeat) > timeout:
                self.handle_worker_failure(
                    worker.worker_id,
                    reason=f"Heartbeat timeout (> {timeout:.1f}s)",
                )
                newly_failed.append(worker.worker_id)

        return newly_failed

    def handle_worker_failure(
        self,
        worker_id: str,
        reason: str = "Worker failure",
        count_retry: bool = True,
    ) -> list[str]:
        """Mark a worker FAILED and requeue any RUNNING tasks assigned to it."""
        self.state_manager.mark_worker_failed(worker_id, reason)
        running_tasks = [
            rec
            for rec in self.state_manager.get_tasks_by_status(TaskStatus.RUNNING)
            if rec.assigned_worker_id == worker_id
        ]

        affected_task_ids: list[str] = []
        fail_ts = time.time()
        for rec in running_tasks:
            task_id = rec.spec.task_id
            accepted = self.state_manager.fail_task_attempt(
                task_id,
                rec.attempt_id,
                f"Worker '{worker_id}' failed: {reason}",
                allow_retry=True,
                count_retry=count_retry,
            )
            if accepted:
                affected_task_ids.append(task_id)
                updated = self.state_manager.get_task(task_id)
                if updated is not None and updated.status == TaskStatus.READY:
                    with self._lock:
                        self._failure_timestamps[task_id] = fail_ts

        return affected_task_ids

    def record_reassignment_recovery(
        self,
        task_id: str,
        now: float | None = None,
    ) -> float | None:
        """Record elapsed recovery time when a previously failed task is reassigned."""
        with self._lock:
            fail_ts = self._failure_timestamps.pop(task_id, None)
        if fail_ts is None:
            return None

        ts_now = now if now is not None else time.time()
        recovery_sec = max(0.0, ts_now - fail_ts)
        self.state_manager.record_recovery_time(recovery_sec)
        self.state_manager.record_event(
            "task_recovered",
            f"Task '{task_id}' recovered and reassigned in {recovery_sec:.3f}s",
            task_id=task_id,
            timestamp=ts_now,
        )
        return recovery_sec
