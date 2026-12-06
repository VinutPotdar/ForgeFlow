"""Thread-safe workflow and worker state manager for ForgeFlow."""

from __future__ import annotations

import threading
import time
from typing import Any

from forgeflow.models import (
    EngineConfig,
    ExecutionEvent,
    TaskRecord,
    TaskStatus,
    WorkerProfile,
    WorkerRecord,
    WorkerStatus,
    WorkflowDef,
)


def _copy_task_record(record: TaskRecord) -> TaskRecord:
    """Return a defensive copy of a TaskRecord so callers cannot mutate internal state."""
    return TaskRecord(
        spec=record.spec,
        status=record.status,
        assigned_worker_id=record.assigned_worker_id,
        attempt_id=record.attempt_id,
        retry_count=record.retry_count,
        max_retries=record.max_retries,
        ready_at=record.ready_at,
        start_time=record.start_time,
        end_time=record.end_time,
        duration_sec=record.duration_sec,
        data_moved_mb=record.data_moved_mb,
        result=record.result,
        error=record.error,
    )


def _copy_worker_record(worker: WorkerRecord) -> WorkerRecord:
    """Return a defensive copy of a WorkerRecord."""
    return WorkerRecord(
        worker_id=worker.worker_id,
        name=worker.name,
        capacity=worker.capacity,
        local_datasets=set(worker.local_datasets),
        status=worker.status,
        pid=worker.pid,
        current_task_id=worker.current_task_id,
        current_attempt_id=worker.current_attempt_id,
        last_heartbeat=worker.last_heartbeat,
        tasks_completed=worker.tasks_completed,
        failure_count=worker.failure_count,
        busy_time_sec=worker.busy_time_sec,
    )


class WorkflowStateManager:
    """Thread-safe state store for workflow tasks, workers, and execution telemetry."""

    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config: EngineConfig = config or EngineConfig()
        self._lock = threading.RLock()
        self._workflow: WorkflowDef | None = None
        self._tasks: dict[str, TaskRecord] = {}
        self._workers: dict[str, WorkerRecord] = {}
        self._events: list[ExecutionEvent] = []
        self._workflow_start_time: float | None = None
        self._workflow_end_time: float | None = None
        self._workflow_error: str | None = None
        self._controller_overhead_sec: float = 0.0
        self._recovery_times_sec: list[float] = []

    def initialize_workflow(self, workflow: WorkflowDef) -> None:
        """Initialize task records for a workflow and reset run-scoped telemetry."""
        with self._lock:
            self._workflow = workflow
            self._tasks = {
                task_id: TaskRecord(
                    spec=spec,
                    status=TaskStatus.PENDING,
                    max_retries=self.config.max_retries,
                )
                for task_id, spec in workflow.tasks.items()
            }
            self._events.clear()
            self._workflow_start_time = time.time()
            self._workflow_end_time = None
            self._workflow_error = None
            self._controller_overhead_sec = 0.0
            self._recovery_times_sec.clear()

    # ------------------------------------------------------------------
    # Worker management
    # ------------------------------------------------------------------

    def register_worker(self, profile_or_record: WorkerProfile | WorkerRecord) -> WorkerRecord:
        """Register or replace a worker from a WorkerProfile or WorkerRecord."""
        with self._lock:
            now = time.time()
            if isinstance(profile_or_record, WorkerProfile):
                record = profile_or_record.to_record(last_heartbeat=now)
            elif isinstance(profile_or_record, WorkerRecord):
                record = _copy_worker_record(profile_or_record)
                if record.last_heartbeat <= 0.0:
                    record.last_heartbeat = now
            else:
                raise TypeError(
                    "profile_or_record must be WorkerProfile or WorkerRecord, "
                    f"got {type(profile_or_record).__name__}"
                )

            self._workers[record.worker_id] = record
            self.record_event(
                "worker_registered",
                f"Worker '{record.worker_id}' registered (capacity={record.capacity})",
                worker_id=record.worker_id,
                timestamp=now,
            )
            return _copy_worker_record(record)

    def get_worker(self, worker_id: str) -> WorkerRecord | None:
        """Return a copy of the WorkerRecord for `worker_id`, or None if absent."""
        with self._lock:
            worker = self._workers.get(worker_id)
            return _copy_worker_record(worker) if worker is not None else None

    def get_all_workers(self) -> list[WorkerRecord]:
        """Return copies of all registered WorkerRecord objects."""
        with self._lock:
            return [_copy_worker_record(w) for w in self._workers.values()]

    def get_available_workers(self) -> list[WorkerRecord]:
        """Return copies of all workers currently in AVAILABLE status."""
        with self._lock:
            return [
                _copy_worker_record(w)
                for w in self._workers.values()
                if w.status == WorkerStatus.AVAILABLE
            ]

    def update_heartbeat(
        self,
        worker_id: str,
        timestamp: float | None = None,
        pid: int | None = None,
    ) -> WorkerRecord:
        """Update a worker's last heartbeat timestamp and optional OS PID."""
        with self._lock:
            worker = self._require_worker_locked(worker_id)
            worker.last_heartbeat = timestamp if timestamp is not None else time.time()
            if pid is not None:
                worker.pid = pid
            return _copy_worker_record(worker)

    def mark_worker_failed(self, worker_id: str, reason: str = "") -> WorkerRecord:
        """Mark a worker as FAILED and clear any active task assignment on it."""
        with self._lock:
            worker = self._require_worker_locked(worker_id)
            worker.status = WorkerStatus.FAILED
            worker.failure_count += 1
            worker.current_task_id = None
            worker.current_attempt_id = None
            detail = f": {reason}" if reason else ""
            self.record_event(
                "worker_failed",
                f"Worker '{worker_id}' marked FAILED{detail}",
                worker_id=worker_id,
            )
            return _copy_worker_record(worker)

    def mark_worker_available(self, worker_id: str) -> WorkerRecord:
        """Mark a worker as AVAILABLE (e.g., after recovery) and refresh its heartbeat."""
        with self._lock:
            worker = self._require_worker_locked(worker_id)
            worker.status = WorkerStatus.AVAILABLE
            worker.current_task_id = None
            worker.current_attempt_id = None
            worker.last_heartbeat = time.time()
            self.record_event(
                "worker_available",
                f"Worker '{worker_id}' marked AVAILABLE",
                worker_id=worker_id,
            )
            return _copy_worker_record(worker)

    # ------------------------------------------------------------------
    # Task management
    # ------------------------------------------------------------------

    def get_task(self, task_id: str) -> TaskRecord | None:
        """Return a copy of the TaskRecord for `task_id`, or None if absent."""
        with self._lock:
            record = self._tasks.get(task_id)
            return _copy_task_record(record) if record is not None else None

    def get_all_tasks(self) -> dict[str, TaskRecord]:
        """Return a dict mapping task_id to defensive copies of all TaskRecords."""
        with self._lock:
            return {tid: _copy_task_record(rec) for tid, rec in self._tasks.items()}

    def get_tasks_by_status(self, status: TaskStatus) -> list[TaskRecord]:
        """Return copies of all TaskRecords currently matching `status`."""
        with self._lock:
            return [_copy_task_record(rec) for rec in self._tasks.values() if rec.status == status]

    def mark_task_ready(self, task_id: str) -> TaskRecord:
        """Transition a PENDING task to READY and record its ready_at timestamp."""
        with self._lock:
            record = self._require_task_locked(task_id)
            if record.status == TaskStatus.PENDING:
                now = time.time()
                record.status = TaskStatus.READY
                if record.ready_at is None:
                    record.ready_at = now
                self.record_event(
                    "task_ready",
                    f"Task '{task_id}' is READY",
                    task_id=task_id,
                    timestamp=now,
                )
            return _copy_task_record(record)

    def mark_task_permanently_failed(self, task_id: str, error: str) -> TaskRecord:
        """Mark a task permanently FAILED with an error message."""
        with self._lock:
            record = self._require_task_locked(task_id)
            now = time.time()
            record.status = TaskStatus.FAILED
            record.error = error
            record.end_time = now
            if record.start_time is not None and record.duration_sec is None:
                record.duration_sec = max(0.0, now - record.start_time)
            self.record_event(
                "task_failed",
                f"Task '{task_id}' permanently FAILED: {error}",
                task_id=task_id,
                worker_id=record.assigned_worker_id,
                attempt_id=record.attempt_id,
                timestamp=now,
            )
            self._check_and_stamp_workflow_end_locked(now)
            return _copy_task_record(record)

    def assign_task(self, task_id: str, worker_id: str, data_moved_mb: float = 0.0) -> int:
        """Assign a READY task to an AVAILABLE worker, incrementing attempt_id."""
        with self._lock:
            record = self._require_task_locked(task_id)
            worker = self._require_worker_locked(worker_id)

            if record.status != TaskStatus.READY:
                raise ValueError(
                    f"Cannot assign task '{task_id}' in status '{record.status}'; expected READY"
                )
            if worker.status != WorkerStatus.AVAILABLE:
                raise ValueError(
                    f"Cannot assign task '{task_id}' to worker '{worker_id}' "
                    f"in status '{worker.status}'; expected AVAILABLE"
                )

            now = time.time()
            record.attempt_id += 1
            record.status = TaskStatus.RUNNING
            record.assigned_worker_id = worker_id
            record.start_time = now
            record.end_time = None
            record.duration_sec = None
            record.error = None
            record.data_moved_mb += float(data_moved_mb)

            worker.status = WorkerStatus.BUSY
            worker.current_task_id = task_id
            worker.current_attempt_id = record.attempt_id

            self.record_event(
                "task_assigned",
                f"Assigned task '{task_id}' (attempt {record.attempt_id}) to '{worker_id}'",
                task_id=task_id,
                worker_id=worker_id,
                attempt_id=record.attempt_id,
                timestamp=now,
            )
            return record.attempt_id

    # ------------------------------------------------------------------
    # Stale-attempt guarded completions and failures
    # ------------------------------------------------------------------

    def complete_task(
        self,
        task_id: str,
        attempt_id: int,
        result: Any = None,
        duration_sec: float | None = None,
    ) -> bool:
        """Complete a RUNNING task only if `attempt_id` matches the active attempt."""
        with self._lock:
            record = self._require_task_locked(task_id)
            now = time.time()

            if record.status != TaskStatus.RUNNING or record.attempt_id != attempt_id:
                self.record_event(
                    "stale_task_completion",
                    (
                        f"Ignored stale completion for task '{task_id}' "
                        f"(attempt={attempt_id}, current_attempt={record.attempt_id}, "
                        f"status={record.status})"
                    ),
                    task_id=task_id,
                    worker_id=record.assigned_worker_id,
                    attempt_id=attempt_id,
                    timestamp=now,
                )
                return False

            computed_duration = (
                float(duration_sec)
                if duration_sec is not None
                else (max(0.0, now - record.start_time) if record.start_time is not None else 0.0)
            )
            record.status = TaskStatus.COMPLETED
            record.end_time = now
            record.duration_sec = computed_duration
            record.result = result
            record.error = None

            worker_id = record.assigned_worker_id
            if worker_id is not None and worker_id in self._workers:
                worker = self._workers[worker_id]
                worker.busy_time_sec += computed_duration
                worker.tasks_completed += 1
                if (
                    worker.status != WorkerStatus.FAILED
                    and worker.current_task_id == task_id
                    and worker.current_attempt_id == attempt_id
                ):
                    worker.status = WorkerStatus.AVAILABLE
                    worker.current_task_id = None
                    worker.current_attempt_id = None

            self.record_event(
                "task_completed",
                f"Task '{task_id}' completed on '{worker_id}' (attempt {attempt_id})",
                task_id=task_id,
                worker_id=worker_id,
                attempt_id=attempt_id,
                timestamp=now,
            )
            self._check_and_stamp_workflow_end_locked(now)
            return True

    def fail_task_attempt(
        self,
        task_id: str,
        attempt_id: int,
        error: str,
        allow_retry: bool = True,
        count_retry: bool = True,
    ) -> bool:
        """Handle a RUNNING task failure only if `attempt_id` matches the active attempt."""
        with self._lock:
            record = self._require_task_locked(task_id)
            now = time.time()

            if record.status != TaskStatus.RUNNING or record.attempt_id != attempt_id:
                self.record_event(
                    "stale_task_failure",
                    (
                        f"Ignored stale failure for task '{task_id}' "
                        f"(attempt={attempt_id}, current_attempt={record.attempt_id}, "
                        f"status={record.status})"
                    ),
                    task_id=task_id,
                    worker_id=record.assigned_worker_id,
                    attempt_id=attempt_id,
                    timestamp=now,
                )
                return False

            worker_id = record.assigned_worker_id
            if worker_id is not None and worker_id in self._workers:
                worker = self._workers[worker_id]
                if (
                    worker.status == WorkerStatus.BUSY
                    and worker.current_task_id == task_id
                    and worker.current_attempt_id == attempt_id
                ):
                    if record.start_time is not None:
                        worker.busy_time_sec += max(0.0, now - record.start_time)
                    worker.status = WorkerStatus.AVAILABLE
                    worker.current_task_id = None
                    worker.current_attempt_id = None

            self.record_event(
                "task_attempt_failed",
                f"Task '{task_id}' attempt {attempt_id} failed on '{worker_id}': {error}",
                task_id=task_id,
                worker_id=worker_id,
                attempt_id=attempt_id,
                timestamp=now,
            )

            if allow_retry:
                self.requeue_task_for_retry(task_id, reason=error, count_retry=count_retry)
            else:
                self.mark_task_permanently_failed(task_id, error=error)
            return True

    def requeue_task_for_retry(
        self,
        task_id: str,
        reason: str,
        count_retry: bool = True,
    ) -> bool:
        """Increment retry_count (if `count_retry`) and requeue as READY or mark FAILED."""
        with self._lock:
            record = self._require_task_locked(task_id)
            now = time.time()
            if count_retry:
                record.retry_count += 1
            record.error = reason

            if record.retry_count <= record.max_retries:
                record.status = TaskStatus.READY
                record.assigned_worker_id = None
                record.start_time = None
                record.end_time = None
                record.duration_sec = None
                if record.ready_at is None:
                    record.ready_at = now
                self.record_event(
                    "task_requeued",
                    (
                        f"Task '{task_id}' requeued for retry "
                        f"({record.retry_count}/{record.max_retries}): {reason}"
                    ),
                    task_id=task_id,
                    attempt_id=record.attempt_id,
                    timestamp=now,
                )
                return True

            record.status = TaskStatus.FAILED
            record.end_time = now
            self.record_event(
                "task_failed",
                f"Task '{task_id}' exhausted retries ({record.max_retries}): {reason}",
                task_id=task_id,
                worker_id=record.assigned_worker_id,
                attempt_id=record.attempt_id,
                timestamp=now,
            )
            self._check_and_stamp_workflow_end_locked(now)
            return False

    # ------------------------------------------------------------------
    # Telemetry & snapshot
    # ------------------------------------------------------------------

    def record_event(
        self,
        event_type: str,
        message: str,
        task_id: str | None = None,
        worker_id: str | None = None,
        attempt_id: int | None = None,
        timestamp: float | None = None,
    ) -> ExecutionEvent:
        """Append a structured ExecutionEvent to the run log."""
        with self._lock:
            event = ExecutionEvent(
                timestamp=timestamp if timestamp is not None else time.time(),
                event_type=event_type,
                message=message,
                task_id=task_id,
                worker_id=worker_id,
                attempt_id=attempt_id,
            )
            self._events.append(event)
            return event

    def get_events(self) -> list[ExecutionEvent]:
        """Return a shallow copy of recorded ExecutionEvent objects."""
        with self._lock:
            return list(self._events)

    def record_controller_overhead(self, sec: float) -> None:
        """Accumulate controller scheduling/dispatch overhead in seconds."""
        with self._lock:
            self._controller_overhead_sec += max(0.0, float(sec))

    def record_recovery_time(self, sec: float) -> None:
        """Record a fault-recovery latency sample in seconds."""
        with self._lock:
            self._recovery_times_sec.append(max(0.0, float(sec)))

    def fail_workflow(self, reason: str) -> list[str]:
        """Terminate an active workflow as FAILED and mark unfinished tasks FAILED."""
        with self._lock:
            now = time.time()
            self._workflow_error = reason
            affected_task_ids: list[str] = []

            for task_id, record in self._tasks.items():
                if record.status in (TaskStatus.PENDING, TaskStatus.READY, TaskStatus.RUNNING):
                    if (
                        record.status == TaskStatus.RUNNING
                        and record.assigned_worker_id is not None
                        and record.assigned_worker_id in self._workers
                    ):
                        worker = self._workers[record.assigned_worker_id]
                        if worker.current_task_id == task_id:
                            worker.current_task_id = None
                            worker.current_attempt_id = None
                            if worker.status == WorkerStatus.BUSY:
                                worker.status = WorkerStatus.AVAILABLE
                    record.status = TaskStatus.FAILED
                    record.error = reason
                    record.end_time = now
                    if record.start_time is not None and record.duration_sec is None:
                        record.duration_sec = max(0.0, now - record.start_time)
                    affected_task_ids.append(task_id)

            self.record_event(
                "workflow_failed",
                reason,
                timestamp=now,
            )
            self._check_and_stamp_workflow_end_locked(now)
            return affected_task_ids

    def is_workflow_finished(self) -> bool:
        """Return True when a workflow is initialized and every task is COMPLETED or FAILED."""
        with self._lock:
            return self._is_workflow_finished_locked()

    def get_snapshot(self) -> dict[str, Any]:
        """Return a consistent, serializable snapshot of workflow, task, and worker state."""
        with self._lock:
            counts = {status.value: 0 for status in TaskStatus}
            for record in self._tasks.values():
                counts[record.status.value] += 1
            counts["total"] = len(self._tasks)
            finished = self._is_workflow_finished_locked()
            workflow_failed = bool(
                self._workflow_error is not None
                or (finished and counts[TaskStatus.FAILED.value] > 0)
            )
            if workflow_failed and self._workflow_error is None:
                workflow_error = (
                    f"Workflow failed: {counts[TaskStatus.FAILED.value]} task(s) failed "
                    f"after exhausting retries (max_retries={self.config.max_retries})."
                )
            else:
                workflow_error = self._workflow_error

            tasks_view = {
                tid: {
                    "task_id": rec.spec.task_id,
                    "name": rec.spec.name,
                    "operation": rec.spec.operation,
                    "status": rec.status.value,
                    "assigned_worker_id": rec.assigned_worker_id,
                    "attempt_id": rec.attempt_id,
                    "retry_count": rec.retry_count,
                    "max_retries": rec.max_retries,
                    "duration_sec": rec.duration_sec,
                    "data_moved_mb": rec.data_moved_mb,
                    "error": rec.error,
                }
                for tid, rec in self._tasks.items()
            }

            workers_view = {
                wid: {
                    "worker_id": w.worker_id,
                    "name": w.name,
                    "capacity": w.capacity,
                    "status": w.status.value,
                    "pid": w.pid,
                    "current_task_id": w.current_task_id,
                    "current_attempt_id": w.current_attempt_id,
                    "last_heartbeat": w.last_heartbeat,
                    "tasks_completed": w.tasks_completed,
                    "failure_count": w.failure_count,
                    "busy_time_sec": w.busy_time_sec,
                    "local_datasets": sorted(w.local_datasets),
                }
                for wid, w in self._workers.items()
            }

            return {
                "workflow_id": self._workflow.workflow_id if self._workflow else None,
                "workflow_name": self._workflow.name if self._workflow else None,
                "finished": finished,
                "workflow_failed": workflow_failed,
                "workflow_error": workflow_error,
                "workflow_start_time": self._workflow_start_time,
                "workflow_end_time": self._workflow_end_time,
                "controller_overhead_sec": self._controller_overhead_sec,
                "recovery_times_sec": list(self._recovery_times_sec),
                "task_counts": counts,
                "tasks": tasks_view,
                "workers": workers_view,
                "events_count": len(self._events),
            }

    # ------------------------------------------------------------------
    # Internal helpers (caller must hold self._lock)
    # ------------------------------------------------------------------

    def _require_task_locked(self, task_id: str) -> TaskRecord:
        record = self._tasks.get(task_id)
        if record is None:
            raise KeyError(f"Unknown task_id '{task_id}'")
        return record

    def _require_worker_locked(self, worker_id: str) -> WorkerRecord:
        worker = self._workers.get(worker_id)
        if worker is None:
            raise KeyError(f"Unknown worker_id '{worker_id}'")
        return worker

    def _is_workflow_finished_locked(self) -> bool:
        if self._workflow is None or not self._tasks:
            return False
        return all(
            rec.status in (TaskStatus.COMPLETED, TaskStatus.FAILED)
            for rec in self._tasks.values()
        )

    def _check_and_stamp_workflow_end_locked(self, timestamp: float) -> None:
        if self._is_workflow_finished_locked() and self._workflow_end_time is None:
            self._workflow_end_time = timestamp
