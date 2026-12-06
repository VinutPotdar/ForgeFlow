"""Core data models for the ForgeFlow distributed workflow execution engine."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class TaskStatus(StrEnum):
    """Lifecycle states of a workflow task."""

    PENDING = "pending"
    READY = "ready"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class WorkerStatus(StrEnum):
    """Operational states of a worker process."""

    AVAILABLE = "available"
    BUSY = "busy"
    FAILED = "failed"


class SchedulingPolicy(StrEnum):
    """Supported task scheduling policies."""

    ROUND_ROBIN = "round_robin"
    WORKER_AWARE = "worker_aware"


@dataclass
class EngineConfig:
    """Configuration parameters for the ForgeFlow execution controller."""

    heartbeat_interval_sec: float = 1.0
    heartbeat_timeout_sec: float = 3.0
    worker_recovery_timeout_sec: float = 5.0
    max_retries: int = 2
    default_workers: int = 3
    max_workers: int = 4


@dataclass
class TaskSpec:
    """Static definition of a single task node in a workflow DAG."""

    task_id: str
    name: str
    operation: str
    dependencies: list[str] = field(default_factory=list)
    input_data_key: str = ""
    data_size_mb: float = 0.0
    base_duration_sec: float = 0.25
    simulate_error: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TaskRecord:
    """Runtime execution state and telemetry for a task."""

    spec: TaskSpec
    status: TaskStatus = TaskStatus.PENDING
    assigned_worker_id: str | None = None
    attempt_id: int = 0
    retry_count: int = 0
    max_retries: int = 2
    ready_at: float | None = None
    start_time: float | None = None
    end_time: float | None = None
    duration_sec: float | None = None
    data_moved_mb: float = 0.0
    result: Any = None
    error: str | None = None


@dataclass
class WorkerProfile:
    """Static profile describing a worker's capacity and cached datasets."""

    worker_id: str
    name: str
    capacity: float = 1.0
    local_datasets: set[str] = field(default_factory=set)

    def to_record(self, last_heartbeat: float = 0.0) -> WorkerRecord:
        """Create a mutable runtime WorkerRecord from this profile."""
        return WorkerRecord(
            worker_id=self.worker_id,
            name=self.name,
            capacity=self.capacity,
            local_datasets=set(self.local_datasets),
            last_heartbeat=last_heartbeat,
        )


@dataclass
class WorkerRecord:
    """Runtime state and telemetry for an active or failed worker."""

    worker_id: str
    name: str
    capacity: float = 1.0
    local_datasets: set[str] = field(default_factory=set)
    status: WorkerStatus = WorkerStatus.AVAILABLE
    pid: int | None = None
    current_task_id: str | None = None
    current_attempt_id: int | None = None
    last_heartbeat: float = 0.0
    tasks_completed: int = 0
    failure_count: int = 0
    busy_time_sec: float = 0.0

    @classmethod
    def from_profile(cls, profile: WorkerProfile, last_heartbeat: float = 0.0) -> WorkerRecord:
        """Instantiate a WorkerRecord from a WorkerProfile."""
        return profile.to_record(last_heartbeat=last_heartbeat)


@dataclass
class WorkflowDef:
    """Definition of a DAG workflow composed of named TaskSpec nodes."""

    workflow_id: str
    name: str
    tasks: dict[str, TaskSpec] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)


@dataclass
class ExecutionEvent:
    """Structured event emitted during workflow execution."""

    timestamp: float
    event_type: str
    message: str
    task_id: str | None = None
    worker_id: str | None = None
    attempt_id: int | None = None


@dataclass
class WorkflowMetrics:
    """Aggregated performance and reliability metrics for a workflow run."""

    completion_time_sec: float = 0.0
    total_tasks: int = 0
    completed_tasks: int = 0
    failed_tasks: int = 0
    success_rate: float = 0.0
    total_retries: int = 0
    recovery_times_sec: list[float] = field(default_factory=list)
    avg_recovery_time_sec: float = 0.0
    estimated_data_movement_mb: float = 0.0
    worker_utilization: dict[str, float] = field(default_factory=dict)
    controller_overhead_sec: float = 0.0
