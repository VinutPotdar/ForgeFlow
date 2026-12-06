"""Base abstractions for ForgeFlow task scheduling policies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from forgeflow.models import TaskRecord, WorkerRecord, WorkerStatus


@dataclass(frozen=True)
class SchedulingDecision:
    """Result returned by a scheduling policy when choosing a worker for a task."""

    worker_id: str
    estimated_data_moved_mb: float
    reason: str


class SchedulerPolicy(ABC):
    """Abstract base class for pluggable task-to-worker scheduling policies."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Canonical policy identifier."""

    @abstractmethod
    def select_worker(
        self,
        task: TaskRecord,
        available_workers: list[WorkerRecord],
    ) -> SchedulingDecision | None:
        """Choose an eligible worker for `task`, or return None if none can accept it."""

    @staticmethod
    def filter_eligible_workers(available_workers: list[WorkerRecord]) -> list[WorkerRecord]:
        """Return workers that are AVAILABLE and not currently assigned a task."""
        return [
            worker
            for worker in available_workers
            if worker.status == WorkerStatus.AVAILABLE and worker.current_task_id is None
        ]

    @staticmethod
    def estimate_data_movement_mb(task: TaskRecord, worker: WorkerRecord) -> float:
        """Estimate MB of input data that must be transferred to execute `task` on `worker`."""
        input_key = task.spec.input_data_key
        if not input_key or input_key in worker.local_datasets:
            return 0.0
        return float(max(0.0, task.spec.data_size_mb))
