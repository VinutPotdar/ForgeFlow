"""Round-robin task scheduling policy."""

from __future__ import annotations

import threading

from forgeflow.controller.schedulers.base import SchedulerPolicy, SchedulingDecision
from forgeflow.models import SchedulingPolicy as SchedulingPolicyEnum
from forgeflow.models import TaskRecord, WorkerRecord


class RoundRobinPolicy(SchedulerPolicy):
    """Distributes tasks fairly across eligible workers in sorted worker_id order."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._last_selected_worker_id: str | None = None

    @property
    def name(self) -> str:
        return SchedulingPolicyEnum.ROUND_ROBIN.value

    def select_worker(
        self,
        task: TaskRecord,
        available_workers: list[WorkerRecord],
    ) -> SchedulingDecision | None:
        eligible = sorted(
            self.filter_eligible_workers(available_workers),
            key=lambda worker: worker.worker_id,
        )
        if not eligible:
            return None

        with self._lock:
            chosen = eligible[0]
            if self._last_selected_worker_id is not None:
                for candidate in eligible:
                    if candidate.worker_id > self._last_selected_worker_id:
                        chosen = candidate
                        break
            self._last_selected_worker_id = chosen.worker_id

        data_moved_mb = self.estimate_data_movement_mb(task, chosen)
        reason = (
            f"round_robin: rotated to '{chosen.worker_id}' "
            f"(capacity={chosen.capacity:.2f}, data_moved={data_moved_mb:.1f} MB)"
        )
        return SchedulingDecision(
            worker_id=chosen.worker_id,
            estimated_data_moved_mb=data_moved_mb,
            reason=reason,
        )
