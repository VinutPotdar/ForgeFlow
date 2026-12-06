"""Worker-aware, data-locality and capacity-sensitive scheduling policy."""

from __future__ import annotations

from forgeflow.controller.schedulers.base import SchedulerPolicy, SchedulingDecision
from forgeflow.models import SchedulingPolicy as SchedulingPolicyEnum
from forgeflow.models import TaskRecord, WorkerRecord


class WorkerAwarePolicy(SchedulerPolicy):
    """Selects the worker minimizing execution time, data transfer, and health penalties.

    Cost model per eligible worker:
        exec_time_cost = max(0.01, task.spec.base_duration_sec) / max(0.1, worker.capacity)
        data_transfer_cost = data_moved_mb * transfer_weight_sec_per_mb
        health_penalty = worker.failure_count * failure_penalty_sec
        total_cost = exec_time_cost + data_transfer_cost + health_penalty
    """

    def __init__(
        self,
        transfer_weight_sec_per_mb: float = 0.01,
        failure_penalty_sec: float = 0.5,
    ) -> None:
        self.transfer_weight_sec_per_mb = float(transfer_weight_sec_per_mb)
        self.failure_penalty_sec = float(failure_penalty_sec)

    @property
    def name(self) -> str:
        return SchedulingPolicyEnum.WORKER_AWARE.value

    def score_worker(
        self,
        task: TaskRecord,
        worker: WorkerRecord,
    ) -> tuple[float, float, float, float, float]:
        """Compute (total_cost, exec_time_cost, data_transfer_cost, health_penalty, data_moved_mb)."""
        data_moved_mb = self.estimate_data_movement_mb(task, worker)
        exec_time_cost = max(0.01, float(task.spec.base_duration_sec)) / max(
            0.1, float(worker.capacity)
        )
        data_transfer_cost = data_moved_mb * self.transfer_weight_sec_per_mb
        health_penalty = float(worker.failure_count) * self.failure_penalty_sec
        total_cost = exec_time_cost + data_transfer_cost + health_penalty
        return (
            total_cost,
            exec_time_cost,
            data_transfer_cost,
            health_penalty,
            data_moved_mb,
        )

    def select_worker(
        self,
        task: TaskRecord,
        available_workers: list[WorkerRecord],
    ) -> SchedulingDecision | None:
        eligible = self.filter_eligible_workers(available_workers)
        if not eligible:
            return None

        scored: list[tuple[tuple[float, float, str], WorkerRecord, tuple[float, float, float, float, float]]] = []
        for worker in eligible:
            components = self.score_worker(task, worker)
            total_cost = components[0]
            sort_key = (round(total_cost, 9), -float(worker.capacity), worker.worker_id)
            scored.append((sort_key, worker, components))

        scored.sort(key=lambda item: item[0])
        _, best_worker, (total_cost, exec_cost, transfer_cost, health_pen, data_moved_mb) = scored[0]

        locality = "local_hit" if data_moved_mb == 0.0 and task.spec.input_data_key else "remote_fetch"
        reason = (
            f"worker_aware: selected '{best_worker.worker_id}' "
            f"(total_cost={total_cost:.3f}s = exec {exec_cost:.3f}s "
            f"+ transfer {transfer_cost:.3f}s [{locality}, {data_moved_mb:.1f} MB] "
            f"+ health {health_pen:.3f}s; cap={best_worker.capacity:.2f}, "
            f"failures={best_worker.failure_count})"
        )
        return SchedulingDecision(
            worker_id=best_worker.worker_id,
            estimated_data_moved_mb=data_moved_mb,
            reason=reason,
        )
