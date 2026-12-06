"""Coordinator helper that binds ready tasks to available workers via a scheduling policy."""

from __future__ import annotations

from collections.abc import Callable

from forgeflow.controller.schedulers import SchedulerPolicy, create_scheduler
from forgeflow.controller.state_manager import WorkflowStateManager
from forgeflow.models import SchedulingPolicy, TaskRecord, TaskSpec, TaskStatus

DispatchCallback = Callable[[str, str, int, TaskSpec], None]


class TaskAssignment:
    """Assigns READY tasks to AVAILABLE workers using the configured SchedulerPolicy."""

    def __init__(
        self,
        state_manager: WorkflowStateManager,
        policy: SchedulerPolicy | SchedulingPolicy | str = SchedulingPolicy.ROUND_ROBIN,
    ) -> None:
        self._state_manager = state_manager
        self._policy: SchedulerPolicy = self._resolve_policy(policy)

    @property
    def policy(self) -> SchedulerPolicy:
        """Return the active SchedulerPolicy instance."""
        return self._policy

    def set_policy(self, policy: SchedulerPolicy | SchedulingPolicy | str) -> None:
        """Switch the active scheduling policy by instance, enum, or name."""
        self._policy = self._resolve_policy(policy)

    def assign_ready_tasks(
        self,
        dispatch_callback: DispatchCallback | None = None,
    ) -> list[tuple[str, str, int]]:
        """Match READY tasks with AVAILABLE workers and invoke optional dispatch callback."""
        ready_tasks: list[TaskRecord] = sorted(
            self._state_manager.get_tasks_by_status(TaskStatus.READY),
            key=lambda task: (0.0 if task.ready_at is None else task.ready_at, task.spec.task_id),
        )
        available_workers = list(self._state_manager.get_available_workers())
        assignments: list[tuple[str, str, int]] = []

        for task in ready_tasks:
            if not available_workers:
                break

            decision = self._policy.select_worker(task, available_workers)
            if decision is None:
                continue

            task_id = task.spec.task_id
            attempt_id = self._state_manager.assign_task(
                task_id,
                decision.worker_id,
                data_moved_mb=decision.estimated_data_moved_mb,
            )
            self._state_manager.record_event(
                "scheduler_decision",
                decision.reason,
                task_id=task_id,
                worker_id=decision.worker_id,
                attempt_id=attempt_id,
            )
            available_workers = [
                worker for worker in available_workers if worker.worker_id != decision.worker_id
            ]
            assignments.append((task_id, decision.worker_id, attempt_id))

            if dispatch_callback is not None:
                dispatch_callback(task_id, decision.worker_id, attempt_id, task.spec)

        return assignments

    @staticmethod
    def _resolve_policy(policy: SchedulerPolicy | SchedulingPolicy | str) -> SchedulerPolicy:
        """Resolve a policy instance, enum, or string identifier into a SchedulerPolicy."""
        if isinstance(policy, SchedulerPolicy):
            return policy
        return create_scheduler(policy)
