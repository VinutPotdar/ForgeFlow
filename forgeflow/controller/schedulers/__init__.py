"""Modular scheduling policies and factory for ForgeFlow."""

from __future__ import annotations

from forgeflow.controller.schedulers.base import SchedulerPolicy, SchedulingDecision
from forgeflow.controller.schedulers.round_robin import RoundRobinPolicy
from forgeflow.controller.schedulers.worker_aware import WorkerAwarePolicy
from forgeflow.models import SchedulingPolicy as SchedulingPolicyEnum


def create_scheduler(policy: SchedulingPolicyEnum | str) -> SchedulerPolicy:
    """Instantiate a SchedulerPolicy from a SchedulingPolicy enum or string name."""
    key = (
        policy.value
        if isinstance(policy, SchedulingPolicyEnum)
        else str(policy).strip().lower()
    )
    if key == SchedulingPolicyEnum.ROUND_ROBIN.value:
        return RoundRobinPolicy()
    if key == SchedulingPolicyEnum.WORKER_AWARE.value:
        return WorkerAwarePolicy()
    raise ValueError(f"Unsupported scheduling policy: {policy!r}")


__all__ = [
    "RoundRobinPolicy",
    "SchedulerPolicy",
    "SchedulingDecision",
    "WorkerAwarePolicy",
    "create_scheduler",
]
