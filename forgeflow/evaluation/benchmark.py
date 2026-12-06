"""Headless real-execution benchmarking for ForgeFlow scheduling policies."""

from __future__ import annotations

import copy
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pandas as pd

from forgeflow.evaluation.metrics import metrics_to_dict
from forgeflow.models import (
    EngineConfig,
    SchedulingPolicy,
    TaskStatus,
    WorkflowDef,
    WorkflowMetrics,
)
from forgeflow.tasks_catalog import get_preset_workflows


@dataclass
class BenchmarkResult:
    """Single workflow execution benchmark outcome for a scheduling policy."""

    scenario_name: str
    workflow_id: str
    workflow_name: str
    policy: str
    failure_injected: bool
    trial_index: int
    metrics: WorkflowMetrics

    def to_dict(self) -> dict[str, Any]:
        """Flatten scenario metadata and metrics into a single dictionary."""
        row: dict[str, Any] = {
            "scenario_name": self.scenario_name,
            "workflow_id": self.workflow_id,
            "workflow_name": self.workflow_name,
            "policy": self.policy,
            "failure_injected": self.failure_injected,
            "trial_index": self.trial_index,
        }
        row.update(metrics_to_dict(self.metrics))
        return row


def _clone_workflow(workflow: WorkflowDef) -> WorkflowDef:
    """Return a deep copy of a WorkflowDef with a fresh created_at timestamp."""
    cloned = copy.deepcopy(workflow)
    cloned.created_at = time.time()
    return cloned


def _run_with_failure_injection(
    controller: Any,
    workflow: WorkflowDef,
    policy: SchedulingPolicy,
    timeout_sec: float = 60.0,
) -> WorkflowMetrics:
    """Run workflow while crashing the first worker observed executing a task."""
    controller.submit_workflow(workflow, policy=policy)
    controller.start_execution()

    stop_event = threading.Event()

    def _crash_first_running_worker() -> None:
        while not stop_event.is_set():
            snapshot = controller.get_snapshot()
            if snapshot.get("finished"):
                return
            tasks = snapshot.get("tasks", {})
            for task in tasks.values():
                if task.get("status") == TaskStatus.RUNNING.value:
                    worker_id = task.get("assigned_worker_id")
                    if worker_id:
                        controller.simulate_worker_crash(worker_id, immediate_detect=False)
                        return
            stop_event.wait(0.01)

    watcher = threading.Thread(
        target=_crash_first_running_worker,
        name="forgeflow-benchmark-failure-injector",
        daemon=True,
    )
    watcher.start()
    try:
        return controller.wait_for_completion(timeout_sec=timeout_sec)
    finally:
        stop_event.set()
        watcher.join(timeout=2.0)


def run_policy_comparison(
    workflows: dict[str, WorkflowDef] | None = None,
    policies: list[SchedulingPolicy] | None = None,
    num_workers: int = 3,
    trials: int = 1,
    inject_failure: bool = False,
    config: EngineConfig | None = None,
    progress_callback: Callable[[str], None] | None = None,
) -> list[BenchmarkResult]:
    """Execute real multi-process benchmark runs comparing scheduling policies."""
    if trials < 1:
        raise ValueError(f"trials must be >= 1, got {trials}")

    from forgeflow.controller.main_controller import MainController

    target_workflows = workflows if workflows is not None else get_preset_workflows()
    target_policies = (
        [SchedulingPolicy(p) for p in policies]
        if policies is not None
        else [SchedulingPolicy.ROUND_ROBIN, SchedulingPolicy.WORKER_AWARE]
    )

    results: list[BenchmarkResult] = []
    total_runs = len(target_workflows) * len(target_policies) * trials
    completed_runs = 0

    for scenario_name, workflow in target_workflows.items():
        for policy in target_policies:
            for trial_index in range(trials):
                if progress_callback is not None:
                    progress_callback(
                        f"[{completed_runs + 1}/{total_runs}] Running '{scenario_name}' "
                        f"with policy='{policy.value}' (trial {trial_index + 1}/{trials}, "
                        f"inject_failure={inject_failure})"
                    )

                controller = MainController(
                    config=config,
                    policy=policy,
                    num_workers=num_workers,
                )
                try:
                    controller.start_workers()
                    fresh_workflow = _clone_workflow(workflow)
                    if inject_failure:
                        metrics = _run_with_failure_injection(
                            controller,
                            fresh_workflow,
                            policy=policy,
                        )
                    else:
                        metrics = controller.run_workflow(
                            fresh_workflow,
                            policy=policy,
                        )
                finally:
                    controller.shutdown()

                results.append(
                    BenchmarkResult(
                        scenario_name=scenario_name,
                        workflow_id=workflow.workflow_id,
                        workflow_name=workflow.name,
                        policy=policy.value,
                        failure_injected=inject_failure,
                        trial_index=trial_index,
                        metrics=metrics,
                    )
                )
                completed_runs += 1

    return results


_DATAFRAME_COLUMNS = [
    "scenario_name",
    "workflow_id",
    "workflow_name",
    "policy",
    "failure_injected",
    "trial_index",
    "completion_time_sec",
    "total_tasks",
    "completed_tasks",
    "failed_tasks",
    "success_rate",
    "total_retries",
    "recovery_times_sec",
    "avg_recovery_time_sec",
    "estimated_data_movement_mb",
    "worker_utilization",
    "avg_worker_utilization",
    "controller_overhead_sec",
]

_SUMMARY_GROUP_COLUMNS = [
    "scenario_name",
    "workflow_id",
    "policy",
    "failure_injected",
]

_SUMMARY_METRIC_COLUMNS = [
    "completion_time_sec",
    "success_rate",
    "avg_recovery_time_sec",
    "estimated_data_movement_mb",
    "avg_worker_utilization",
    "controller_overhead_sec",
    "total_retries",
]


def comparison_dataframe(results: list[BenchmarkResult]) -> pd.DataFrame:
    """Convert a list of BenchmarkResult objects into a flat pandas DataFrame."""
    if not results:
        return pd.DataFrame(columns=_DATAFRAME_COLUMNS)
    return pd.DataFrame([result.to_dict() for result in results])


def summarize_comparison(results: list[BenchmarkResult]) -> pd.DataFrame:
    """Aggregate benchmark results by scenario, workflow, policy, and failure mode."""
    df = comparison_dataframe(results)
    if df.empty:
        return pd.DataFrame(columns=_SUMMARY_GROUP_COLUMNS + _SUMMARY_METRIC_COLUMNS)
    return df.groupby(_SUMMARY_GROUP_COLUMNS, as_index=False, sort=False)[
        _SUMMARY_METRIC_COLUMNS
    ].mean()
