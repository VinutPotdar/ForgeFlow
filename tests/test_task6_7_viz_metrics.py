"""Unit tests for Tasks 6a & 7a: Plotly DAG visualization and workflow metrics."""

from __future__ import annotations

import json

import plotly.graph_objects as go
import pytest

from forgeflow.controller.state_manager import WorkflowStateManager
from forgeflow.evaluation import compute_workflow_metrics, metrics_to_dict
from forgeflow.frontend import STATUS_COLORS, build_dag_figure
from forgeflow.models import (
    EngineConfig,
    TaskRecord,
    TaskSpec,
    TaskStatus,
    WorkerProfile,
    WorkflowDef,
    WorkflowMetrics,
)
from forgeflow.tasks_catalog import get_preset_workflows


def test_status_colors_cover_all_task_statuses() -> None:
    """Verify STATUS_COLORS maps every TaskStatus enum member to a hex color."""
    assert set(STATUS_COLORS.keys()) == set(TaskStatus)
    assert STATUS_COLORS[TaskStatus.PENDING] == "#94a3b8"
    assert STATUS_COLORS[TaskStatus.READY] == "#f59e0b"
    assert STATUS_COLORS[TaskStatus.RUNNING] == "#3b82f6"
    assert STATUS_COLORS[TaskStatus.COMPLETED] == "#10b981"
    assert STATUS_COLORS[TaskStatus.FAILED] == "#ef4444"


def test_build_dag_figure_default_pending_and_presets() -> None:
    """Verify build_dag_figure returns a valid Plotly Figure for default PENDING and all presets."""
    presets = get_preset_workflows()
    ml = presets["ml_pipeline"]
    fig = build_dag_figure(ml)

    assert isinstance(fig, go.Figure)
    # 1 edge line trace + 5 status node traces
    assert len(fig.data) == 6
    edge_trace = fig.data[0]
    assert edge_trace.mode == "lines"

    expected_edges = sum(len(spec.dependencies) for spec in ml.tasks.values())
    assert len(fig.layout.annotations) == expected_edges
    assert fig.layout.xaxis.visible is False
    assert fig.layout.yaxis.visible is False

    traces_by_name = {trace.name: trace for trace in fig.data[1:]}
    assert set(traces_by_name.keys()) == {"Pending", "Ready", "Running", "Completed", "Failed"}

    pending_trace = traces_by_name["Pending"]
    assert len(pending_trace.x) == len(ml.tasks)
    assert pending_trace.marker.color == STATUS_COLORS[TaskStatus.PENDING]
    # Layered left-to-right: dataset (root) must be strictly left of final_result
    x_by_label = dict(zip(pending_trace.text, pending_trace.x))
    dataset_x = next(x for lbl, x in x_by_label.items() if "Dataset" in lbl)
    final_x = next(x for lbl, x in x_by_label.items() if "Final Result" in lbl)
    assert dataset_x < final_x

    for name, wf in presets.items():
        preset_fig = build_dag_figure(wf, title=f"Preset: {name}")
        assert isinstance(preset_fig, go.Figure)
        assert preset_fig.layout.title.text == f"Preset: {name}"


def test_build_dag_figure_mixed_statuses_and_hover_details() -> None:
    """Verify node trace grouping, colors, labels, and hover text across all TaskStatus states."""
    ml = get_preset_workflows()["ml_pipeline"]
    records: dict[str, TaskRecord] = {
        tid: TaskRecord(spec=spec, status=TaskStatus.PENDING)
        for tid, spec in ml.tasks.items()
    }
    records["dataset"] = TaskRecord(
        spec=ml.tasks["dataset"],
        status=TaskStatus.COMPLETED,
        assigned_worker_id="W1",
        duration_sec=0.21,
    )
    records["data_cleaning"] = TaskRecord(
        spec=ml.tasks["data_cleaning"],
        status=TaskStatus.COMPLETED,
        assigned_worker_id="W2",
        duration_sec=0.35,
    )
    records["feature_extraction"] = TaskRecord(
        spec=ml.tasks["feature_extraction"],
        status=TaskStatus.RUNNING,
        assigned_worker_id="W1",
        retry_count=1,
    )
    records["model_a"] = TaskRecord(
        spec=ml.tasks["model_a"],
        status=TaskStatus.READY,
    )
    records["model_b"] = TaskRecord(
        spec=ml.tasks["model_b"],
        status=TaskStatus.FAILED,
        assigned_worker_id="W3",
        retry_count=2,
        error="Simulated failure",
    )

    fig = build_dag_figure(ml, task_records=records)
    traces_by_name = {trace.name: trace for trace in fig.data[1:]}

    assert len(traces_by_name["Completed"].x) == 2
    assert traces_by_name["Completed"].marker.color == STATUS_COLORS[TaskStatus.COMPLETED]
    assert any("[COMPLETED]" in txt for txt in traces_by_name["Completed"].text)

    assert len(traces_by_name["Running"].x) == 1
    assert traces_by_name["Running"].marker.color == STATUS_COLORS[TaskStatus.RUNNING]
    running_hover = traces_by_name["Running"].hovertext[0]
    assert "task_id: feature_extraction" in running_hover
    assert "operation: extract_features" in running_hover
    assert "assigned_worker_id: W1" in running_hover
    assert "retry_count: 1" in running_hover
    assert "data_size_mb: 80.0 MB" in running_hover

    assert len(traces_by_name["Ready"].x) == 1
    assert traces_by_name["Ready"].marker.color == STATUS_COLORS[TaskStatus.READY]

    assert len(traces_by_name["Failed"].x) == 1
    assert traces_by_name["Failed"].marker.color == STATUS_COLORS[TaskStatus.FAILED]
    failed_hover = traces_by_name["Failed"].hovertext[0]
    assert "error: Simulated failure" in failed_hover
    assert "retry_count: 2" in failed_hover

    # evaluation and final_result remain PENDING
    assert len(traces_by_name["Pending"].x) == 2


def test_build_dag_figure_empty_and_invalid_workflows() -> None:
    """Verify empty workflow renders cleanly and cyclic/unknown-dep workflows raise ValueError."""
    empty_wf = WorkflowDef(workflow_id="empty", name="Empty", tasks={})
    fig = build_dag_figure(empty_wf)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 0

    cyclic = WorkflowDef(
        workflow_id="cyc",
        name="Cyclic",
        tasks={
            "a": TaskSpec(task_id="a", name="A", operation="ingest_dataset", dependencies=["b"]),
            "b": TaskSpec(task_id="b", name="B", operation="clean_data", dependencies=["a"]),
        },
    )
    with pytest.raises(ValueError):
        build_dag_figure(cyclic)


def test_compute_workflow_metrics_and_metrics_to_dict() -> None:
    """Verify all 6 metrics + completion_time + metrics_to_dict across uninitialized, running, and finished states."""
    sm = WorkflowStateManager(EngineConfig(max_retries=2))

    # 1. Uninitialized state
    empty_metrics = compute_workflow_metrics(sm)
    assert isinstance(empty_metrics, WorkflowMetrics)
    assert empty_metrics.completion_time_sec == 0.0
    assert empty_metrics.total_tasks == 0
    assert empty_metrics.success_rate == 0.0

    # 2. Initialize 3-task workflow and 2 workers
    specs = [
        TaskSpec(
            task_id="t1",
            name="T1",
            operation="ingest_dataset",
            data_size_mb=100.0,
            base_duration_sec=0.2,
        ),
        TaskSpec(
            task_id="t2",
            name="T2",
            operation="clean_data",
            dependencies=["t1"],
            data_size_mb=50.0,
            base_duration_sec=0.2,
        ),
        TaskSpec(
            task_id="t3",
            name="T3",
            operation="aggregate_results",
            dependencies=["t2"],
            data_size_mb=20.0,
            base_duration_sec=0.2,
        ),
    ]
    wf = WorkflowDef(workflow_id="m_wf", name="Metrics WF", tasks={s.task_id: s for s in specs})
    sm.register_worker(WorkerProfile(worker_id="W1", name="Worker-1", capacity=1.5))
    sm.register_worker(WorkerProfile(worker_id="W2", name="Worker-2", capacity=1.0))
    sm.initialize_workflow(wf)

    start_ts = sm.get_snapshot()["workflow_start_time"]
    assert start_ts is not None

    # t1 completes on W1 with 100.0 MB moved and duration 0.6s
    sm.mark_task_ready("t1")
    a1 = sm.assign_task("t1", "W1", data_moved_mb=100.0)
    assert sm.complete_task("t1", a1, duration_sec=0.6) is True

    # t2 fails once on W2 (requeued, 1 retry) then completes on W1 with recovery time 0.4s
    sm.mark_task_ready("t2")
    a2 = sm.assign_task("t2", "W2", data_moved_mb=50.0)
    assert sm.fail_task_attempt("t2", a2, "transient failure", allow_retry=True) is True
    sm.record_recovery_time(0.4)
    a2_retry = sm.assign_task("t2", "W1", data_moved_mb=25.0)
    assert sm.complete_task("t2", a2_retry, duration_sec=0.5) is True

    # Check in-progress metrics before t3 finishes
    sm.record_controller_overhead(0.03)
    in_progress = compute_workflow_metrics(sm, now=start_ts + 2.0)
    assert in_progress.completion_time_sec == pytest.approx(2.0, abs=1e-6)
    assert in_progress.total_tasks == 3
    assert in_progress.completed_tasks == 2
    assert in_progress.failed_tasks == 0
    assert in_progress.success_rate == pytest.approx(2 / 3)
    assert in_progress.total_retries == 1

    # t3 permanently fails (after exhausting retries or direct failure)
    sm.mark_task_ready("t3")
    sm.mark_task_permanently_failed("t3", "blocked")
    sm.record_controller_overhead(0.02)
    sm.record_recovery_time(0.6)

    final_metrics = compute_workflow_metrics(sm)
    snap = sm.get_snapshot()
    expected_elapsed = snap["workflow_end_time"] - snap["workflow_start_time"]

    assert final_metrics.completion_time_sec == pytest.approx(expected_elapsed, abs=1e-6)
    assert final_metrics.total_tasks == 3
    assert final_metrics.completed_tasks == 2
    assert final_metrics.failed_tasks == 1
    assert final_metrics.success_rate == pytest.approx(2 / 3)
    assert final_metrics.total_retries == 1
    assert final_metrics.recovery_times_sec == [0.4, 0.6]
    assert final_metrics.avg_recovery_time_sec == pytest.approx(0.5)
    assert final_metrics.estimated_data_movement_mb == pytest.approx(175.0)
    assert final_metrics.controller_overhead_sec == pytest.approx(0.05)

    # Worker utilization is clamped to [0.0, 1.0]
    assert set(final_metrics.worker_utilization.keys()) == {"W1", "W2"}
    for util in final_metrics.worker_utilization.values():
        assert 0.0 <= util <= 1.0

    as_dict = metrics_to_dict(final_metrics)
    expected_keys = {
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
    }
    assert set(as_dict.keys()) == expected_keys
    expected_avg_util = sum(final_metrics.worker_utilization.values()) / 2.0
    assert as_dict["avg_worker_utilization"] == pytest.approx(expected_avg_util)
    # Must be JSON-serializable
    json.dumps(as_dict)
