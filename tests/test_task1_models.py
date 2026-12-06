"""Unit tests for Task 1: ForgeFlow core models and task/workflow catalog."""

from __future__ import annotations

import pytest

from forgeflow.models import (
    EngineConfig,
    ExecutionEvent,
    SchedulingPolicy,
    TaskRecord,
    TaskSpec,
    TaskStatus,
    WorkerProfile,
    WorkerRecord,
    WorkerStatus,
    WorkflowDef,
    WorkflowMetrics,
)
from forgeflow.tasks_catalog import (
    DEFAULT_WORKER_PROFILES,
    TASK_OPERATIONS,
    execute_operation,
    get_default_worker_profiles,
    get_preset_workflows,
)


def test_enums_values() -> None:
    """Verify all TaskStatus, WorkerStatus, and SchedulingPolicy enum members."""
    assert {s.name: s.value for s in TaskStatus} == {
        "PENDING": "pending",
        "READY": "ready",
        "RUNNING": "running",
        "COMPLETED": "completed",
        "FAILED": "failed",
    }
    assert {s.name: s.value for s in WorkerStatus} == {
        "AVAILABLE": "available",
        "BUSY": "busy",
        "FAILED": "failed",
    }
    assert SchedulingPolicy.ROUND_ROBIN == "round_robin"
    assert SchedulingPolicy.WORKER_AWARE == "worker_aware"
    assert len(SchedulingPolicy) == 2


def test_engine_config_defaults() -> None:
    """Verify EngineConfig default timeouts, retry count, and worker limits."""
    cfg = EngineConfig()
    assert cfg.heartbeat_interval_sec == 1.0
    assert cfg.heartbeat_timeout_sec == 3.0
    assert cfg.max_retries == 2
    assert cfg.default_workers == 3
    assert cfg.max_workers == 4


def test_task_and_worker_dataclasses() -> None:
    """Verify TaskSpec, TaskRecord, WorkerProfile, and WorkerRecord defaults and conversion."""
    spec = TaskSpec(
        task_id="t1",
        name="Task One",
        operation="ingest_dataset",
        dependencies=["t0"],
        input_data_key="raw_dataset",
        data_size_mb=50.0,
        base_duration_sec=0.2,
    )
    assert spec.simulate_error is False
    assert spec.metadata == {}

    record = TaskRecord(spec=spec)
    assert record.status == TaskStatus.PENDING
    assert record.assigned_worker_id is None
    assert record.attempt_id == 0
    assert record.retry_count == 0
    assert record.max_retries == 2
    assert record.ready_at is None
    assert record.start_time is None
    assert record.end_time is None
    assert record.duration_sec is None
    assert record.data_moved_mb == 0.0
    assert record.result is None
    assert record.error is None

    profile = WorkerProfile(
        worker_id="W1",
        name="Worker-1",
        capacity=1.5,
        local_datasets={"raw_dataset"},
    )
    worker_from_method = profile.to_record(last_heartbeat=12.5)
    worker_from_cls = WorkerRecord.from_profile(profile, last_heartbeat=12.5)
    assert worker_from_method == worker_from_cls
    assert worker_from_method.status == WorkerStatus.AVAILABLE
    assert worker_from_method.pid is None
    assert worker_from_method.current_task_id is None
    assert worker_from_method.current_attempt_id is None
    assert worker_from_method.last_heartbeat == 12.5
    assert worker_from_method.tasks_completed == 0
    assert worker_from_method.failure_count == 0
    assert worker_from_method.busy_time_sec == 0.0

    # Ensure WorkerRecord gets an independent copy of local_datasets.
    worker_from_method.local_datasets.add("extra")
    assert "extra" not in profile.local_datasets


def test_workflow_event_and_metrics_dataclasses() -> None:
    """Verify WorkflowDef, ExecutionEvent, and WorkflowMetrics dataclasses."""
    spec = TaskSpec(task_id="t1", name="T1", operation="ingest_dataset")
    wf = WorkflowDef(workflow_id="wf1", name="WF 1", tasks={"t1": spec})
    assert wf.workflow_id == "wf1"
    assert wf.name == "WF 1"
    assert "t1" in wf.tasks
    assert isinstance(wf.created_at, float)

    ev = ExecutionEvent(
        timestamp=100.0,
        event_type="task_started",
        message="Started t1",
        task_id="t1",
        worker_id="W1",
        attempt_id=1,
    )
    assert ev.task_id == "t1"
    assert ev.worker_id == "W1"
    assert ev.attempt_id == 1

    metrics = WorkflowMetrics()
    assert metrics.completion_time_sec == 0.0
    assert metrics.total_tasks == 0
    assert metrics.completed_tasks == 0
    assert metrics.failed_tasks == 0
    assert metrics.success_rate == 0.0
    assert metrics.total_retries == 0
    assert metrics.recovery_times_sec == []
    assert metrics.avg_recovery_time_sec == 0.0
    assert metrics.estimated_data_movement_mb == 0.0
    assert metrics.worker_utilization == {}
    assert metrics.controller_overhead_sec == 0.0


def test_default_worker_profiles() -> None:
    """Verify 3 default workers and 4th configurable worker with distinct capacities and datasets."""
    assert len(DEFAULT_WORKER_PROFILES) == 4

    default_three = get_default_worker_profiles()
    assert [w.worker_id for w in default_three] == ["W1", "W2", "W3"]
    assert [w.name for w in default_three] == ["Worker-1", "Worker-2", "Worker-3"]

    all_four = get_default_worker_profiles(4)
    assert [w.worker_id for w in all_four] == ["W1", "W2", "W3", "W4"]
    assert [w.name for w in all_four] == ["Worker-1", "Worker-2", "Worker-3", "Worker-4"]

    capacities = [w.capacity for w in all_four]
    assert capacities == [1.5, 1.0, 0.75, 1.25]
    assert len(set(capacities)) == 4

    expected_datasets = {
        "W1": {"raw_dataset", "features_cache", "model_a_data"},
        "W2": {"cleaned_dataset", "model_b_data"},
        "W3": {"eval_dataset"},
        "W4": {"raw_dataset", "eval_dataset"},
    }
    for worker in all_four:
        assert worker.local_datasets == expected_datasets[worker.worker_id]

    # Returned profiles should be fresh copies so mutations do not leak.
    all_four[0].local_datasets.add("mutated_key")
    assert "mutated_key" not in DEFAULT_WORKER_PROFILES[0].local_datasets

    with pytest.raises(ValueError):
        get_default_worker_profiles(0)
    with pytest.raises(ValueError):
        get_default_worker_profiles(5)


def test_preset_workflows_structure_and_dependencies() -> None:
    """Verify all 4 preset workflows exist with valid operations and exact DAG dependencies."""
    presets = get_preset_workflows()
    assert set(presets.keys()) == {
        "ml_pipeline",
        "chain",
        "fan_out_fan_in",
        "independent_branches",
    }

    for key, wf in presets.items():
        assert wf.workflow_id == key
        assert len(wf.tasks) > 0
        for task_id, spec in wf.tasks.items():
            assert spec.task_id == task_id
            assert spec.operation in TASK_OPERATIONS
            for dep in spec.dependencies:
                assert dep in wf.tasks

    # 1. ml_pipeline: Dataset -> Data Cleaning -> Feature Extraction -> [Model A, Model B] -> Evaluation -> Final Result
    ml = presets["ml_pipeline"].tasks
    assert set(ml.keys()) == {
        "dataset",
        "data_cleaning",
        "feature_extraction",
        "model_a",
        "model_b",
        "evaluation",
        "final_result",
    }
    assert ml["dataset"].dependencies == []
    assert ml["data_cleaning"].dependencies == ["dataset"]
    assert ml["feature_extraction"].dependencies == ["data_cleaning"]
    assert ml["model_a"].dependencies == ["feature_extraction"]
    assert ml["model_b"].dependencies == ["feature_extraction"]
    assert set(ml["evaluation"].dependencies) == {"model_a", "model_b"}
    assert ml["final_result"].dependencies == ["evaluation"]

    # 2. chain: 5-task sequential dependency chain
    chain = presets["chain"].tasks
    assert list(chain.keys()) == ["step_1", "step_2", "step_3", "step_4", "step_5"]
    assert chain["step_1"].dependencies == []
    assert chain["step_2"].dependencies == ["step_1"]
    assert chain["step_3"].dependencies == ["step_2"]
    assert chain["step_4"].dependencies == ["step_3"]
    assert chain["step_5"].dependencies == ["step_4"]

    # 3. fan_out_fan_in: scatter -> parallel shards -> gather
    fofi = presets["fan_out_fan_in"].tasks
    assert fofi["scatter"].dependencies == []
    shard_ids = [tid for tid in fofi if tid not in {"scatter", "gather"}]
    assert len(shard_ids) >= 3
    for shard_id in shard_ids:
        assert fofi[shard_id].dependencies == ["scatter"]
    assert set(fofi["gather"].dependencies) == set(shard_ids)

    # 4. independent_branches: 3 independent multi-step branches
    branches = presets["independent_branches"].tasks
    assert len(branches) == 9
    for prefix in ("branch_a", "branch_b", "branch_c"):
        ingest = f"{prefix}_ingest"
        transform = f"{prefix}_transform"
        agg = f"{prefix}_aggregate"
        assert branches[ingest].dependencies == []
        assert branches[transform].dependencies == [ingest]
        assert branches[agg].dependencies == [transform]


def test_execute_operations_capacity_scaling_and_errors() -> None:
    """Verify predefined operations execute, scale by capacity, and raise on simulate_error=True."""
    expected_ops = {
        "ingest_dataset",
        "clean_data",
        "extract_features",
        "train_model_a",
        "train_model_b",
        "evaluate_models",
        "aggregate_results",
        "transform_shard",
    }
    assert expected_ops.issubset(set(TASK_OPERATIONS.keys()))

    # Run all operations quickly with base_duration_sec=0.01
    for op_name in expected_ops:
        res = execute_operation(
            op_name,
            base_duration_sec=0.01,
            worker_capacity=1.5,
            input_data_key="raw_dataset",
            data_size_mb=10.0,
            metadata={"shard": 2},
        )
        assert res["operation"] == op_name
        assert res["status"] == "completed"
        assert res["worker_capacity"] == 1.5
        assert res["expected_duration_sec"] == pytest.approx(0.01 / 1.5, rel=1e-4)
        assert isinstance(res["checksum"], str) and len(res["checksum"]) == 16

    # Verify capacity scaling: higher capacity yields shorter expected & actual duration
    slow_res = execute_operation("clean_data", base_duration_sec=0.06, capacity=0.75)
    fast_res = execute_operation("clean_data", base_duration_sec=0.06, capacity=1.5)
    assert slow_res["expected_duration_sec"] == pytest.approx(0.08, rel=1e-4)
    assert fast_res["expected_duration_sec"] == pytest.approx(0.04, rel=1e-4)
    assert fast_res["actual_duration_sec"] < slow_res["actual_duration_sec"]

    # Verify simulate_error=True raises RuntimeError
    for op_name in expected_ops:
        with pytest.raises(RuntimeError, match="Simulated error"):
            execute_operation(op_name, base_duration_sec=0.01, simulate_error=True)

    # Verify invalid capacity and unknown operation error handling
    with pytest.raises(ValueError, match="positive"):
        execute_operation("ingest_dataset", base_duration_sec=0.01, capacity=0.0)
    with pytest.raises(KeyError):
        execute_operation("nonexistent_operation")
