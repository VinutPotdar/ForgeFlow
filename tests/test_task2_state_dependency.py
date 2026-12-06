"""Unit and integration tests for Task 2: DependencyManager and WorkflowStateManager."""

from __future__ import annotations

import networkx as nx
import pytest

from forgeflow.controller.dependency_manager import DependencyManager, WorkflowValidationError
from forgeflow.controller.state_manager import WorkflowStateManager
from forgeflow.models import (
    EngineConfig,
    TaskSpec,
    TaskStatus,
    WorkerProfile,
    WorkerStatus,
    WorkflowDef,
)
from forgeflow.tasks_catalog import get_default_worker_profiles, get_preset_workflows


def _make_workflow(workflow_id: str, specs: list[TaskSpec]) -> WorkflowDef:
    return WorkflowDef(
        workflow_id=workflow_id,
        name=workflow_id,
        tasks={s.task_id: s for s in specs},
    )


def test_dependency_manager_valid_dags_and_topological_order() -> None:
    """Verify valid DAGs (ml_pipeline, fan_out_fan_in) produce valid DiGraphs and topological order."""
    dep_mgr = DependencyManager()
    presets = get_preset_workflows()

    for key in ("ml_pipeline", "fan_out_fan_in"):
        wf = presets[key]
        graph = dep_mgr.validate_workflow(wf)
        assert isinstance(graph, nx.DiGraph)
        assert set(graph.nodes) == set(wf.tasks.keys())
        assert nx.is_directed_acyclic_graph(graph)

        topo = dep_mgr.get_topological_order(wf)
        assert set(topo) == set(wf.tasks.keys())
        pos = {tid: idx for idx, tid in enumerate(topo)}
        for tid, spec in wf.tasks.items():
            for dep in spec.dependencies:
                assert graph.has_edge(dep, tid)
                assert pos[dep] < pos[tid]


@pytest.mark.parametrize(
    ("name", "specs", "expected_substr"),
    [
        ("empty_workflow", [], "empty"),
        (
            "self_dependency",
            [TaskSpec(task_id="a", name="A", operation="ingest_dataset", dependencies=["a"])],
            "self-dependency",
        ),
        (
            "unknown_dependency",
            [TaskSpec(task_id="a", name="A", operation="ingest_dataset", dependencies=["ghost"])],
            "unknown task 'ghost'",
        ),
        (
            "two_node_cycle",
            [
                TaskSpec(task_id="a", name="A", operation="ingest_dataset", dependencies=["b"]),
                TaskSpec(task_id="b", name="B", operation="clean_data", dependencies=["a"]),
            ],
            "cycle",
        ),
        (
            "three_node_cycle",
            [
                TaskSpec(task_id="a", name="A", operation="ingest_dataset", dependencies=["c"]),
                TaskSpec(task_id="b", name="B", operation="clean_data", dependencies=["a"]),
                TaskSpec(task_id="c", name="C", operation="extract_features", dependencies=["b"]),
            ],
            "cycle",
        ),
    ],
)
def test_dependency_manager_rejects_invalid_workflows(
    name: str,
    specs: list[TaskSpec],
    expected_substr: str,
) -> None:
    """Verify cycles, self-dependencies, unknown deps, and empty workflows raise WorkflowValidationError."""
    dep_mgr = DependencyManager()
    wf = _make_workflow(name, specs)
    with pytest.raises(WorkflowValidationError, match=expected_substr):
        dep_mgr.validate_workflow(wf)


def test_dependency_manager_release_ready_tasks_ml_pipeline() -> None:
    """Verify ml_pipeline releases root first, then parallel Model A & B only after Feature Extraction."""
    dep_mgr = DependencyManager()
    state = WorkflowStateManager()
    wf = get_preset_workflows()["ml_pipeline"]
    state.initialize_workflow(wf)
    w1, w2 = get_default_worker_profiles(2)
    state.register_worker(w1)
    state.register_worker(w2)

    # Initially only root 'dataset' is ready.
    assert dep_mgr.release_ready_tasks(wf, state) == ["dataset"]
    assert state.get_task("dataset").status == TaskStatus.READY
    assert state.get_task("data_cleaning").status == TaskStatus.PENDING

    # Re-running release while 'dataset' is READY/RUNNING should release nothing new.
    a1 = state.assign_task("dataset", w1.worker_id)
    assert dep_mgr.release_ready_tasks(wf, state) == []
    assert state.complete_task("dataset", a1) is True

    # Next: data_cleaning -> feature_extraction
    assert dep_mgr.release_ready_tasks(wf, state) == ["data_cleaning"]
    a2 = state.assign_task("data_cleaning", w1.worker_id)
    assert state.complete_task("data_cleaning", a2) is True

    assert dep_mgr.release_ready_tasks(wf, state) == ["feature_extraction"]
    a3 = state.assign_task("feature_extraction", w1.worker_id)
    assert state.complete_task("feature_extraction", a3) is True

    # After feature_extraction completes, BOTH model_a and model_b become ready in parallel.
    released_models = dep_mgr.release_ready_tasks(wf, state)
    assert set(released_models) == {"model_a", "model_b"}
    assert state.get_task("evaluation").status == TaskStatus.PENDING

    # Completing only model_a must NOT release evaluation yet.
    ma_attempt = state.assign_task("model_a", w1.worker_id)
    mb_attempt = state.assign_task("model_b", w2.worker_id)
    assert state.complete_task("model_a", ma_attempt) is True
    assert dep_mgr.release_ready_tasks(wf, state) == []
    assert state.get_task("evaluation").status == TaskStatus.PENDING

    # Completing model_b unblocks evaluation, then final_result.
    assert state.complete_task("model_b", mb_attempt) is True
    assert dep_mgr.release_ready_tasks(wf, state) == ["evaluation"]
    eval_attempt = state.assign_task("evaluation", w1.worker_id)
    assert state.complete_task("evaluation", eval_attempt) is True

    assert dep_mgr.release_ready_tasks(wf, state) == ["final_result"]
    final_attempt = state.assign_task("final_result", w1.worker_id)
    assert state.complete_task("final_result", final_attempt) is True
    assert state.is_workflow_finished() is True


def test_dependency_manager_propagate_upstream_failures() -> None:
    """Verify permanent failure on an upstream task cascades to all downstream dependents."""
    dep_mgr = DependencyManager()
    state = WorkflowStateManager()
    wf = get_preset_workflows()["ml_pipeline"]
    state.initialize_workflow(wf)
    w1 = get_default_worker_profiles(1)[0]
    state.register_worker(w1)

    # Complete dataset & data_cleaning, then permanently fail feature_extraction.
    dep_mgr.release_ready_tasks(wf, state)
    a1 = state.assign_task("dataset", w1.worker_id)
    state.complete_task("dataset", a1)

    dep_mgr.release_ready_tasks(wf, state)
    a2 = state.assign_task("data_cleaning", w1.worker_id)
    state.complete_task("data_cleaning", a2)

    dep_mgr.release_ready_tasks(wf, state)
    a3 = state.assign_task("feature_extraction", w1.worker_id)
    state.fail_task_attempt("feature_extraction", a3, error="corrupt features", allow_retry=False)

    cascaded = dep_mgr.propagate_upstream_failures(wf, state)
    assert set(cascaded) == {"model_a", "model_b", "evaluation", "final_result"}
    assert "Blocked by failed dependency 'feature_extraction'" in (
        state.get_task("model_a").error or ""
    )
    assert "Blocked by failed dependency" in (state.get_task("final_result").error or "")
    assert state.is_workflow_finished() is True


def test_state_manager_worker_lifecycle_and_heartbeats() -> None:
    """Verify worker registration, heartbeat updates, failure marking, and recovery."""
    state = WorkflowStateManager()
    w1, w2 = get_default_worker_profiles(2)
    reg1 = state.register_worker(w1)
    state.register_worker(w2)

    assert reg1.status == WorkerStatus.AVAILABLE
    assert len(state.get_all_workers()) == 2
    assert [w.worker_id for w in state.get_available_workers()] == ["W1", "W2"]

    hb_rec = state.update_heartbeat("W1", timestamp=1234.5, pid=9999)
    assert hb_rec.last_heartbeat == 1234.5
    assert hb_rec.pid == 9999

    failed = state.mark_worker_failed("W1", reason="heartbeat timeout")
    assert failed.status == WorkerStatus.FAILED
    assert failed.failure_count == 1
    assert [w.worker_id for w in state.get_available_workers()] == ["W2"]

    recovered = state.mark_worker_available("W1")
    assert recovered.status == WorkerStatus.AVAILABLE
    assert len(state.get_available_workers()) == 2


def test_state_manager_stale_attempt_rejection_and_completed_guard() -> None:
    """Verify stale attempt_ids cannot overwrite a newer active attempt or a completed task."""
    cfg = EngineConfig(max_retries=2)
    state = WorkflowStateManager(cfg)
    wf = _make_workflow(
        "single",
        [TaskSpec(task_id="t1", name="T1", operation="ingest_dataset")],
    )
    state.initialize_workflow(wf)
    state.register_worker(WorkerProfile(worker_id="W1", name="Worker-1", capacity=1.0))
    state.register_worker(WorkerProfile(worker_id="W2", name="Worker-2", capacity=1.0))

    state.mark_task_ready("t1")
    attempt1 = state.assign_task("t1", "W1", data_moved_mb=12.5)
    assert attempt1 == 1

    # Simulate timeout/failure of attempt 1 -> requeue -> assign attempt 2 to W2
    assert state.fail_task_attempt("t1", attempt1, error="worker timeout") is True
    assert state.get_task("t1").status == TaskStatus.READY
    attempt2 = state.assign_task("t1", "W2", data_moved_mb=0.0)
    assert attempt2 == 2

    # Late result or failure from stale attempt 1 MUST be rejected
    assert state.complete_task("t1", attempt1, result={"stale": True}, duration_sec=0.5) is False
    assert state.fail_task_attempt("t1", attempt1, error="late error") is False
    assert state.get_task("t1").status == TaskStatus.RUNNING
    assert state.get_task("t1").attempt_id == 2
    assert state.get_task("t1").assigned_worker_id == "W2"

    # Legitimate attempt 2 completes
    assert state.complete_task("t1", attempt2, result={"ok": True}, duration_sec=0.2) is True
    assert state.get_task("t1").status == TaskStatus.COMPLETED
    assert state.get_task("t1").result == {"ok": True}
    assert state.get_worker("W2").tasks_completed == 1
    assert state.get_worker("W1").tasks_completed == 0

    # Any subsequent stale completion/failure against COMPLETED task is rejected
    assert state.complete_task("t1", attempt2, result={"overwrite": True}) is False
    assert state.fail_task_attempt("t1", attempt2, error="too late") is False
    assert state.get_task("t1").result == {"ok": True}

    stale_events = [e for e in state.get_events() if e.event_type.startswith("stale_task_")]
    assert len(stale_events) == 4


def test_state_manager_bounded_retries_and_snapshot() -> None:
    """Verify max_retries=2 permits 2 retries then permanently fails on the 3rd failure, plus snapshot."""
    cfg = EngineConfig(max_retries=2)
    state = WorkflowStateManager(cfg)
    wf = _make_workflow(
        "retry_wf",
        [
            TaskSpec(task_id="t1", name="Failing Task", operation="clean_data"),
            TaskSpec(task_id="t2", name="Healthy Task", operation="ingest_dataset"),
        ],
    )
    state.initialize_workflow(wf)
    state.register_worker(WorkerProfile(worker_id="W1", name="Worker-1", capacity=1.5))

    state.mark_task_ready("t1")
    state.mark_task_ready("t2")

    # Complete t2 normally
    t2_a1 = state.assign_task("t2", "W1", data_moved_mb=25.0)
    assert state.complete_task("t2", t2_a1, result={"done": True}, duration_sec=0.1) is True
    assert state.is_workflow_finished() is False

    # Fail t1 three times: attempts 1 and 2 requeue (retry_count 1, 2 <= 2); attempt 3 fails permanently
    a1 = state.assign_task("t1", "W1")
    assert state.fail_task_attempt("t1", a1, error="err1") is True
    assert state.get_task("t1").status == TaskStatus.READY
    assert state.get_task("t1").retry_count == 1

    a2 = state.assign_task("t1", "W1")
    assert a2 == 2
    assert state.fail_task_attempt("t1", a2, error="err2") is True
    assert state.get_task("t1").status == TaskStatus.READY
    assert state.get_task("t1").retry_count == 2

    a3 = state.assign_task("t1", "W1")
    assert a3 == 3
    assert state.fail_task_attempt("t1", a3, error="err3") is True
    t1_final = state.get_task("t1")
    assert t1_final.status == TaskStatus.FAILED
    assert t1_final.retry_count == 3
    assert t1_final.error == "err3"

    state.record_controller_overhead(0.015)
    state.record_recovery_time(0.42)
    assert state.is_workflow_finished() is True

    snap = state.get_snapshot()
    assert snap["workflow_id"] == "retry_wf"
    assert snap["finished"] is True
    assert snap["workflow_start_time"] is not None
    assert snap["workflow_end_time"] is not None
    assert snap["controller_overhead_sec"] == pytest.approx(0.015)
    assert snap["recovery_times_sec"] == [0.42]
    assert snap["task_counts"]["completed"] == 1
    assert snap["task_counts"]["failed"] == 1
    assert snap["task_counts"]["total"] == 2
    assert snap["tasks"]["t1"]["status"] == "failed"
    assert snap["tasks"]["t2"]["status"] == "completed"
    assert snap["tasks"]["t2"]["data_moved_mb"] == 25.0
    assert snap["workers"]["W1"]["status"] == "available"
    assert snap["workers"]["W1"]["tasks_completed"] == 1
    assert snap["events_count"] == len(state.get_events())
