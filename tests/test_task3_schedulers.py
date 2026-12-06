"""Unit and integration tests for Task 3: Scheduling policies and TaskAssignment."""

from __future__ import annotations

import pytest

from forgeflow.controller.schedulers import (
    RoundRobinPolicy,
    SchedulingDecision,
    WorkerAwarePolicy,
    create_scheduler,
)
from forgeflow.controller.state_manager import WorkflowStateManager
from forgeflow.controller.task_assignment import TaskAssignment
from forgeflow.models import (
    SchedulingPolicy,
    TaskRecord,
    TaskSpec,
    TaskStatus,
    WorkerRecord,
    WorkerStatus,
    WorkflowDef,
)
from forgeflow.tasks_catalog import get_default_worker_profiles


def _make_task(
    task_id: str,
    input_data_key: str = "",
    data_size_mb: float = 0.0,
    base_duration_sec: float = 0.5,
) -> TaskRecord:
    spec = TaskSpec(
        task_id=task_id,
        name=task_id,
        operation="ingest_dataset",
        input_data_key=input_data_key,
        data_size_mb=data_size_mb,
        base_duration_sec=base_duration_sec,
    )
    return TaskRecord(spec=spec, status=TaskStatus.READY)


def _make_worker(
    worker_id: str,
    *,
    capacity: float = 1.0,
    local_datasets: set[str] | None = None,
    status: WorkerStatus = WorkerStatus.AVAILABLE,
    current_task_id: str | None = None,
    failure_count: int = 0,
) -> WorkerRecord:
    return WorkerRecord(
        worker_id=worker_id,
        name=f"Worker-{worker_id}",
        capacity=capacity,
        local_datasets=set(local_datasets or set()),
        status=status,
        current_task_id=current_task_id,
        failure_count=failure_count,
    )


def test_create_scheduler_factory() -> None:
    """Verify create_scheduler supports enum values, string names, and rejects unknowns."""
    rr = create_scheduler(SchedulingPolicy.ROUND_ROBIN)
    wa = create_scheduler("worker_aware")
    assert isinstance(rr, RoundRobinPolicy)
    assert rr.name == "round_robin"
    assert isinstance(wa, WorkerAwarePolicy)
    assert wa.name == "worker_aware"

    with pytest.raises(ValueError):
        create_scheduler("unknown_policy")


def test_round_robin_distribution_filtering_and_data_movement() -> None:
    """Verify RoundRobinPolicy rotates evenly, ignores BUSY/FAILED, and computes data movement."""
    policy = RoundRobinPolicy()

    # No workers or all ineligible -> returns None
    task_local = _make_task("t1", input_data_key="raw_dataset", data_size_mb=120.0)
    assert policy.select_worker(task_local, []) is None
    ineligible = [
        _make_worker("W1", status=WorkerStatus.FAILED),
        _make_worker("W2", status=WorkerStatus.BUSY),
        _make_worker("W3", status=WorkerStatus.AVAILABLE, current_task_id="other_task"),
    ]
    assert policy.select_worker(task_local, ineligible) is None

    # Mix eligible and ineligible workers in unsorted order
    workers = [
        _make_worker("W3", local_datasets={"eval_dataset"}),
        _make_worker("W1", local_datasets={"raw_dataset"}),
        _make_worker("W_BUSY", status=WorkerStatus.BUSY),
        _make_worker("W_FAIL", status=WorkerStatus.FAILED),
        _make_worker("W2", local_datasets=set()),
    ]

    # 6 consecutive tasks should rotate W1 -> W2 -> W3 -> W1 -> W2 -> W3
    chosen_ids: list[str] = []
    decisions: list[SchedulingDecision] = []
    for idx in range(6):
        t = _make_task(f"task_{idx}", input_data_key="raw_dataset", data_size_mb=120.0)
        decision = policy.select_worker(t, workers)
        assert decision is not None
        decisions.append(decision)
        chosen_ids.append(decision.worker_id)

    assert chosen_ids == ["W1", "W2", "W3", "W1", "W2", "W3"]
    # W1 has raw_dataset locally -> 0.0 MB; W2 and W3 lack it -> 120.0 MB
    assert decisions[0].estimated_data_moved_mb == 0.0
    assert decisions[1].estimated_data_moved_mb == 120.0
    assert decisions[2].estimated_data_moved_mb == 120.0


def test_worker_aware_locality_capacity_failures_and_filtering() -> None:
    """Verify WorkerAwarePolicy scores data locality, capacity, failure_count, and filters ineligible."""
    policy = WorkerAwarePolicy()

    # 1. Data-heavy task: slower worker with local dataset beats faster worker needing remote fetch.
    # W1: cap=1.5, no local hit -> exec=0.5/1.5=0.333 + transfer=200*0.01=2.0 => 2.333
    # W3: cap=0.75, local hit  -> exec=0.5/0.75=0.667 + transfer=0.0        => 0.667
    heavy_task = _make_task(
        "heavy",
        input_data_key="eval_dataset",
        data_size_mb=200.0,
        base_duration_sec=0.5,
    )
    workers = [
        _make_worker("W1", capacity=1.5, local_datasets={"raw_dataset"}),
        _make_worker("W3", capacity=0.75, local_datasets={"eval_dataset"}),
        _make_worker("W_FAIL", capacity=5.0, local_datasets={"eval_dataset"}, status=WorkerStatus.FAILED),
        _make_worker("W_BUSY", capacity=5.0, local_datasets={"eval_dataset"}, status=WorkerStatus.BUSY),
    ]
    d_heavy = policy.select_worker(heavy_task, workers)
    assert d_heavy is not None
    assert d_heavy.worker_id == "W3"
    assert d_heavy.estimated_data_moved_mb == 0.0
    assert "local_hit" in d_heavy.reason

    # 2. Equal data (no input_data_key): prefers higher-capacity worker.
    cpu_task = _make_task("cpu", input_data_key="", data_size_mb=0.0, base_duration_sec=1.0)
    equal_workers = [
        _make_worker("W2", capacity=1.0),
        _make_worker("W3", capacity=0.75),
        _make_worker("W1", capacity=1.5),
    ]
    d_cpu = policy.select_worker(cpu_task, equal_workers)
    assert d_cpu is not None
    assert d_cpu.worker_id == "W1"

    # 3. Failure penalty: worker with higher failure_count is deprioritized.
    # W1: exec=1.0/1.5=0.667 + failure_penalty=2*0.5=1.0 => 1.667
    # W2: exec=1.0/1.0=1.000 + failure_penalty=0*0.5=0.0 => 1.000
    penalized_workers = [
        _make_worker("W1", capacity=1.5, failure_count=2),
        _make_worker("W2", capacity=1.0, failure_count=0),
    ]
    d_healthy = policy.select_worker(cpu_task, penalized_workers)
    assert d_healthy is not None
    assert d_healthy.worker_id == "W2"

    # 4. Returns None if no eligible workers
    assert policy.select_worker(cpu_task, [_make_worker("W1", status=WorkerStatus.FAILED)]) is None


def test_task_assignment_dispatch_policy_swap_and_queueing() -> None:
    """Verify TaskAssignment updates state, invokes dispatch_callback, swaps policies, and queues overflow."""
    state = WorkflowStateManager()
    # 4 ready tasks, but only 3 workers -> 1 task must stay READY
    specs = [
        TaskSpec(
            task_id="t_eval",
            name="Eval Task",
            operation="evaluate_models",
            input_data_key="eval_dataset",
            data_size_mb=150.0,
            base_duration_sec=0.4,
        ),
        TaskSpec(
            task_id="t_raw",
            name="Raw Task",
            operation="ingest_dataset",
            input_data_key="raw_dataset",
            data_size_mb=150.0,
            base_duration_sec=0.4,
        ),
        TaskSpec(
            task_id="t_clean",
            name="Clean Task",
            operation="clean_data",
            input_data_key="cleaned_dataset",
            data_size_mb=150.0,
            base_duration_sec=0.4,
        ),
        TaskSpec(
            task_id="t_overflow",
            name="Overflow Task",
            operation="aggregate_results",
            input_data_key="eval_dataset",
            data_size_mb=20.0,
            base_duration_sec=0.2,
        ),
    ]
    wf = WorkflowDef(workflow_id="assign_wf", name="Assign WF", tasks={s.task_id: s for s in specs})
    state.initialize_workflow(wf)
    for profile in get_default_worker_profiles(3):
        state.register_worker(profile)
    for spec in specs:
        state.mark_task_ready(spec.task_id)

    assignment = TaskAssignment(state, policy=SchedulingPolicy.ROUND_ROBIN)
    assert assignment.policy.name == "round_robin"

    # Swap to worker_aware before assigning
    assignment.set_policy("worker_aware")
    assert assignment.policy.name == "worker_aware"

    dispatched: list[tuple[str, str, int, TaskSpec]] = []

    def on_dispatch(task_id: str, worker_id: str, attempt_id: int, spec: TaskSpec) -> None:
        dispatched.append((task_id, worker_id, attempt_id, spec))

    assigned = assignment.assign_ready_tasks(dispatch_callback=on_dispatch)
    assert len(assigned) == 3
    assert len(dispatched) == 3

    assigned_map = {tid: (wid, aid) for tid, wid, aid in assigned}
    # Overflow task must remain READY because only 3 workers exist
    assert "t_overflow" not in assigned_map
    assert state.get_task("t_overflow").status == TaskStatus.READY

    # Verify worker-aware locality matched each data-heavy task to its local-cache worker:
    # W1 has raw_dataset, W2 has cleaned_dataset, W3 has eval_dataset
    assert assigned_map["t_raw"][0] == "W1"
    assert assigned_map["t_clean"][0] == "W2"
    assert assigned_map["t_eval"][0] == "W3"

    for task_id, worker_id, attempt_id, spec in dispatched:
        task_rec = state.get_task(task_id)
        worker_rec = state.get_worker(worker_id)
        assert task_rec.status == TaskStatus.RUNNING
        assert task_rec.attempt_id == attempt_id == 1
        assert task_rec.assigned_worker_id == worker_id
        assert task_rec.data_moved_mb == 0.0
        assert spec.task_id == task_id
        assert worker_rec.status == WorkerStatus.BUSY
        assert worker_rec.current_task_id == task_id

    decision_events = [e for e in state.get_events() if e.event_type == "scheduler_decision"]
    assert len(decision_events) == 3

    # Completing one task frees its worker so a subsequent assign_ready_tasks dispatches t_overflow.
    assert state.complete_task("t_raw", assigned_map["t_raw"][1], duration_sec=0.1) is True
    dispatched_round2: list[tuple[str, str, int, TaskSpec]] = []
    assigned_round2 = assignment.assign_ready_tasks(
        dispatch_callback=lambda tid, wid, aid, sp: dispatched_round2.append((tid, wid, aid, sp))
    )
    assert assigned_round2 == [("t_overflow", "W1", 1)]
    assert len(dispatched_round2) == 1
    assert state.get_task("t_overflow").status == TaskStatus.RUNNING
