"""Unit and end-to-end integration tests for Tasks 4 & 5: WorkerPool, WorkflowMonitor, and MainController."""

from __future__ import annotations

import json
import socket
import sys
import threading
import time

import pytest

from forgeflow.controller.main_controller import MainController
from forgeflow.controller.monitor import WorkflowMonitor
from forgeflow.controller.state_manager import WorkflowStateManager
from forgeflow.models import (
    EngineConfig,
    SchedulingPolicy,
    TaskSpec,
    TaskStatus,
    WorkerProfile,
    WorkerStatus,
    WorkflowDef,
)
from forgeflow.tasks_catalog import get_default_worker_profiles, get_preset_workflows
from forgeflow.workers import WorkerPool


# ---------------------------------------------------------------------------
# 1. WorkflowMonitor unit tests
# ---------------------------------------------------------------------------


def test_workflow_monitor_heartbeat_timeout_and_failure_recovery() -> None:
    """Verify heartbeat timeout detection, worker failure task requeue, bounded retries, and recovery timing."""
    cfg = EngineConfig(heartbeat_interval_sec=0.5, heartbeat_timeout_sec=2.0, max_retries=2)
    sm = WorkflowStateManager(cfg)
    monitor = WorkflowMonitor(sm, cfg)

    wf = WorkflowDef(
        workflow_id="mon_wf",
        name="Monitor Test WF",
        tasks={
            "t1": TaskSpec(task_id="t1", name="T1", operation="ingest_dataset"),
            "t2": TaskSpec(task_id="t2", name="T2", operation="clean_data"),
        },
    )
    sm.initialize_workflow(wf)
    sm.register_worker(WorkerProfile(worker_id="W1", name="W1", capacity=1.0))
    sm.register_worker(WorkerProfile(worker_id="W2", name="W2", capacity=1.0))

    base_ts = 1000.0
    monitor.handle_heartbeat("W1", timestamp=base_ts, pid=1111)
    monitor.handle_heartbeat("W2", timestamp=base_ts + 1.5, pid=2222)

    sm.mark_task_ready("t1")
    sm.mark_task_ready("t2")
    a1 = sm.assign_task("t1", "W1")
    a2 = sm.assign_task("t2", "W2")
    assert a1 == 1 and a2 == 1

    # At base_ts + 2.5: W1 elapsed=2.5 > 2.0 (timeout), W2 elapsed=1.0 <= 2.0 (healthy)
    failed_workers = monitor.check_heartbeats(now=base_ts + 2.5)
    assert failed_workers == ["W1"]
    assert sm.get_worker("W1").status == WorkerStatus.FAILED
    assert sm.get_worker("W2").status == WorkerStatus.BUSY
    # t1 must have been requeued back to READY; t2 must still be RUNNING on W2
    assert sm.get_task("t1").status == TaskStatus.READY
    assert sm.get_task("t1").retry_count == 1
    assert sm.get_task("t2").status == TaskStatus.RUNNING

    # Re-checking heartbeats does not re-fail W1
    assert monitor.check_heartbeats(now=base_ts + 2.6) == []

    # Reassign t1 to a new worker W3 and measure recovery time
    sm.register_worker(WorkerProfile(worker_id="W3", name="W3", capacity=1.2))
    sm.assign_task("t1", "W3")
    recovery_sec = monitor.record_reassignment_recovery("t1")
    assert recovery_sec is not None and recovery_sec >= 0.0
    assert monitor.record_reassignment_recovery("t1") is None
    assert len(sm.get_snapshot()["recovery_times_sec"]) == 1
    assert any(ev.event_type == "task_recovered" for ev in sm.get_events())

    # Stale result from old attempt 1 on t1 must be rejected while attempt 2 is RUNNING
    assert monitor.handle_task_result("t1", "W1", attempt_id=1, success=True) is False
    assert sm.get_task("t1").status == TaskStatus.RUNNING
    assert monitor.handle_task_result("t1", "W3", attempt_id=2, success=True, duration_sec=0.2) is True
    assert sm.get_task("t1").status == TaskStatus.COMPLETED

    # Bounded retries on t2 (max_retries=2): 1st failure -> retry 1, 2nd -> retry 2, 3rd -> FAILED
    assert monitor.handle_task_result("t2", "W2", attempt_id=1, success=False, error="err1") is True
    assert sm.get_task("t2").status == TaskStatus.READY

    a2_r1 = sm.assign_task("t2", "W2")
    assert monitor.handle_task_result("t2", "W2", attempt_id=a2_r1, success=False, error="err2") is True
    assert sm.get_task("t2").status == TaskStatus.READY

    a2_r2 = sm.assign_task("t2", "W2")
    assert monitor.handle_task_result("t2", "W2", attempt_id=a2_r2, success=False, error="err3") is True
    t2_final = sm.get_task("t2")
    assert t2_final.status == TaskStatus.FAILED
    assert t2_final.attempt_id == 3
    assert t2_final.error == "err3"


# ---------------------------------------------------------------------------
# 2. WorkerPool + real TCP JSON-lines worker processes
# ---------------------------------------------------------------------------


def test_worker_pool_real_processes_tcp_json_lines() -> None:
    """Verify WorkerPool spawns 3 real worker processes that register, heartbeat, execute tasks, and stop cleanly."""
    registered: dict[str, dict] = {}
    heartbeats: dict[str, int] = {}
    results: dict[tuple[str, int], dict] = {}
    conns: dict[str, socket.socket] = {}
    lock = threading.Lock()
    all_registered = threading.Event()
    got_results = threading.Event()
    stop_server = threading.Event()

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(("127.0.0.1", 0))
    server.listen(8)
    server.settimeout(0.2)
    port = server.getsockname()[1]

    def handle_conn(conn: socket.socket) -> None:
        buf = bytearray()
        conn.settimeout(0.2)
        try:
            while not stop_server.is_set():
                try:
                    chunk = conn.recv(4096)
                except TimeoutError:
                    continue
                except OSError:
                    break
                if not chunk:
                    break
                buf.extend(chunk)
                while b"\n" in buf:
                    idx = buf.index(b"\n")
                    line = bytes(buf[:idx]).decode("utf-8").strip()
                    del buf[: idx + 1]
                    if not line:
                        continue
                    msg = json.loads(line)
                    mtype = msg.get("type")
                    wid = msg.get("worker_id")
                    with lock:
                        if mtype == "register":
                            registered[wid] = msg
                            conns[wid] = conn
                            if len(registered) == 3:
                                all_registered.set()
                        elif mtype == "heartbeat":
                            heartbeats[wid] = heartbeats.get(wid, 0) + 1
                        elif mtype == "task_result":
                            results[(msg["task_id"], msg["attempt_id"])] = msg
                            if len(results) >= 2:
                                got_results.set()
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def accept_loop() -> None:
        while not stop_server.is_set():
            try:
                conn, _ = server.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            threading.Thread(target=handle_conn, args=(conn,), daemon=True).start()

    threading.Thread(target=accept_loop, daemon=True).start()

    pool = WorkerPool(python_executable=sys.executable)
    profiles = get_default_worker_profiles(3)
    try:
        pids = pool.start_workers(profiles, host="127.0.0.1", port=port, heartbeat_interval_sec=0.15)
        assert set(pids.keys()) == {"W1", "W2", "W3"}
        assert all(pool.is_alive(wid) for wid in ("W1", "W2", "W3"))

        assert all_registered.wait(timeout=10.0), f"Only registered: {list(registered.keys())}"
        assert set(registered.keys()) == {"W1", "W2", "W3"}
        assert registered["W1"]["capacity"] == 1.5
        assert "raw_dataset" in registered["W1"]["local_datasets"]

        # Wait briefly for heartbeats from all 3 workers
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            with lock:
                if all(heartbeats.get(wid, 0) >= 1 for wid in ("W1", "W2", "W3")):
                    break
            time.sleep(0.05)
        with lock:
            assert all(heartbeats.get(wid, 0) >= 1 for wid in ("W1", "W2", "W3"))

        # Dispatch 1 normal task to W1 and 1 simulate_error task to W2
        with lock:
            w1_conn = conns["W1"]
            w2_conn = conns["W2"]
        w1_conn.sendall(
            (
                json.dumps(
                    {
                        "type": "execute_task",
                        "task_id": "ping_ok",
                        "attempt_id": 1,
                        "operation": "ingest_dataset",
                        "input_data_key": "raw_dataset",
                        "data_size_mb": 10.0,
                        "base_duration_sec": 0.05,
                        "simulate_error": False,
                        "metadata": {},
                    }
                )
                + "\n"
            ).encode("utf-8")
        )
        w2_conn.sendall(
            (
                json.dumps(
                    {
                        "type": "execute_task",
                        "task_id": "ping_err",
                        "attempt_id": 1,
                        "operation": "clean_data",
                        "input_data_key": "cleaned_dataset",
                        "data_size_mb": 10.0,
                        "base_duration_sec": 0.05,
                        "simulate_error": True,
                        "metadata": {},
                    }
                )
                + "\n"
            ).encode("utf-8")
        )

        assert got_results.wait(timeout=5.0)
        with lock:
            ok_res = results[("ping_ok", 1)]
            err_res = results[("ping_err", 1)]
        assert ok_res["success"] is True
        assert ok_res["result"]["operation"] == "ingest_dataset"
        assert err_res["success"] is False
        assert "Simulated error" in (err_res["error"] or "")

        # Graceful shutdown via command for W1, hard kill for W3
        with lock:
            w1_conn.sendall(b'{"type":"shutdown"}\n')
        assert pool.kill_worker("W3") is True
    finally:
        pool.stop_all(timeout=2.0)
        stop_server.set()
        try:
            server.close()
        except OSError:
            pass
        assert pool.get_pids() == {}


# ---------------------------------------------------------------------------
# 3. MainController end-to-end execution of ml_pipeline (including parallelism)
# ---------------------------------------------------------------------------


def test_main_controller_ml_pipeline_end_to_end_parallel() -> None:
    """Execute ml_pipeline end-to-end on 3 workers and verify Model A & Model B run in parallel."""
    ml = get_preset_workflows()["ml_pipeline"]
    cfg = EngineConfig(heartbeat_interval_sec=0.3, heartbeat_timeout_sec=2.0, max_retries=2)

    with MainController(config=cfg, policy=SchedulingPolicy.ROUND_ROBIN, num_workers=3) as controller:
        pids = controller.start_workers(wait_timeout_sec=10.0)
        assert set(pids.keys()) == {"W1", "W2", "W3"}
        assert controller.ipc_port is not None

        metrics = controller.run_workflow(ml, timeout_sec=20.0)
        assert metrics.total_tasks == 7
        assert metrics.completed_tasks == 7
        assert metrics.failed_tasks == 0
        assert metrics.success_rate == pytest.approx(1.0)
        assert metrics.completion_time_sec > 0.0
        assert metrics.controller_overhead_sec > 0.0

        tasks = controller.state_manager.get_all_tasks()
        assert all(rec.status == TaskStatus.COMPLETED for rec in tasks.values())

        model_a = tasks["model_a"]
        model_b = tasks["model_b"]
        assert model_a.assigned_worker_id is not None
        assert model_b.assigned_worker_id is not None
        assert model_a.assigned_worker_id != model_b.assigned_worker_id
        # Execution windows of Model A and Model B must overlap in time
        assert model_a.start_time is not None and model_a.end_time is not None
        assert model_b.start_time is not None and model_b.end_time is not None
        assert max(model_a.start_time, model_b.start_time) < min(model_a.end_time, model_b.end_time)

        snapshot = controller.get_snapshot()
        assert snapshot["finished"] is True
        assert snapshot["policy"] == "round_robin"
        assert set(snapshot["worker_pids"].keys()) == {"W1", "W2", "W3"}
        assert snapshot["metrics"]["completed_tasks"] == 7

    assert controller.worker_pool.get_pids() == {}


# ---------------------------------------------------------------------------
# 4. Failure recovery end-to-end (worker crash + task simulate_error)
# ---------------------------------------------------------------------------


def test_main_controller_worker_crash_recovery_end_to_end() -> None:
    """Hard-crash a worker mid-task and verify natural heartbeat timeout triggers reassignment and completion."""
    wf = WorkflowDef(
        workflow_id="crash_recovery_wf",
        name="Crash Recovery WF",
        tasks={
            "root": TaskSpec(
                task_id="root",
                name="Root",
                operation="ingest_dataset",
                input_data_key="raw_dataset",
                data_size_mb=40.0,
                base_duration_sec=0.1,
            ),
            "long_step": TaskSpec(
                task_id="long_step",
                name="Long Step",
                operation="train_model_a",
                dependencies=["root"],
                input_data_key="model_a_data",
                data_size_mb=60.0,
                base_duration_sec=1.5,
            ),
            "tail": TaskSpec(
                task_id="tail",
                name="Tail",
                operation="aggregate_results",
                dependencies=["long_step"],
                input_data_key="eval_dataset",
                data_size_mb=20.0,
                base_duration_sec=0.1,
            ),
        },
    )
    cfg = EngineConfig(heartbeat_interval_sec=0.2, heartbeat_timeout_sec=0.7, max_retries=2)

    with MainController(config=cfg, policy=SchedulingPolicy.ROUND_ROBIN, num_workers=3) as controller:
        controller.start_workers(wait_timeout_sec=10.0)
        controller.submit_workflow(wf)
        controller.start_execution()

        # Wait until long_step is actively RUNNING on a worker
        crashed_worker: str | None = None
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            rec = controller.state_manager.get_task("long_step")
            if rec is not None and rec.status == TaskStatus.RUNNING and rec.assigned_worker_id:
                crashed_worker = rec.assigned_worker_id
                break
            time.sleep(0.03)

        assert crashed_worker is not None, "long_step never entered RUNNING state"

        # Hard-crash without immediate_detect so heartbeat timeout triggers naturally
        controller.simulate_worker_crash(crashed_worker, immediate_detect=False)

        metrics = controller.wait_for_completion(timeout_sec=20.0)
        assert metrics.completed_tasks == 3
        assert metrics.failed_tasks == 0
        assert metrics.success_rate == pytest.approx(1.0)
        assert metrics.total_retries >= 1
        assert len(metrics.recovery_times_sec) >= 1
        assert metrics.avg_recovery_time_sec > 0.0

        long_rec = controller.state_manager.get_task("long_step")
        assert long_rec is not None
        assert long_rec.status == TaskStatus.COMPLETED
        assert long_rec.assigned_worker_id != crashed_worker
        assert controller.state_manager.get_worker(crashed_worker).status == WorkerStatus.FAILED

        # Verify revive_worker brings the crashed worker back AVAILABLE
        new_pid = controller.revive_worker(crashed_worker, wait_timeout_sec=10.0)
        assert new_pid > 0
        assert controller.state_manager.get_worker(crashed_worker).status == WorkerStatus.AVAILABLE


def test_main_controller_task_simulate_error_exhausts_retries_and_propagates_failure() -> None:
    """Task with simulate_error=True retries up to max_retries=2 then marks FAILED and blocks downstream."""
    wf = WorkflowDef(
        workflow_id="err_prop_wf",
        name="Error Propagation WF",
        tasks={
            "root": TaskSpec(
                task_id="root",
                name="Root",
                operation="ingest_dataset",
                base_duration_sec=0.05,
            ),
            "failing_step": TaskSpec(
                task_id="failing_step",
                name="Failing Step",
                operation="clean_data",
                dependencies=["root"],
                base_duration_sec=0.05,
                simulate_error=True,
            ),
            "downstream_step": TaskSpec(
                task_id="downstream_step",
                name="Downstream Step",
                operation="aggregate_results",
                dependencies=["failing_step"],
                base_duration_sec=0.05,
            ),
            "independent_step": TaskSpec(
                task_id="independent_step",
                name="Independent Step",
                operation="transform_shard",
                dependencies=["root"],
                base_duration_sec=0.05,
            ),
        },
    )
    cfg = EngineConfig(heartbeat_interval_sec=0.25, heartbeat_timeout_sec=1.5, max_retries=2)

    with MainController(config=cfg, policy=SchedulingPolicy.WORKER_AWARE, num_workers=3) as controller:
        controller.start_workers(wait_timeout_sec=10.0)
        metrics = controller.run_workflow(wf, timeout_sec=15.0)

        assert metrics.total_tasks == 4
        assert metrics.completed_tasks == 2  # root + independent_step
        assert metrics.failed_tasks == 2  # failing_step + downstream_step
        assert metrics.success_rate == pytest.approx(0.5)

        tasks = controller.state_manager.get_all_tasks()
        assert tasks["root"].status == TaskStatus.COMPLETED
        assert tasks["independent_step"].status == TaskStatus.COMPLETED

        failing_rec = tasks["failing_step"]
        assert failing_rec.status == TaskStatus.FAILED
        # 1 initial attempt + 2 retries = 3 attempts; retry_count incremented on each failure
        assert failing_rec.attempt_id == 3
        assert failing_rec.retry_count == 3
        assert "Simulated error" in (failing_rec.error or "")

        downstream_rec = tasks["downstream_step"]
        assert downstream_rec.status == TaskStatus.FAILED
        assert "Blocked by failed dependency 'failing_step'" in (downstream_rec.error or "")


def test_all_workers_crash_terminates_workflow_after_recovery_timeout() -> None:
    """When all workers crash and none recover within timeout, workflow terminates as FAILED."""
    cfg = EngineConfig(
        heartbeat_interval_sec=0.2,
        heartbeat_timeout_sec=0.7,
        worker_recovery_timeout_sec=0.8,
        max_retries=2,
    )
    wf = get_preset_workflows()["chain"]

    with MainController(config=cfg, policy=SchedulingPolicy.WORKER_AWARE, num_workers=3) as controller:
        controller.start_workers(wait_timeout_sec=10.0)
        controller.submit_workflow(wf)
        controller.start_execution()

        # Crash every worker and let heartbeat timeout + recovery timeout expire naturally.
        time.sleep(0.1)
        controller.crash_all_workers(immediate_detect=False)

        metrics = controller.wait_for_completion(timeout_sec=10.0)
        snapshot = controller.get_snapshot()

        assert snapshot["finished"] is True
        assert snapshot["workflow_failed"] is True
        assert snapshot["workflow_error"] == "Workflow terminated: No available workers."
        assert metrics.failed_tasks == metrics.total_tasks
        assert all(
            t["status"] == TaskStatus.FAILED.value for t in snapshot["tasks"].values()
        )
        assert any(
            ev.event_type == "workflow_failed"
            and ev.message == "Workflow terminated: No available workers."
            for ev in controller.state_manager.get_events()
        )


def test_all_workers_crash_recovers_if_worker_revived_within_timeout() -> None:
    """Reviving a worker before worker_recovery_timeout_sec expires lets the workflow complete."""
    cfg = EngineConfig(
        heartbeat_interval_sec=0.2,
        heartbeat_timeout_sec=0.7,
        worker_recovery_timeout_sec=4.0,
        max_retries=2,
    )
    wf = WorkflowDef(
        workflow_id="recover_pool_wf",
        name="Recover Pool WF",
        tasks={
            "t1": TaskSpec(task_id="t1", name="T1", operation="ingest_dataset", base_duration_sec=0.08),
            "t2": TaskSpec(
                task_id="t2",
                name="T2",
                operation="aggregate_results",
                dependencies=["t1"],
                base_duration_sec=0.08,
            ),
        },
    )

    with MainController(config=cfg, policy=SchedulingPolicy.ROUND_ROBIN, num_workers=3) as controller:
        controller.start_workers(wait_timeout_sec=10.0)
        controller.crash_all_workers(immediate_detect=True)

        controller.submit_workflow(wf)
        controller.start_execution()
        time.sleep(0.35)
        assert not controller.state_manager.is_workflow_finished()

        controller.revive_worker("W1", wait_timeout_sec=10.0)
        metrics = controller.wait_for_completion(timeout_sec=15.0)
        snapshot = controller.get_snapshot()

        assert snapshot["finished"] is True
        assert snapshot["workflow_failed"] is False
        assert metrics.completed_tasks == 2
        assert metrics.success_rate == pytest.approx(1.0)


def test_all_workers_repeatedly_fail_tasks_exhausts_retries_and_fails_workflow() -> None:
    """When all workers repeatedly fail tasks, tasks exhaust max_retries=2 and workflow fails."""
    cfg = EngineConfig(
        heartbeat_interval_sec=0.2,
        heartbeat_timeout_sec=1.5,
        worker_recovery_timeout_sec=2.0,
        max_retries=2,
    )
    wf = get_preset_workflows()["ml_pipeline"]

    with MainController(config=cfg, policy=SchedulingPolicy.ROUND_ROBIN, num_workers=3) as controller:
        controller.start_workers(wait_timeout_sec=10.0)
        controller.set_all_workers_fail_tasks(True)

        metrics = controller.run_workflow(wf, timeout_sec=15.0)
        snapshot = controller.get_snapshot()

        assert snapshot["finished"] is True
        assert snapshot["workflow_failed"] is True
        assert metrics.completed_tasks == 0
        assert metrics.failed_tasks == metrics.total_tasks

        tasks = controller.state_manager.get_all_tasks()
        root_rec = tasks["dataset"]
        assert root_rec.status == TaskStatus.FAILED
        assert root_rec.attempt_id == 3  # 1 initial + 2 retries
        assert root_rec.retry_count == 3
        assert tasks["data_cleaning"].status == TaskStatus.FAILED
        assert "Blocked by failed dependency 'dataset'" in (tasks["data_cleaning"].error or "")
        assert tasks["final_result"].status == TaskStatus.FAILED


def test_submit_workflow_after_all_workers_crashed_terminates_no_available_workers() -> None:
    """Crashing all workers BEFORE submitting a workflow still waits recovery timeout and terminates."""
    cfg = EngineConfig(
        heartbeat_interval_sec=0.2,
        heartbeat_timeout_sec=1.5,
        worker_recovery_timeout_sec=0.8,
        max_retries=2,
    )
    wf = get_preset_workflows()["ml_pipeline"]

    with MainController(config=cfg, policy=SchedulingPolicy.ROUND_ROBIN, num_workers=4) as controller:
        controller.start_workers(wait_timeout_sec=10.0)
        controller.crash_all_workers(immediate_detect=False)

        # Immediately submit & run before heartbeat timeout has elapsed.
        metrics = controller.run_workflow(wf, timeout_sec=10.0)
        snapshot = controller.get_snapshot()

        assert snapshot["finished"] is True
        assert snapshot["workflow_failed"] is True
        assert snapshot["workflow_error"] == "Workflow terminated: No available workers."
        assert metrics.completed_tasks == 0
        assert metrics.failed_tasks == metrics.total_tasks
