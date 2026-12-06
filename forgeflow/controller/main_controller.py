"""Central execution controller and TCP JSON-lines IPC coordinator for ForgeFlow."""

from __future__ import annotations

import json
import socket
import sys
import threading
import time
from typing import Any

from forgeflow.controller.dependency_manager import DependencyManager
from forgeflow.controller.monitor import WorkflowMonitor
from forgeflow.controller.state_manager import WorkflowStateManager
from forgeflow.controller.task_assignment import TaskAssignment
from forgeflow.evaluation.metrics import compute_workflow_metrics, metrics_to_dict
from forgeflow.models import (
    EngineConfig,
    SchedulingPolicy,
    TaskSpec,
    WorkerProfile,
    WorkerStatus,
    WorkflowDef,
    WorkflowMetrics,
)
from forgeflow.tasks_catalog import get_default_worker_profiles
from forgeflow.workers.worker_pool import WorkerPool


class MainController:
    """Coordinates DAG execution, scheduling, worker IPC, and fault recovery."""

    def __init__(
        self,
        config: EngineConfig | None = None,
        policy: SchedulingPolicy | str = SchedulingPolicy.ROUND_ROBIN,
        num_workers: int = 3,
        worker_profiles: list[WorkerProfile] | None = None,
        python_executable: str | None = None,
    ) -> None:
        self.config: EngineConfig = config or EngineConfig()
        self.python_executable: str = python_executable or sys.executable

        if worker_profiles is not None:
            self._worker_profiles: list[WorkerProfile] = [
                WorkerProfile(
                    worker_id=p.worker_id,
                    name=p.name,
                    capacity=p.capacity,
                    local_datasets=set(p.local_datasets),
                )
                for p in worker_profiles
            ]
        else:
            self._worker_profiles = get_default_worker_profiles(num_workers)

        self._profiles_by_id: dict[str, WorkerProfile] = {
            p.worker_id: p for p in self._worker_profiles
        }

        self.state_manager = WorkflowStateManager(self.config)
        self.dependency_manager = DependencyManager()
        self.task_assignment = TaskAssignment(self.state_manager, policy=policy)
        self.monitor = WorkflowMonitor(self.state_manager, self.config)
        self.worker_pool = WorkerPool(python_executable=self.python_executable)

        # TCP JSON-lines IPC server state
        self._ipc_lock = threading.RLock()
        self._server_host: str = "127.0.0.1"
        self._server_port: int | None = None
        self._server_sock: socket.socket | None = None
        self._server_stop_event = threading.Event()
        self._accept_thread: threading.Thread | None = None
        self._client_threads: set[threading.Thread] = set()
        self._connections: dict[str, socket.socket] = {}
        self._conn_send_locks: dict[str, threading.Lock] = {}
        self._registered_events: dict[str, threading.Event] = {}

        # Execution loop state
        self._workflow: WorkflowDef | None = None
        self._exec_lock = threading.RLock()
        self._exec_stop_event = threading.Event()
        self._completion_event = threading.Event()
        self._exec_thread: threading.Thread | None = None
        self._tick_interval_sec: float = 0.05
        self._force_fail_all_workers: bool = False

    def __enter__(self) -> MainController:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.shutdown()

    @property
    def is_running(self) -> bool:
        """Return True while the background coordinator loop is active."""
        with self._exec_lock:
            return (
                self._exec_thread is not None
                and self._exec_thread.is_alive()
                and not self.state_manager.is_workflow_finished()
            )

    @property
    def ipc_port(self) -> int | None:
        """Return the bound localhost IPC TCP port, or None if not started."""
        with self._ipc_lock:
            return self._server_port

    # ------------------------------------------------------------------
    # Worker pool & IPC lifecycle
    # ------------------------------------------------------------------

    def start_workers(
        self,
        num_workers: int | None = None,
        profiles: list[WorkerProfile] | None = None,
        wait_timeout_sec: float = 10.0,
    ) -> dict[str, int]:
        """Start IPC server, spawn WorkerPool processes, and wait for registration."""
        if profiles is not None:
            active_profiles = [
                WorkerProfile(
                    worker_id=p.worker_id,
                    name=p.name,
                    capacity=p.capacity,
                    local_datasets=set(p.local_datasets),
                )
                for p in profiles
            ]
        elif num_workers is not None:
            active_profiles = get_default_worker_profiles(num_workers)
        else:
            active_profiles = [
                WorkerProfile(
                    worker_id=p.worker_id,
                    name=p.name,
                    capacity=p.capacity,
                    local_datasets=set(p.local_datasets),
                )
                for p in self._worker_profiles
            ]

        if not active_profiles:
            raise ValueError("At least one worker profile is required to start workers.")

        if self.worker_pool.get_pids() or self._server_sock is not None:
            self.stop_workers()

        self._worker_profiles = active_profiles
        self._profiles_by_id = {p.worker_id: p for p in active_profiles}

        host, port = self._start_ipc_server()

        with self._ipc_lock:
            for profile in active_profiles:
                self._registered_events[profile.worker_id] = threading.Event()
                self.state_manager.register_worker(profile)

        pids = self.worker_pool.start_workers(
            active_profiles,
            host=host,
            port=port,
            heartbeat_interval_sec=self.config.heartbeat_interval_sec,
        )

        deadline = time.monotonic() + max(0.1, float(wait_timeout_sec))
        for profile in active_profiles:
            event = self._registered_events[profile.worker_id]
            remaining = max(0.0, deadline - time.monotonic())
            if not event.wait(timeout=remaining):
                self.stop_workers()
                raise TimeoutError(
                    f"Timed out after {wait_timeout_sec:.1f}s waiting for worker "
                    f"'{profile.worker_id}' to connect and register."
                )

        if self._force_fail_all_workers:
            for profile in active_profiles:
                self._send_to_worker(profile.worker_id, {"type": "set_fail_tasks", "enabled": True})

        return dict(pids)

    def stop_workers(self) -> None:
        """Stop coordinator loop, ask connected workers to shut down, and close IPC."""
        self._stop_execution_loop()

        with self._ipc_lock:
            connected_ids = list(self._connections.keys())

        for worker_id in connected_ids:
            self._send_to_worker(worker_id, {"type": "shutdown"})

        self.worker_pool.stop_all(timeout=2.0)
        self._stop_ipc_server()

    def shutdown(self) -> None:
        """Cleanly shut down the controller, worker processes, and IPC server."""
        self.stop_workers()

    def revive_worker(self, worker_id: str, wait_timeout_sec: float = 10.0) -> int:
        """Respawn a crashed or frozen worker process and mark it available on registration."""
        profile = self._profiles_by_id.get(worker_id)
        if profile is None:
            existing = self.state_manager.get_worker(worker_id)
            if existing is None:
                raise KeyError(f"Unknown worker_id '{worker_id}'")
            profile = WorkerProfile(
                worker_id=existing.worker_id,
                name=existing.name,
                capacity=existing.capacity,
                local_datasets=set(existing.local_datasets),
            )
            self._profiles_by_id[worker_id] = profile

        host, port = self._start_ipc_server()

        # Ensure any previous process/connection for this worker is torn down before respawn.
        self.worker_pool.kill_worker(worker_id)
        self._close_worker_connection(worker_id)

        reg_event = threading.Event()
        with self._ipc_lock:
            self._registered_events[worker_id] = reg_event

        pid = self.worker_pool.start_single_worker(
            profile,
            host=host,
            port=port,
            heartbeat_interval_sec=self.config.heartbeat_interval_sec,
        )

        if not reg_event.wait(timeout=max(0.1, float(wait_timeout_sec))):
            raise TimeoutError(
                f"Timed out after {wait_timeout_sec:.1f}s waiting for revived worker "
                f"'{worker_id}' to register."
            )

        record = self.state_manager.get_worker(worker_id)
        if record is not None and record.status == WorkerStatus.FAILED:
            self.state_manager.mark_worker_available(worker_id)

        if self._force_fail_all_workers:
            self._send_to_worker(worker_id, {"type": "set_fail_tasks", "enabled": True})

        return pid

    # ------------------------------------------------------------------
    # Workflow lifecycle & scheduling
    # ------------------------------------------------------------------

    def set_policy(self, policy: SchedulingPolicy | str) -> None:
        """Switch the active scheduling policy."""
        self.task_assignment.set_policy(policy)

    def submit_workflow(
        self,
        workflow: WorkflowDef,
        policy: SchedulingPolicy | str | None = None,
    ) -> None:
        """Validate the workflow DAG, optionally set policy, and initialize state."""
        self._stop_execution_loop()
        self.dependency_manager.validate_workflow(workflow)
        if policy is not None:
            self.set_policy(policy)
        self._workflow = workflow
        self.monitor.reset_recovery_watch()
        self.state_manager.initialize_workflow(workflow)
        self._completion_event.clear()

    def start_execution(self) -> None:
        """Start the background coordinator tick loop for the submitted workflow."""
        if self._workflow is None:
            raise RuntimeError("No workflow submitted. Call submit_workflow() before start_execution().")

        with self._exec_lock:
            if self._exec_thread is not None and self._exec_thread.is_alive():
                return
            self._exec_stop_event.clear()
            if self.state_manager.is_workflow_finished():
                self._completion_event.set()
                return
            self._completion_event.clear()
            self._exec_thread = threading.Thread(
                target=self._execution_loop,
                name="forgeflow-main-controller",
                daemon=True,
            )
            self._exec_thread.start()

    def wait_for_completion(self, timeout_sec: float = 30.0) -> WorkflowMetrics:
        """Block until the workflow reaches a terminal state and return WorkflowMetrics."""
        finished = self.state_manager.is_workflow_finished()
        if not finished:
            finished = self._completion_event.wait(timeout=max(0.0, float(timeout_sec)))
        if not finished and not self.state_manager.is_workflow_finished():
            raise TimeoutError(
                f"Workflow did not complete within {float(timeout_sec):.1f}s."
            )

        with self._exec_lock:
            thread = self._exec_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)

        return self.get_metrics()

    def run_workflow(
        self,
        workflow: WorkflowDef,
        policy: SchedulingPolicy | str | None = None,
        timeout_sec: float = 30.0,
    ) -> WorkflowMetrics:
        """Submit a workflow, run it to completion, and return WorkflowMetrics."""
        self.submit_workflow(workflow, policy=policy)
        self.start_execution()
        return self.wait_for_completion(timeout_sec=timeout_sec)

    # ------------------------------------------------------------------
    # Fault simulation
    # ------------------------------------------------------------------

    def simulate_worker_crash(
        self,
        worker_id: str,
        immediate_detect: bool = False,
    ) -> list[str]:
        """Kill a worker OS process and close its IPC socket to simulate a hard crash."""
        self.worker_pool.kill_worker(worker_id)
        self._close_worker_connection(worker_id)
        if immediate_detect:
            return self.monitor.handle_worker_failure(worker_id, "Simulated hard crash")
        return []

    def simulate_worker_freeze(self, worker_id: str) -> None:
        """Command a worker process to stop emitting heartbeats while staying alive."""
        sent = self._send_to_worker(worker_id, {"type": "simulate_freeze"})
        if not sent:
            raise RuntimeError(f"Worker '{worker_id}' is not connected; cannot simulate freeze.")
        self.state_manager.record_event(
            "worker_frozen",
            f"Simulated freeze sent to worker '{worker_id}'",
            worker_id=worker_id,
        )

    def crash_all_workers(self, immediate_detect: bool = False) -> list[str]:
        """Hard-crash every non-failed worker to test cluster-wide unavailability."""
        affected: list[str] = []
        for worker in self.state_manager.get_all_workers():
            if worker.status != WorkerStatus.FAILED or self.worker_pool.is_alive(worker.worker_id):
                affected.extend(
                    self.simulate_worker_crash(worker.worker_id, immediate_detect=immediate_detect)
                )
        return affected

    def set_worker_recovery_timeout(self, timeout_sec: float) -> None:
        """Update the recovery wait period before terminating when all workers fail."""
        self.config.worker_recovery_timeout_sec = max(0.0, float(timeout_sec))

    def set_all_workers_fail_tasks(self, enabled: bool) -> None:
        """Enable or disable repeated task execution failure across all workers."""
        self._force_fail_all_workers = bool(enabled)
        with self._ipc_lock:
            worker_ids = list(self._connections.keys())
        for worker_id in worker_ids:
            self._send_to_worker(
                worker_id,
                {"type": "set_fail_tasks", "enabled": self._force_fail_all_workers},
            )
        state_label = "ENABLED" if self._force_fail_all_workers else "DISABLED"
        self.state_manager.record_event(
            "worker_failure_mode",
            f"Repeated task failure simulation {state_label} on all workers",
        )

    # ------------------------------------------------------------------
    # Telemetry & snapshots
    # ------------------------------------------------------------------

    def get_metrics(self) -> WorkflowMetrics:
        """Compute and return current WorkflowMetrics."""
        return compute_workflow_metrics(self.state_manager)

    def get_snapshot(self) -> dict[str, Any]:
        """Return state snapshot augmented with active policy, run status, PIDs, and metrics."""
        if self._server_sock is not None and not self.is_running:
            self.monitor.check_heartbeats()
        snapshot = self.state_manager.get_snapshot()
        metrics = self.get_metrics()
        snapshot["policy"] = self.task_assignment.policy.name
        snapshot["is_running"] = self.is_running
        snapshot["worker_pids"] = self.worker_pool.get_pids()
        snapshot["recovery_wait_remaining_sec"] = self.monitor.get_recovery_wait_remaining()
        snapshot["worker_recovery_timeout_sec"] = self.config.worker_recovery_timeout_sec
        snapshot["all_workers_fail_tasks"] = self._force_fail_all_workers
        snapshot["metrics"] = metrics_to_dict(metrics)
        return snapshot

    # ------------------------------------------------------------------
    # Internal coordinator loop & dispatch
    # ------------------------------------------------------------------

    def _execution_loop(self) -> None:
        """Background coordinator loop polling heartbeats, DAG readiness, and dispatch."""
        while not self._exec_stop_event.is_set():
            if self.state_manager.is_workflow_finished():
                self._completion_event.set()
                break

            tick_start = time.perf_counter()
            self.monitor.check_heartbeats()

            workflow = self._workflow
            if workflow is not None:
                expired, _remaining = self.monitor.check_all_workers_unavailable()
                if expired:
                    self.state_manager.fail_workflow("Workflow terminated: No available workers.")
                else:
                    self.dependency_manager.propagate_upstream_failures(workflow, self.state_manager)
                    self.dependency_manager.release_ready_tasks(workflow, self.state_manager)
                    assignments = self.task_assignment.assign_ready_tasks(
                        dispatch_callback=self._dispatch_task
                    )
                    for task_id, _worker_id, _attempt_id in assignments:
                        self.monitor.record_reassignment_recovery(task_id)

            tick_elapsed = time.perf_counter() - tick_start
            self.state_manager.record_controller_overhead(tick_elapsed)

            if self.state_manager.is_workflow_finished():
                self._completion_event.set()
                break

            self._exec_stop_event.wait(self._tick_interval_sec)

    def _stop_execution_loop(self) -> None:
        """Signal the coordinator loop to stop and join its thread briefly."""
        self._exec_stop_event.set()
        with self._exec_lock:
            thread = self._exec_thread
            self._exec_thread = None
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=2.0)

    def _dispatch_task(
        self,
        task_id: str,
        worker_id: str,
        attempt_id: int,
        spec: TaskSpec,
    ) -> None:
        """Send an execute_task command to the assigned worker over TCP JSON-lines."""
        payload = {
            "type": "execute_task",
            "task_id": task_id,
            "attempt_id": attempt_id,
            "operation": spec.operation,
            "input_data_key": spec.input_data_key,
            "data_size_mb": float(spec.data_size_mb),
            "base_duration_sec": float(spec.base_duration_sec),
            "simulate_error": bool(spec.simulate_error),
            "metadata": dict(spec.metadata),
        }
        if not self._send_to_worker(worker_id, payload):
            self.monitor.handle_worker_failure(
                worker_id,
                reason=f"IPC dispatch failed for task '{task_id}' (attempt {attempt_id})",
                count_retry=False,
            )

    # ------------------------------------------------------------------
    # Internal TCP JSON-lines IPC server
    # ------------------------------------------------------------------

    def _start_ipc_server(self) -> tuple[str, int]:
        """Bind and start the localhost TCP JSON-lines IPC server if not already active."""
        with self._ipc_lock:
            if self._server_sock is not None and self._server_port is not None:
                return self._server_host, self._server_port

            server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            server_sock.bind((self._server_host, 0))
            server_sock.listen(16)
            server_sock.settimeout(0.2)

            self._server_sock = server_sock
            self._server_port = int(server_sock.getsockname()[1])
            self._server_stop_event.clear()

            accept_thread = threading.Thread(
                target=self._accept_loop,
                args=(server_sock,),
                name="forgeflow-ipc-accept",
                daemon=True,
            )
            self._accept_thread = accept_thread
            accept_thread.start()
            return self._server_host, self._server_port

    def _stop_ipc_server(self) -> None:
        """Close all worker IPC sockets, stop accept loop, and join IPC threads."""
        self._server_stop_event.set()
        with self._ipc_lock:
            server_sock = self._server_sock
            self._server_sock = None
            self._server_port = None
            accept_thread = self._accept_thread
            self._accept_thread = None

            conns = list(self._connections.values())
            self._connections.clear()
            self._conn_send_locks.clear()
            client_threads = list(self._client_threads)

        if server_sock is not None:
            try:
                server_sock.close()
            except OSError:
                pass

        for conn in conns:
            self._close_socket(conn)

        if accept_thread is not None and accept_thread.is_alive():
            accept_thread.join(timeout=1.0)

        for thread in client_threads:
            if thread.is_alive() and thread is not threading.current_thread():
                thread.join(timeout=1.0)

    def _accept_loop(self, server_sock: socket.socket) -> None:
        """Accept incoming worker TCP connections and spawn per-connection readers."""
        while not self._server_stop_event.is_set():
            try:
                conn, _addr = server_sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break

            try:
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
            conn.settimeout(0.5)

            client_thread = threading.Thread(
                target=self._client_reader_loop,
                args=(conn,),
                name="forgeflow-ipc-client",
                daemon=True,
            )
            with self._ipc_lock:
                self._client_threads.add(client_thread)
            client_thread.start()

    def _client_reader_loop(self, conn: socket.socket) -> None:
        """Read JSON-lines messages from a connected worker until EOF or shutdown."""
        associated_worker_id: str | None = None
        buffer = bytearray()

        try:
            while not self._server_stop_event.is_set():
                try:
                    chunk = conn.recv(4096)
                except TimeoutError:
                    continue
                except OSError:
                    break

                if not chunk:
                    break

                buffer.extend(chunk)
                while b"\n" in buffer:
                    newline_idx = buffer.index(b"\n")
                    raw_line = bytes(buffer[:newline_idx])
                    del buffer[: newline_idx + 1]

                    text = raw_line.decode("utf-8", errors="replace").strip()
                    if not text:
                        continue
                    try:
                        decoded = json.loads(text)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(decoded, dict):
                        worker_id = self._handle_worker_message(decoded, conn)
                        if worker_id is not None:
                            associated_worker_id = worker_id
        finally:
            self._close_socket(conn)
            with self._ipc_lock:
                if (
                    associated_worker_id is not None
                    and self._connections.get(associated_worker_id) is conn
                ):
                    self._connections.pop(associated_worker_id, None)
                    self._conn_send_locks.pop(associated_worker_id, None)
                self._client_threads.discard(threading.current_thread())

    def _handle_worker_message(
        self,
        message: dict[str, Any],
        conn: socket.socket,
    ) -> str | None:
        """Process a decoded JSON message sent by a worker process."""
        msg_type = message.get("type")
        if msg_type == "register":
            worker_id = str(message.get("worker_id", "")).strip()
            if not worker_id:
                return None

            raw_pid = message.get("pid")
            pid = int(raw_pid) if raw_pid is not None else None
            name = str(message.get("name") or worker_id)
            capacity = float(message.get("capacity", 1.0))
            datasets = {
                str(item).strip()
                for item in (message.get("local_datasets") or [])
                if str(item).strip()
            }

            with self._ipc_lock:
                old_conn = self._connections.get(worker_id)
                if old_conn is not None and old_conn is not conn:
                    self._close_socket(old_conn)
                self._connections[worker_id] = conn
                self._conn_send_locks[worker_id] = threading.Lock()
                reg_event = self._registered_events.setdefault(worker_id, threading.Event())

            existing = self.state_manager.get_worker(worker_id)
            now = time.time()
            if existing is None:
                profile = self._profiles_by_id.get(worker_id) or WorkerProfile(
                    worker_id=worker_id,
                    name=name,
                    capacity=capacity,
                    local_datasets=datasets,
                )
                self.state_manager.register_worker(profile)
                if pid is not None:
                    self.state_manager.update_heartbeat(worker_id, timestamp=now, pid=pid)
            else:
                self.state_manager.update_heartbeat(worker_id, timestamp=now, pid=pid)
                if existing.status == WorkerStatus.FAILED:
                    self.state_manager.mark_worker_available(worker_id)

            reg_event.set()
            return worker_id

        if msg_type == "heartbeat":
            worker_id = str(message.get("worker_id", "")).strip()
            if not worker_id:
                return None
            raw_pid = message.get("pid")
            pid = int(raw_pid) if raw_pid is not None else None
            raw_ts = message.get("timestamp")
            ts = float(raw_ts) if raw_ts is not None else time.time()
            try:
                self.monitor.handle_heartbeat(worker_id, timestamp=ts, pid=pid)
            except KeyError:
                pass
            return worker_id

        if msg_type == "task_result":
            worker_id = str(message.get("worker_id", "")).strip()
            task_id = str(message.get("task_id", "")).strip()
            if not worker_id or not task_id:
                return worker_id or None
            attempt_id = int(message.get("attempt_id", 0))
            success = bool(message.get("success", False))
            result = message.get("result")
            error = message.get("error")
            raw_duration = message.get("duration_sec")
            duration_sec = float(raw_duration) if raw_duration is not None else None

            self.monitor.handle_task_result(
                task_id=task_id,
                worker_id=worker_id,
                attempt_id=attempt_id,
                success=success,
                result=result,
                error=str(error) if error is not None else None,
                duration_sec=duration_sec,
            )
            if self.state_manager.is_workflow_finished():
                self._completion_event.set()
            return worker_id

        return None

    def _send_to_worker(self, worker_id: str, payload: dict[str, Any]) -> bool:
        """Send a single JSON-line command to a connected worker."""
        with self._ipc_lock:
            conn = self._connections.get(worker_id)
            send_lock = self._conn_send_locks.get(worker_id)

        if conn is None or send_lock is None:
            return False

        line = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        with send_lock:
            try:
                conn.sendall(line)
                return True
            except OSError:
                return False

    def _close_worker_connection(self, worker_id: str) -> None:
        """Close and remove the active IPC socket for `worker_id` if present."""
        with self._ipc_lock:
            conn = self._connections.pop(worker_id, None)
            self._conn_send_locks.pop(worker_id, None)
        if conn is not None:
            self._close_socket(conn)

    @staticmethod
    def _close_socket(sock: socket.socket) -> None:
        """Close a socket quietly, ignoring already-closed errors."""
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            sock.close()
        except OSError:
            pass
