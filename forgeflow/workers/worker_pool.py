"""Subprocess pool management for ForgeFlow worker processes."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from forgeflow.models import WorkerProfile

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


class WorkerPool:
    """Manage local ForgeFlow worker subprocesses using subprocess.Popen."""

    def __init__(
        self,
        project_root: Path | str | None = None,
        python_executable: str | None = None,
    ) -> None:
        self._project_root = Path(project_root) if project_root is not None else _PROJECT_ROOT
        self._python_executable = python_executable or sys.executable
        self._processes: dict[str, subprocess.Popen[bytes]] = {}
        self._lock = threading.RLock()

    def _build_env(self) -> dict[str, str]:
        env = os.environ.copy()
        root_str = str(self._project_root)
        existing_pp = env.get("PYTHONPATH", "")
        if existing_pp:
            parts = existing_pp.split(os.pathsep)
            if root_str not in parts:
                env["PYTHONPATH"] = f"{root_str}{os.pathsep}{existing_pp}"
        else:
            env["PYTHONPATH"] = root_str
        return env

    def start_single_worker(
        self,
        profile: WorkerProfile,
        host: str,
        port: int,
        heartbeat_interval_sec: float = 1.0,
    ) -> int:
        """Spawn a single worker process for the given WorkerProfile and return its PID."""
        cmd = [
            self._python_executable,
            "-m",
            "forgeflow.workers.worker_process",
            "--host",
            str(host),
            "--port",
            str(int(port)),
            "--worker-id",
            profile.worker_id,
            "--name",
            profile.name,
            "--capacity",
            str(float(profile.capacity)),
            "--datasets",
            ",".join(sorted(profile.local_datasets)),
            "--heartbeat-interval",
            str(float(heartbeat_interval_sec)),
        ]

        with self._lock:
            existing = self._processes.get(profile.worker_id)
            if existing is not None and existing.poll() is None:
                raise ValueError(f"Worker '{profile.worker_id}' is already running (pid={existing.pid})")

            proc = subprocess.Popen(
                cmd,
                cwd=str(self._project_root),
                env=self._build_env(),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
            )
            self._processes[profile.worker_id] = proc
            return proc.pid

    def start_workers(
        self,
        profiles: list[WorkerProfile],
        host: str,
        port: int,
        heartbeat_interval_sec: float = 1.0,
    ) -> dict[str, int]:
        """Spawn worker processes for all provided profiles and return worker_id -> pid."""
        pids: dict[str, int] = {}
        try:
            for profile in profiles:
                pids[profile.worker_id] = self.start_single_worker(
                    profile,
                    host=host,
                    port=port,
                    heartbeat_interval_sec=heartbeat_interval_sec,
                )
        except Exception:
            for worker_id in list(pids):
                self.kill_worker(worker_id)
            raise
        return pids

    def kill_worker(self, worker_id: str) -> bool:
        """Hard-kill a worker process to simulate an unexpected crash."""
        with self._lock:
            proc = self._processes.get(worker_id)
            if proc is None:
                return False
            if proc.poll() is not None:
                return False
            try:
                proc.kill()
            except OSError:
                return proc.poll() is not None
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass
            return True

    def stop_all(self, timeout: float = 2.0) -> None:
        """Terminate all running worker processes cleanly, force-killing stragglers."""
        with self._lock:
            procs = list(self._processes.values())
            for proc in procs:
                if proc.poll() is None:
                    try:
                        proc.terminate()
                    except OSError:
                        pass

            deadline = time.monotonic() + max(0.0, float(timeout))
            for proc in procs:
                if proc.poll() is not None:
                    continue
                remaining = max(0.0, deadline - time.monotonic())
                try:
                    proc.wait(timeout=remaining)
                except subprocess.TimeoutExpired:
                    try:
                        proc.kill()
                    except OSError:
                        pass
                    try:
                        proc.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        pass

            self._processes.clear()

    def is_alive(self, worker_id: str) -> bool:
        """Return True if the tracked worker process exists and has not exited."""
        with self._lock:
            proc = self._processes.get(worker_id)
            return proc is not None and proc.poll() is None

    def get_pids(self) -> dict[str, int]:
        """Return a mapping of worker_id -> pid for currently alive worker processes."""
        with self._lock:
            return {
                worker_id: proc.pid
                for worker_id, proc in self._processes.items()
                if proc.poll() is None
            }
