"""Standalone TCP JSON-lines worker process for ForgeFlow."""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import sys
import threading
import time
from typing import Any

from forgeflow.tasks_catalog import execute_operation


def parse_datasets(raw_datasets: str) -> list[str]:
    """Parse a comma-separated dataset string into a sorted unique list."""
    if not raw_datasets:
        return []
    cleaned = raw_datasets.strip()
    if not cleaned:
        return []
    if cleaned.startswith("[") and cleaned.endswith("]"):
        try:
            loaded = json.loads(cleaned)
            if isinstance(loaded, list):
                return sorted({str(item).strip() for item in loaded if str(item).strip()})
        except json.JSONDecodeError:
            pass
    return sorted({part.strip() for part in cleaned.split(",") if part.strip()})


class WorkerProcess:
    """Independent worker runtime communicating with the controller over TCP JSON-lines."""

    def __init__(
        self,
        *,
        host: str,
        port: int,
        worker_id: str,
        name: str | None = None,
        capacity: float = 1.0,
        local_datasets: list[str] | set[str] | None = None,
        heartbeat_interval: float = 1.0,
        connect_timeout: float = 10.0,
    ) -> None:
        if capacity <= 0:
            raise ValueError(f"capacity must be positive, got {capacity}")
        if heartbeat_interval <= 0:
            raise ValueError(f"heartbeat_interval must be positive, got {heartbeat_interval}")

        self.host = host
        self.port = int(port)
        self.worker_id = worker_id
        self.name = name or worker_id
        self.capacity = float(capacity)
        self.local_datasets = sorted({str(d).strip() for d in (local_datasets or []) if str(d).strip()})
        self.heartbeat_interval = float(heartbeat_interval)
        self.connect_timeout = float(connect_timeout)

        self._sock: socket.socket | None = None
        self._send_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._frozen_event = threading.Event()
        self._force_fail_tasks = threading.Event()
        self._active_task_threads: set[threading.Thread] = set()
        self._threads_lock = threading.Lock()

    def stop(self) -> None:
        """Signal the worker process to stop gracefully."""
        self._stop_event.set()

    def _send_json(self, payload: dict[str, Any]) -> bool:
        """Send a single JSON-line message to the controller in a thread-safe manner."""
        line = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        with self._send_lock:
            sock = self._sock
            if sock is None:
                return False
            try:
                sock.sendall(line)
                return True
            except OSError:
                self._stop_event.set()
                return False

    def _heartbeat_loop(self) -> None:
        """Periodically emit heartbeat messages until stopped or frozen."""
        while not self._stop_event.wait(self.heartbeat_interval):
            if self._frozen_event.is_set():
                continue
            ok = self._send_json(
                {
                    "type": "heartbeat",
                    "worker_id": self.worker_id,
                    "pid": os.getpid(),
                    "timestamp": time.time(),
                }
            )
            if not ok:
                break

    def _execute_task(self, message: dict[str, Any]) -> None:
        """Run a task operation in an execution thread and report its result."""
        task_id = message.get("task_id")
        attempt_id = message.get("attempt_id")
        operation = str(message.get("operation", ""))
        input_data_key = str(message.get("input_data_key", ""))
        data_size_mb = float(message.get("data_size_mb", 0.0))
        base_duration_sec = float(message.get("base_duration_sec", 0.25))
        simulate_error = bool(message.get("simulate_error", False))
        force_fail = self._force_fail_tasks.is_set()
        metadata = message.get("metadata")
        if metadata is not None and not isinstance(metadata, dict):
            metadata = {"raw_metadata": metadata}

        start = time.perf_counter()
        try:
            if force_fail and not simulate_error:
                time.sleep(min(0.15, max(0.02, base_duration_sec / max(0.1, self.capacity))))
                raise RuntimeError(
                    f"Worker '{self.worker_id}' failed task '{task_id}' (repeated task failure mode)"
                )

            result = execute_operation(
                operation,
                base_duration_sec=base_duration_sec,
                worker_capacity=self.capacity,
                simulate_error=simulate_error,
                input_data_key=input_data_key,
                data_size_mb=data_size_mb,
                metadata=metadata,
            )
            duration_sec = round(time.perf_counter() - start, 6)
            self._send_json(
                {
                    "type": "task_result",
                    "worker_id": self.worker_id,
                    "task_id": task_id,
                    "attempt_id": attempt_id,
                    "success": True,
                    "result": result,
                    "error": None,
                    "duration_sec": duration_sec,
                }
            )
        except Exception as exc:
            duration_sec = round(time.perf_counter() - start, 6)
            self._send_json(
                {
                    "type": "task_result",
                    "worker_id": self.worker_id,
                    "task_id": task_id,
                    "attempt_id": attempt_id,
                    "success": False,
                    "result": None,
                    "error": str(exc),
                    "duration_sec": duration_sec,
                }
            )

    def _handle_message(self, message: dict[str, Any]) -> None:
        """Dispatch a decoded JSON command from the controller."""
        msg_type = message.get("type")
        if msg_type == "execute_task":
            thread = threading.Thread(
                target=self._run_and_untrack_task,
                args=(message,),
                name=f"worker-{self.worker_id}-task-{message.get('task_id')}",
                daemon=True,
            )
            with self._threads_lock:
                self._active_task_threads.add(thread)
            thread.start()
        elif msg_type == "simulate_freeze":
            self._frozen_event.set()
        elif msg_type == "set_fail_tasks":
            if bool(message.get("enabled", False)):
                self._force_fail_tasks.set()
            else:
                self._force_fail_tasks.clear()
        elif msg_type == "shutdown":
            self._stop_event.set()

    def _run_and_untrack_task(self, message: dict[str, Any]) -> None:
        current = threading.current_thread()
        try:
            self._execute_task(message)
        finally:
            with self._threads_lock:
                self._active_task_threads.discard(current)

    def _recv_loop(self, sock: socket.socket) -> None:
        """Read newline-delimited JSON messages from the controller socket."""
        buffer = bytearray()
        while not self._stop_event.is_set():
            try:
                chunk = sock.recv(4096)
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
                    self._handle_message(decoded)
                    if self._stop_event.is_set():
                        return

    def run(self) -> int:
        """Connect to the controller, register, and process commands until shutdown."""
        sock = socket.create_connection((self.host, self.port), timeout=self.connect_timeout)
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        sock.settimeout(0.5)
        self._sock = sock

        heartbeat_thread: threading.Thread | None = None
        try:
            registered = self._send_json(
                {
                    "type": "register",
                    "worker_id": self.worker_id,
                    "name": self.name,
                    "capacity": self.capacity,
                    "local_datasets": self.local_datasets,
                    "pid": os.getpid(),
                }
            )
            if not registered:
                return 1

            heartbeat_thread = threading.Thread(
                target=self._heartbeat_loop,
                name=f"worker-{self.worker_id}-heartbeat",
                daemon=True,
            )
            heartbeat_thread.start()

            self._recv_loop(sock)
        finally:
            self._stop_event.set()
            with self._send_lock:
                self._sock = None
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                try:
                    sock.close()
                except OSError:
                    pass
            if heartbeat_thread is not None:
                heartbeat_thread.join(timeout=1.0)

        return 0


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for the standalone worker process."""
    parser = argparse.ArgumentParser(description="ForgeFlow standalone TCP worker process")
    parser.add_argument("--host", default="127.0.0.1", help="Controller host address")
    parser.add_argument("--port", type=int, required=True, help="Controller TCP port")
    parser.add_argument("--worker-id", required=True, help="Unique worker identifier")
    parser.add_argument("--name", default=None, help="Human-readable worker name")
    parser.add_argument("--capacity", type=float, default=1.0, help="Relative compute capacity")
    parser.add_argument(
        "--datasets",
        default="",
        help="Comma-separated list of locally cached dataset keys",
    )
    parser.add_argument(
        "--heartbeat-interval",
        type=float,
        default=1.0,
        help="Heartbeat emission interval in seconds",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for launching a ForgeFlow worker process."""
    args = build_arg_parser().parse_args(argv)
    worker = WorkerProcess(
        host=args.host,
        port=args.port,
        worker_id=args.worker_id,
        name=args.name,
        capacity=args.capacity,
        local_datasets=parse_datasets(args.datasets),
        heartbeat_interval=args.heartbeat_interval,
    )

    def _handle_signal(_signum: int, _frame: Any) -> None:
        worker.stop()

    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, _handle_signal)
            except (ValueError, OSError):
                pass

    return worker.run()


if __name__ == "__main__":
    sys.exit(main())
