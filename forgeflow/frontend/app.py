"""Streamlit dashboard for ForgeFlow distributed DAG workflow execution."""

from __future__ import annotations

import atexit
import copy
import sys
import time
from pathlib import Path
from typing import Any

# Ensure project root is importable regardless of working directory when running `streamlit run`.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from forgeflow.controller.dependency_manager import DependencyManager, WorkflowValidationError
from forgeflow.controller.main_controller import MainController
from forgeflow.evaluation.benchmark import (
    BenchmarkResult,
    comparison_dataframe,
    run_policy_comparison,
    summarize_comparison,
)
from forgeflow.frontend.dag_viz import STATUS_COLORS, build_dag_figure
from forgeflow.models import (
    EngineConfig,
    SchedulingPolicy,
    TaskSpec,
    TaskStatus,
    WorkerStatus,
    WorkflowDef,
)
from forgeflow.tasks_catalog import TASK_OPERATIONS, get_preset_workflows

_INPUT_DATA_KEY_OPTIONS: tuple[str, ...] = (
    "raw_dataset",
    "cleaned_dataset",
    "features_cache",
    "model_a_data",
    "model_b_data",
    "eval_dataset",
    "custom",
)

_BENCHMARK_METRIC_CHARTS: tuple[tuple[str, str, str], ...] = (
    ("completion_time_sec", "Seconds (s)", "Completion Time"),
    ("success_rate", "Rate (0.0 - 1.0)", "Success Rate"),
    ("avg_recovery_time_sec", "Seconds (s)", "Average Recovery Time"),
    ("estimated_data_movement_mb", "Megabytes (MB)", "Estimated Data Movement"),
    ("avg_worker_utilization", "Utilization (0.0 - 1.0)", "Average Worker Utilization"),
    ("controller_overhead_sec", "Seconds (s)", "Controller Overhead"),
)

_ACTIVE_CONTROLLERS: list[MainController] = []


def _shutdown_all_tracked_controllers() -> None:
    """Cleanly shut down any MainController instances created during the session."""
    for ctrl in list(_ACTIVE_CONTROLLERS):
        try:
            ctrl.shutdown()
        except Exception:
            pass
    _ACTIVE_CONTROLLERS.clear()


atexit.register(_shutdown_all_tracked_controllers)


def _clone_workflow(workflow: WorkflowDef) -> WorkflowDef:
    """Return a deep copy of a WorkflowDef with a fresh created_at timestamp."""
    cloned = copy.deepcopy(workflow)
    cloned.created_at = time.time()
    return cloned


def _ensure_session_state() -> None:
    """Initialize required Streamlit session state keys on first run."""
    presets = get_preset_workflows()
    if "draft_workflow" not in st.session_state:
        initial_wf = _clone_workflow(presets["ml_pipeline"])
        st.session_state["draft_workflow"] = initial_wf
        st.session_state["draft_wf_name"] = initial_wf.name
        st.session_state["draft_wf_id"] = initial_wf.workflow_id
    if "selected_preset" not in st.session_state:
        st.session_state["selected_preset"] = "ml_pipeline"
    if "num_workers" not in st.session_state:
        st.session_state["num_workers"] = 3
    if "policy_value" not in st.session_state:
        st.session_state["policy_value"] = SchedulingPolicy.ROUND_ROBIN.value
    if "controller" not in st.session_state:
        st.session_state["controller"] = None
    if "controller_num_workers" not in st.session_state:
        st.session_state["controller_num_workers"] = None
    if "workers_started" not in st.session_state:
        st.session_state["workers_started"] = False
    if "active_workflow" not in st.session_state:
        st.session_state["active_workflow"] = None
    if "benchmark_results" not in st.session_state:
        st.session_state["benchmark_results"] = None
    if "recovery_timeout_sec" not in st.session_state:
        st.session_state["recovery_timeout_sec"] = 5.0
    if "all_workers_fail_tasks" not in st.session_state:
        st.session_state["all_workers_fail_tasks"] = False


def _sync_num_workers(source_key: str) -> None:
    """Keep sidebar and execution-tab worker count selectors synchronized."""
    val = int(st.session_state[source_key])
    st.session_state["num_workers"] = val
    st.session_state["sidebar_num_workers"] = val
    st.session_state["exec_num_workers"] = val


def _sync_policy(source_key: str) -> None:
    """Keep sidebar and execution-tab policy selectors synchronized."""
    val = str(st.session_state[source_key])
    st.session_state["policy_value"] = val
    st.session_state["sidebar_policy"] = val
    st.session_state["exec_policy"] = val
    ctrl: MainController | None = st.session_state.get("controller")
    if ctrl is not None:
        ctrl.set_policy(SchedulingPolicy(val))


def _get_or_create_controller(num_workers: int, policy: SchedulingPolicy) -> MainController:
    """Return the session MainController, creating one if absent."""
    ctrl: MainController | None = st.session_state.get("controller")
    if ctrl is None:
        ctrl = MainController(
            config=EngineConfig(
                worker_recovery_timeout_sec=float(st.session_state.get("recovery_timeout_sec", 5.0))
            ),
            policy=policy,
            num_workers=num_workers,
        )
        _ACTIVE_CONTROLLERS.append(ctrl)
        st.session_state["controller"] = ctrl
        st.session_state["controller_num_workers"] = num_workers
        st.session_state["workers_started"] = False
    else:
        ctrl.set_policy(policy)
        ctrl.set_worker_recovery_timeout(float(st.session_state.get("recovery_timeout_sec", 5.0)))
    return ctrl


def _ensure_workers_running(
    num_workers: int,
    policy: SchedulingPolicy,
    *,
    force_restart: bool = False,
) -> MainController:
    """Ensure the session MainController has been initialized with a worker pool.

    When `force_restart` is False, already-started pools are NOT silently respawned if
    workers have crashed, so submitting a workflow against a crashed pool exercises
    the configured worker-recovery wait and failure handling.
    """
    ctrl = _get_or_create_controller(num_workers, policy)
    prev_count = st.session_state.get("controller_num_workers")
    started = bool(st.session_state.get("workers_started", False))

    if force_restart or not started or prev_count != num_workers:
        ctrl.start_workers(num_workers=num_workers)
        st.session_state["controller_num_workers"] = num_workers
        st.session_state["workers_started"] = True
    return ctrl


def _stop_session_controller() -> None:
    """Stop workers and reset session controller run state."""
    ctrl: MainController | None = st.session_state.get("controller")
    if ctrl is not None:
        ctrl.shutdown()
        if ctrl in _ACTIVE_CONTROLLERS:
            _ACTIVE_CONTROLLERS.remove(ctrl)
    st.session_state["controller"] = None
    st.session_state["controller_num_workers"] = None
    st.session_state["workers_started"] = False


def _build_comparison_chart(
    summary_df: pd.DataFrame,
    metric_col: str,
    y_label: str,
    title: str,
) -> go.Figure:
    """Build a grouped Plotly bar chart comparing scheduling policies across workflows."""
    fig = go.Figure()
    policy_colors = {
        SchedulingPolicy.ROUND_ROBIN.value: "#3b82f6",
        SchedulingPolicy.WORKER_AWARE.value: "#10b981",
    }

    for policy_val in summary_df["policy"].unique():
        subset = summary_df[summary_df["policy"] == policy_val]
        fig.add_trace(
            go.Bar(
                name=policy_val,
                x=subset["scenario_name"],
                y=subset[metric_col],
                marker_color=policy_colors.get(policy_val, "#f59e0b"),
                text=[f"{v:.3f}" if isinstance(v, float) else str(v) for v in subset[metric_col]],
                textposition="auto",
            )
        )

    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center", y=0.97, yanchor="top"),
        barmode="group",
        xaxis_title="Workflow",
        yaxis_title=y_label,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=32, r=24, t=56, b=72),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
    )
    return fig


def _render_sidebar() -> None:
    """Render sidebar cluster controls and live status summary."""
    with st.sidebar:
        st.header("Cluster Controls")
        st.slider(
            "Worker Pool Count",
            min_value=1,
            max_value=4,
            value=int(st.session_state["num_workers"]),
            key="sidebar_num_workers",
            on_change=_sync_num_workers,
            args=("sidebar_num_workers",),
        )
        policy_options = [SchedulingPolicy.ROUND_ROBIN.value, SchedulingPolicy.WORKER_AWARE.value]
        st.selectbox(
            "Scheduling Policy",
            options=policy_options,
            index=policy_options.index(st.session_state["policy_value"]),
            key="sidebar_policy",
            on_change=_sync_policy,
            args=("sidebar_policy",),
        )
        recovery_timeout = st.number_input(
            "Worker Recovery Timeout (s)",
            min_value=1.0,
            max_value=30.0,
            value=float(st.session_state["recovery_timeout_sec"]),
            step=0.5,
            key="sidebar_recovery_timeout",
            help="Wait duration when all workers crash before terminating the workflow as FAILED.",
        )
        st.session_state["recovery_timeout_sec"] = float(recovery_timeout)
        ctrl_existing: MainController | None = st.session_state.get("controller")
        if ctrl_existing is not None:
            ctrl_existing.set_worker_recovery_timeout(float(recovery_timeout))

        col1, col2 = st.columns(2)
        with col1:
            if st.button("Start / Resize", key="sidebar_start_workers_btn", width="stretch"):
                try:
                    with st.spinner("Starting worker processes..."):
                        _ensure_workers_running(
                            int(st.session_state["num_workers"]),
                            SchedulingPolicy(st.session_state["policy_value"]),
                            force_restart=True,
                        )
                    st.success("Workers online.")
                except Exception as exc:
                    st.error(f"Failed to start workers: {exc}")
        with col2:
            if st.button("Stop Workers", key="sidebar_stop_workers_btn", width="stretch"):
                _stop_session_controller()
                st.info("Workers stopped.")

        ctrl: MainController | None = st.session_state.get("controller")
        if ctrl is not None and st.session_state.get("workers_started"):
            workers = ctrl.state_manager.get_all_workers()
            total_workers = len(workers) if workers else int(st.session_state["num_workers"])
            alive_count = sum(
                1
                for w in workers
                if w.status != WorkerStatus.FAILED and ctrl.worker_pool.is_alive(w.worker_id)
            )
            if alive_count == total_workers:
                st.success(f"Pool Online: {alive_count}/{total_workers} alive")
            else:
                st.warning(f"Pool Degraded: {alive_count}/{total_workers} alive")
            st.caption(f"IPC Port: {ctrl.ipc_port or 'N/A'} | Policy: {st.session_state['policy_value']}")
        else:
            st.info("Pool Idle (starts automatically on execution)")


def _render_builder_tab() -> None:
    """Render Tab 1: Workflow Builder & DAG Preview."""
    st.subheader("Workflow Builder & DAG Preview")
    presets = get_preset_workflows()
    preset_names = list(presets.keys())

    preset_col, btn_col = st.columns([3, 1])
    with preset_col:
        chosen_preset = st.selectbox(
            "Load Preset Workflow",
            options=preset_names,
            index=preset_names.index(st.session_state["selected_preset"])
            if st.session_state["selected_preset"] in preset_names
            else 0,
            key="preset_select",
        )
    with btn_col:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("Load Preset", key="load_preset_btn", width="stretch"):
            loaded = _clone_workflow(presets[chosen_preset])
            st.session_state["selected_preset"] = chosen_preset
            st.session_state["draft_workflow"] = loaded
            st.session_state["draft_wf_name"] = loaded.name
            st.session_state["draft_wf_id"] = loaded.workflow_id
            st.rerun()

    draft: WorkflowDef = st.session_state["draft_workflow"]

    meta_col1, meta_col2 = st.columns(2)
    with meta_col1:
        new_name = st.text_input("Workflow Name", key="draft_wf_name")
        draft.name = new_name.strip() or draft.name
    with meta_col2:
        new_id = st.text_input("Workflow ID", key="draft_wf_id")
        draft.workflow_id = new_id.strip() or draft.workflow_id

    with st.expander("Add / Update Task", expanded=False):
        with st.form("add_task_form", clear_on_submit=True):
            c1, c2, c3 = st.columns(3)
            with c1:
                task_id = st.text_input("Task ID", placeholder="e.g. normalize_data")
                task_name = st.text_input("Task Name", placeholder="e.g. Normalize Data")
            with c2:
                operation = st.selectbox("Operation", options=list(TASK_OPERATIONS.keys()))
                existing_ids = list(draft.tasks.keys())
                dependencies = st.multiselect("Dependencies", options=existing_ids)
            with c3:
                data_key_choice = st.selectbox("Input Data Key", options=list(_INPUT_DATA_KEY_OPTIONS))
                custom_data_key = st.text_input(
                    "Custom Data Key (if 'custom' selected)",
                    placeholder="e.g. custom_shard_0",
                )

            n1, n2, n3 = st.columns(3)
            with n1:
                data_size_mb = st.number_input(
                    "Data Size (MB)", min_value=0.0, max_value=5000.0, value=50.0, step=5.0
                )
            with n2:
                base_duration_sec = st.number_input(
                    "Base Duration (s)", min_value=0.05, max_value=30.0, value=0.30, step=0.05
                )
            with n3:
                st.markdown("<br>", unsafe_allow_html=True)
                simulate_error = st.checkbox("Simulate Task Error", value=False)

            submitted = st.form_submit_button("Add / Update Task")
            if submitted:
                clean_id = task_id.strip()
                if not clean_id:
                    st.error("Task ID is required.")
                else:
                    resolved_key = (
                        custom_data_key.strip() if data_key_choice == "custom" else data_key_choice
                    )
                    draft.tasks[clean_id] = TaskSpec(
                        task_id=clean_id,
                        name=task_name.strip() or clean_id,
                        operation=operation,
                        dependencies=[d for d in dependencies if d != clean_id],
                        input_data_key=resolved_key,
                        data_size_mb=float(data_size_mb),
                        base_duration_sec=float(base_duration_sec),
                        simulate_error=bool(simulate_error),
                    )
                    st.success(f"Saved task '{clean_id}'.")
                    st.rerun()

    left_col, right_col = st.columns([1.05, 1.25])
    with left_col:
        st.markdown("#### Current Tasks")
        if draft.tasks:
            task_rows = [
                {
                    "task_id": spec.task_id,
                    "name": spec.name,
                    "operation": spec.operation,
                    "dependencies": ", ".join(spec.dependencies) if spec.dependencies else "-",
                    "input_data_key": spec.input_data_key or "-",
                    "data_size_mb": spec.data_size_mb,
                    "base_duration_sec": spec.base_duration_sec,
                    "simulate_error": spec.simulate_error,
                }
                for spec in draft.tasks.values()
            ]
            st.dataframe(pd.DataFrame(task_rows), width="stretch", hide_index=True)

            del_col, btn_del_col, btn_clear_col = st.columns([2, 1, 1])
            with del_col:
                task_to_delete = st.selectbox(
                    "Select Task to Remove",
                    options=list(draft.tasks.keys()),
                    key="delete_task_select",
                )
            with btn_del_col:
                st.markdown("<br>", unsafe_allow_html=True)
                if st.button("Delete Task", key="delete_task_btn", width="stretch"):
                    draft.tasks.pop(task_to_delete, None)
                    for spec in draft.tasks.values():
                        spec.dependencies = [d for d in spec.dependencies if d != task_to_delete]
                    st.rerun()
            with btn_clear_col:
                st.markdown("<br>", unsafe_allow_html=True)
                if st.button("Clear All", key="clear_tasks_btn", width="stretch"):
                    draft.tasks.clear()
                    st.rerun()
        else:
            st.info("No tasks in draft workflow. Load a preset or add tasks above.")

    with right_col:
        st.markdown("#### DAG Validation & Preview")
        dep_manager = DependencyManager()
        try:
            dep_manager.validate_workflow(draft)
            st.success(f"Valid DAG ({len(draft.tasks)} tasks)")
            fig = build_dag_figure(draft)
            st.plotly_chart(fig, width="stretch")
        except WorkflowValidationError as exc:
            st.error(f"Invalid Workflow DAG: {exc}")
            if not draft.tasks:
                st.plotly_chart(build_dag_figure(draft), width="stretch")


def _render_metrics_cards(metrics_dict: dict[str, Any]) -> None:
    """Render the 6 core execution metrics as Streamlit metric cards."""
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric(
            "Completion Time",
            f"{metrics_dict.get('completion_time_sec', 0.0):.2f} s",
        )
        st.metric(
            "Est. Data Movement",
            f"{metrics_dict.get('estimated_data_movement_mb', 0.0):.1f} MB",
        )
    with c2:
        total_tasks = int(metrics_dict.get("total_tasks", 0))
        completed_tasks = int(metrics_dict.get("completed_tasks", 0))
        success_pct = float(metrics_dict.get("success_rate", 0.0)) * 100.0
        st.metric(
            "Success Rate",
            f"{success_pct:.1f}%",
            delta=f"{completed_tasks}/{total_tasks} tasks",
        )
        avg_util_pct = float(metrics_dict.get("avg_worker_utilization", 0.0)) * 100.0
        st.metric("Avg Worker Utilization", f"{avg_util_pct:.1f}%")
    with c3:
        retries = int(metrics_dict.get("total_retries", 0))
        st.metric(
            "Avg Recovery Time",
            f"{metrics_dict.get('avg_recovery_time_sec', 0.0):.3f} s",
            delta=f"{retries} retries",
        )
        st.metric(
            "Controller Overhead",
            f"{metrics_dict.get('controller_overhead_sec', 0.0):.4f} s",
        )


def _render_execution_tab() -> None:
    """Render Tab 2: Live Execution & Failure Recovery."""
    st.subheader("Live Execution & Failure Recovery")

    policy_options = [SchedulingPolicy.ROUND_ROBIN.value, SchedulingPolicy.WORKER_AWARE.value]
    c1, c2, c3, c4 = st.columns([1.4, 1.2, 1.4, 1.0])
    with c1:
        exec_policy_val = st.selectbox(
            "Scheduling Policy",
            options=policy_options,
            index=policy_options.index(st.session_state["policy_value"]),
            key="exec_policy",
            on_change=_sync_policy,
            args=("exec_policy",),
        )
    with c2:
        exec_num_workers = st.slider(
            "Workers (1 - 4)",
            min_value=1,
            max_value=4,
            value=int(st.session_state["num_workers"]),
            key="exec_num_workers",
            on_change=_sync_num_workers,
            args=("exec_num_workers",),
        )
    with c3:
        st.markdown("<br>", unsafe_allow_html=True)
        execute_clicked = st.button(
            "Submit & Execute Workflow",
            type="primary",
            key="submit_execute_btn",
            width="stretch",
        )
    with c4:
        st.markdown("<br>", unsafe_allow_html=True)
        refresh_clicked = st.button("Refresh", key="refresh_exec_btn", width="stretch")

    auto_refresh = st.checkbox(
        "Auto-refresh while workflow is running",
        value=True,
        key="auto_refresh_toggle",
    )

    if execute_clicked:
        draft: WorkflowDef = st.session_state["draft_workflow"]
        try:
            DependencyManager().validate_workflow(draft)
            policy_enum = SchedulingPolicy(exec_policy_val)
            with st.spinner("Ensuring worker pool is ready and starting execution..."):
                ctrl = _ensure_workers_running(int(exec_num_workers), policy_enum)
                wf_copy = _clone_workflow(draft)
                ctrl.submit_workflow(wf_copy, policy=policy_enum)
                ctrl.start_execution()
                st.session_state["active_workflow"] = wf_copy
            st.rerun()
        except Exception as exc:
            st.error(f"Cannot execute workflow: {exc}")

    if refresh_clicked:
        st.rerun()

    ctrl: MainController | None = st.session_state.get("controller")
    if ctrl is None:
        st.info("Click **Submit & Execute Workflow** to launch worker processes and run the draft DAG.")
        return

    snapshot = ctrl.get_snapshot()
    is_running = bool(snapshot.get("is_running", False))
    finished = bool(snapshot.get("finished", False))
    recovery_remaining = snapshot.get("recovery_wait_remaining_sec")

    if is_running and recovery_remaining is not None:
        st.error(
            f"All workers unavailable — waiting for recovery ({float(recovery_remaining):.1f}s remaining)..."
        )
    elif is_running:
        st.warning("Workflow execution in progress...")
    elif finished and snapshot.get("workflow_failed"):
        st.error(snapshot.get("workflow_error") or "Workflow failed.")
    elif finished:
        st.success(f"Workflow '{snapshot.get('workflow_name')}' finished.")

    # Worker Status & Failure Simulation Panel
    st.markdown("#### Worker Status & Failure Simulation")
    workers_dict: dict[str, dict[str, Any]] = snapshot.get("workers", {})
    now = time.time()
    if workers_dict:
        worker_rows = [
            {
                "worker_id": w["worker_id"],
                "name": w["name"],
                "pid": w["pid"],
                "capacity": w["capacity"],
                "local_datasets": ", ".join(w.get("local_datasets", [])),
                "status": w["status"],
                "current_task_id": w["current_task_id"] or "-",
                "heartbeat_age_sec": round(max(0.0, now - float(w["last_heartbeat"])), 2)
                if w.get("last_heartbeat")
                else None,
                "tasks_completed": w["tasks_completed"],
                "failure_count": w["failure_count"],
            }
            for w in workers_dict.values()
        ]
        st.dataframe(pd.DataFrame(worker_rows), width="stretch", hide_index=True)

        if "exec_flash" in st.session_state and st.session_state["exec_flash"]:
            flash_level, flash_msg = st.session_state.pop("exec_flash")
            if flash_level == "success":
                st.success(flash_msg)
            elif flash_level == "warning":
                st.warning(flash_msg)

        w_sel_col, b1, b2, b3 = st.columns([1.2, 1.2, 1.4, 1.1])
        with w_sel_col:
            target_worker = st.selectbox(
                "Target Worker",
                options=list(workers_dict.keys()),
                key="fault_worker_select",
            )
        with b1:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("Simulate Hard Crash", key="crash_worker_btn", width="stretch"):
                try:
                    ctrl.simulate_worker_crash(target_worker, immediate_detect=False)
                    st.session_state["exec_flash"] = (
                        "warning",
                        f"Hard-crashed worker '{target_worker}'. Heartbeat timeout will detect failure.",
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Crash simulation failed: {exc}")
        with b2:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("Simulate Freeze (Stop Heartbeats)", key="freeze_worker_btn", width="stretch"):
                try:
                    ctrl.simulate_worker_freeze(target_worker)
                    st.session_state["exec_flash"] = (
                        "warning",
                        f"Froze heartbeats on worker '{target_worker}'.",
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Freeze simulation failed: {exc}")
        with b3:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("Revive Worker", key="revive_worker_btn", width="stretch"):
                try:
                    with st.spinner(f"Reviving worker '{target_worker}'..."):
                        new_pid = ctrl.revive_worker(target_worker)
                    st.session_state["exec_flash"] = (
                        "success",
                        f"Worker '{target_worker}' revived (PID {new_pid}).",
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Revive failed: {exc}")

        c_all_col, fail_mode_col = st.columns([1.2, 2.0])
        with c_all_col:
            if st.button("Crash All Workers", key="crash_all_workers_btn", width="stretch"):
                try:
                    was_running = ctrl.is_running
                    ctrl.crash_all_workers(immediate_detect=False)
                    msg = (
                        "Crashed all workers. Waiting for heartbeat timeout and recovery window..."
                        if was_running
                        else "Crashed all workers. Click Submit & Execute (or Revive / Start / Resize to recover)."
                    )
                    st.session_state["exec_flash"] = ("warning", msg)
                    st.rerun()
                except Exception as exc:
                    st.error(f"Crash all failed: {exc}")
        with fail_mode_col:
            fail_all_checked = st.checkbox(
                "Simulate Repeated Task Failures (All Workers)",
                value=bool(snapshot.get("all_workers_fail_tasks", False)),
                key="all_workers_fail_tasks_checkbox",
                help="Forces every worker to fail assigned tasks so tasks exhaust max_retries=2 and mark the workflow FAILED.",
            )
            if fail_all_checked != bool(snapshot.get("all_workers_fail_tasks", False)):
                ctrl.set_all_workers_fail_tasks(fail_all_checked)
                st.session_state["all_workers_fail_tasks"] = fail_all_checked
                st.rerun()

    # Live DAG Visualization
    active_wf: WorkflowDef | None = st.session_state.get("active_workflow")
    if active_wf is not None:
        st.markdown("#### Live Workflow DAG")
        task_records = ctrl.state_manager.get_all_tasks()
        dag_fig = build_dag_figure(active_wf, task_records=task_records)
        st.plotly_chart(dag_fig, width="stretch")

    # Live Task Status Table & Event Log
    tasks_dict: dict[str, dict[str, Any]] = snapshot.get("tasks", {})
    if tasks_dict:
        st.markdown("#### Live Task Status")
        task_rows = [
            {
                "task_id": t["task_id"],
                "name": t["name"],
                "status": t["status"],
                "assigned_worker_id": t["assigned_worker_id"] or "-",
                "attempt_id": t["attempt_id"],
                "retry_count": t["retry_count"],
                "data_moved_mb": round(float(t.get("data_moved_mb", 0.0)), 2),
                "duration_sec": round(float(t["duration_sec"]), 3)
                if t.get("duration_sec") is not None
                else None,
                "error": t.get("error") or "",
            }
            for t in tasks_dict.values()
        ]
        st.dataframe(pd.DataFrame(task_rows), width="stretch", hide_index=True)

    events = ctrl.state_manager.get_events()
    if events:
        st.markdown("#### Execution & Recovery Event Log")
        event_rows = [
            {
                "time": time.strftime("%H:%M:%S", time.localtime(ev.timestamp)),
                "event_type": ev.event_type,
                "task_id": ev.task_id or "-",
                "worker_id": ev.worker_id or "-",
                "attempt_id": str(ev.attempt_id) if ev.attempt_id is not None else "-",
                "message": ev.message,
            }
            for ev in reversed(events)
        ]
        st.dataframe(pd.DataFrame(event_rows), width="stretch", hide_index=True, height=240)

    metrics_dict: dict[str, Any] = snapshot.get("metrics", {})
    if metrics_dict and snapshot.get("workflow_id") is not None:
        st.markdown("#### Execution Metrics")
        _render_metrics_cards(metrics_dict)

    if is_running and auto_refresh:
        time.sleep(0.4)
        st.rerun()


def _render_benchmark_tab() -> None:
    """Render Tab 3: Policy Comparison & Benchmarks."""
    st.subheader("Policy Comparison & Benchmarks")
    presets = get_preset_workflows()
    preset_names = list(presets.keys())

    c1, c2, c3, c4 = st.columns([2.2, 1.0, 1.0, 1.2])
    with c1:
        selected_names = st.multiselect(
            "Preset Workflows",
            options=preset_names,
            default=["ml_pipeline", "fan_out_fan_in"],
            key="bench_workflows_multiselect",
        )
    with c2:
        trials = st.slider(
            "Trials per Policy",
            min_value=1,
            max_value=3,
            value=1,
            key="bench_trials_slider",
        )
    with c3:
        bench_workers = st.slider(
            "Workers",
            min_value=3,
            max_value=4,
            value=3,
            key="bench_workers_slider",
        )
    with c4:
        st.markdown("<br>", unsafe_allow_html=True)
        inject_crash = st.checkbox(
            "Inject Worker Crash",
            value=False,
            key="bench_inject_crash",
        )

    if st.button("Run Policy Comparison", type="primary", key="run_benchmark_btn"):
        if not selected_names:
            st.error("Select at least one preset workflow to benchmark.")
        else:
            status_placeholder = st.empty()
            selected_workflows = {name: presets[name] for name in selected_names}

            def _on_progress(msg: str) -> None:
                status_placeholder.info(msg)

            try:
                results = run_policy_comparison(
                    workflows=selected_workflows,
                    policies=[SchedulingPolicy.ROUND_ROBIN, SchedulingPolicy.WORKER_AWARE],
                    num_workers=int(bench_workers),
                    trials=int(trials),
                    inject_failure=bool(inject_crash),
                    progress_callback=_on_progress,
                )
                st.session_state["benchmark_results"] = results
                status_placeholder.success(
                    f"Completed {len(results)} benchmark runs across {len(selected_workflows)} workflows."
                )
            except Exception as exc:
                status_placeholder.error(f"Benchmark failed: {exc}")

    results: list[BenchmarkResult] | None = st.session_state.get("benchmark_results")
    if not results:
        st.info(
            "Select workflows and click **Run Policy Comparison** to compare "
            "Round Robin vs. Worker-Aware scheduling across real worker processes."
        )
        return

    summary_df = summarize_comparison(results)
    st.markdown("#### Aggregated Policy Summary")
    st.dataframe(summary_df, width="stretch", hide_index=True)

    st.markdown("#### Metric Comparison Charts")
    for idx in range(0, len(_BENCHMARK_METRIC_CHARTS), 2):
        col_left, col_right = st.columns(2)
        for col, spec in zip((col_left, col_right), _BENCHMARK_METRIC_CHARTS[idx : idx + 2]):
            metric_col, y_label, chart_title = spec
            with col:
                fig = _build_comparison_chart(summary_df, metric_col, y_label, chart_title)
                st.plotly_chart(fig, width="stretch")

    with st.expander("Raw Trial Results", expanded=False):
        st.dataframe(comparison_dataframe(results), width="stretch", hide_index=True)


def main() -> None:
    """Configure and render the ForgeFlow Streamlit application."""
    st.set_page_config(
        page_title="ForgeFlow — Distributed Workflow Engine",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _ensure_session_state()

    st.title("ForgeFlow: Distributed DAG Workflow Execution Engine")
    st.caption(
        "Multi-process master-worker workflow orchestrator with heartbeats, "
        "fault recovery, and locality-aware scheduling."
    )

    _render_sidebar()

    tab_builder, tab_exec, tab_bench = st.tabs(
        [
            "1. Workflow Builder & DAG Preview",
            "2. Live Execution & Failure Recovery",
            "3. Policy Comparison & Benchmarks",
        ]
    )
    with tab_builder:
        _render_builder_tab()
    with tab_exec:
        _render_execution_tab()
    with tab_bench:
        _render_benchmark_tab()


if __name__ == "__main__":
    main()
