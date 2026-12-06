"""End-to-end tests for Task 7: Policy benchmarking and Streamlit dashboard smoke checks."""

from __future__ import annotations

import importlib
import py_compile
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from forgeflow.evaluation.benchmark import (
    BenchmarkResult,
    comparison_dataframe,
    run_policy_comparison,
    summarize_comparison,
)
from forgeflow.models import EngineConfig, SchedulingPolicy, WorkflowMetrics
from forgeflow.tasks_catalog import get_preset_workflows


def test_benchmark_policy_comparison_chain_and_fan_out_fan_in() -> None:
    """Verify headless run_policy_comparison across chain and fan_out_fan_in for both policies."""
    presets = get_preset_workflows()
    target_workflows = {
        "chain": presets["chain"],
        "fan_out_fan_in": presets["fan_out_fan_in"],
    }
    progress_messages: list[str] = []

    results = run_policy_comparison(
        workflows=target_workflows,
        policies=[SchedulingPolicy.ROUND_ROBIN, SchedulingPolicy.WORKER_AWARE],
        num_workers=3,
        trials=1,
        inject_failure=False,
        progress_callback=progress_messages.append,
    )

    assert len(results) == 4
    assert len(progress_messages) == 4

    for res in results:
        assert isinstance(res, BenchmarkResult)
        assert isinstance(res.metrics, WorkflowMetrics)
        assert res.failure_injected is False
        assert res.trial_index == 0
        assert res.metrics.completion_time_sec > 0.0
        assert res.metrics.total_tasks > 0
        assert res.metrics.completed_tasks == res.metrics.total_tasks
        assert res.metrics.failed_tasks == 0
        assert res.metrics.success_rate == 1.0
        assert res.metrics.avg_recovery_time_sec == 0.0
        assert res.metrics.estimated_data_movement_mb >= 0.0
        assert len(res.metrics.worker_utilization) == 3
        assert all(0.0 <= u <= 1.0 for u in res.metrics.worker_utilization.values())
        assert res.metrics.controller_overhead_sec >= 0.0

    # Check data-locality benefit of Worker-Aware vs Round-Robin on both workflows.
    by_key = {(r.scenario_name, r.policy): r for r in results}
    for scenario in ("chain", "fan_out_fan_in"):
        rr_res = by_key[(scenario, "round_robin")]
        wa_res = by_key[(scenario, "worker_aware")]
        assert wa_res.metrics.estimated_data_movement_mb <= rr_res.metrics.estimated_data_movement_mb

    df = comparison_dataframe(results)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 4
    for col in (
        "scenario_name",
        "workflow_id",
        "policy",
        "failure_injected",
        "completion_time_sec",
        "success_rate",
        "avg_recovery_time_sec",
        "estimated_data_movement_mb",
        "avg_worker_utilization",
        "controller_overhead_sec",
        "total_retries",
    ):
        assert col in df.columns

    summary = summarize_comparison(results)
    assert isinstance(summary, pd.DataFrame)
    assert len(summary) == 4
    assert set(summary["policy"]) == {"round_robin", "worker_aware"}

    # Empty input handling
    assert comparison_dataframe([]).empty
    assert summarize_comparison([]).empty


def test_benchmark_ml_pipeline_with_failure_injection() -> None:
    """Verify run_policy_comparison with inject_failure=True triggers real recovery on ml_pipeline."""
    presets = get_preset_workflows()
    cfg = EngineConfig(
        heartbeat_interval_sec=0.3,
        heartbeat_timeout_sec=1.0,
        max_retries=2,
        default_workers=3,
        max_workers=4,
    )

    results = run_policy_comparison(
        workflows={"ml_pipeline": presets["ml_pipeline"]},
        policies=[SchedulingPolicy.WORKER_AWARE],
        num_workers=3,
        trials=1,
        inject_failure=True,
        config=cfg,
    )

    assert len(results) == 1
    res = results[0]
    assert res.scenario_name == "ml_pipeline"
    assert res.policy == "worker_aware"
    assert res.failure_injected is True
    assert res.metrics.total_tasks == 7
    assert res.metrics.completed_tasks == 7
    assert res.metrics.failed_tasks == 0
    assert res.metrics.success_rate == 1.0
    assert res.metrics.total_retries >= 1
    assert len(res.metrics.recovery_times_sec) >= 1
    assert res.metrics.avg_recovery_time_sec > 0.0
    assert res.metrics.completion_time_sec > 0.0


def test_frontend_app_import_and_streamlit_apptest() -> None:
    """Verify forgeflow.frontend.app compiles, imports cleanly, and renders via Streamlit AppTest."""
    app_path = Path(__file__).resolve().parents[1] / "forgeflow" / "frontend" / "app.py"
    assert app_path.exists()

    compiled = py_compile.compile(str(app_path), doraise=True)
    assert compiled is not None

    app_module = importlib.import_module("forgeflow.frontend.app")
    assert hasattr(app_module, "main")

    at = AppTest.from_file(str(app_path), default_timeout=20)
    at.run()
    assert not at.exception
    assert len(at.tabs) == 3
