"""Predefined safe task operations, default worker profiles, and preset workflows."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable
from typing import Any

from forgeflow.models import TaskSpec, WorkerProfile, WorkflowDef

OperationFn = Callable[..., dict[str, Any]]


def _run_deterministic_operation(
    operation_name: str,
    *,
    base_duration_sec: float = 0.25,
    capacity: float | None = None,
    worker_capacity: float | None = None,
    simulate_error: bool = False,
    input_data_key: str = "",
    data_size_mb: float = 0.0,
    metadata: dict[str, Any] | None = None,
    extra_metrics: dict[str, Any] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Execute a deterministic lightweight CPU + sleep workload scaled by worker capacity."""
    if simulate_error:
        raise RuntimeError(f"Simulated error during operation '{operation_name}'")

    effective_capacity = (
        worker_capacity
        if worker_capacity is not None
        else (capacity if capacity is not None else 1.0)
    )
    if effective_capacity <= 0:
        raise ValueError(f"Worker capacity must be positive, got {effective_capacity}")

    safe_base = max(0.0, float(base_duration_sec))
    target_duration = safe_base / float(effective_capacity)

    start = time.perf_counter()

    # Deterministic lightweight CPU digest so results are reproducible without heavy memory/disk use.
    seed = f"{operation_name}|{input_data_key}|{data_size_mb:.3f}|{sorted((metadata or {}).items())}"
    digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16]
    acc = 0
    for idx in range(500):
        acc = (acc * 31 + idx + ord(digest[idx % len(digest)])) & 0xFFFFFFFF

    remaining = target_duration - (time.perf_counter() - start)
    if remaining > 0:
        time.sleep(remaining)

    actual_duration = time.perf_counter() - start

    summary: dict[str, Any] = {
        "operation": operation_name,
        "status": "completed",
        "input_data_key": input_data_key,
        "data_size_mb": float(data_size_mb),
        "worker_capacity": float(effective_capacity),
        "expected_duration_sec": round(target_duration, 6),
        "actual_duration_sec": round(actual_duration, 6),
        "checksum": digest,
        "work_token": acc,
    }
    if metadata:
        summary["metadata"] = dict(metadata)
    if extra_metrics:
        summary["metrics"] = dict(extra_metrics)
    if kwargs:
        summary["context"] = {k: v for k, v in kwargs.items() if v is not None}
    return summary


def ingest_dataset(**kwargs: Any) -> dict[str, Any]:
    """Ingest and validate a raw dataset."""
    size_mb = float(kwargs.get("data_size_mb", 0.0))
    return _run_deterministic_operation(
        "ingest_dataset",
        extra_metrics={"records_ingested": max(1, int(size_mb * 100))},
        **kwargs,
    )


def clean_data(**kwargs: Any) -> dict[str, Any]:
    """Normalize and deduplicate dataset records."""
    size_mb = float(kwargs.get("data_size_mb", 0.0))
    return _run_deterministic_operation(
        "clean_data",
        extra_metrics={"records_cleaned": max(1, int(size_mb * 95)), "dropped_ratio": 0.05},
        **kwargs,
    )


def extract_features(**kwargs: Any) -> dict[str, Any]:
    """Extract feature vectors from cleaned records."""
    return _run_deterministic_operation(
        "extract_features",
        extra_metrics={"feature_count": 64},
        **kwargs,
    )


def train_model_a(**kwargs: Any) -> dict[str, Any]:
    """Train candidate Model A on extracted features."""
    return _run_deterministic_operation(
        "train_model_a",
        extra_metrics={"model": "ModelA", "validation_score": 0.912},
        **kwargs,
    )


def train_model_b(**kwargs: Any) -> dict[str, Any]:
    """Train candidate Model B on extracted features."""
    return _run_deterministic_operation(
        "train_model_b",
        extra_metrics={"model": "ModelB", "validation_score": 0.928},
        **kwargs,
    )


def evaluate_models(**kwargs: Any) -> dict[str, Any]:
    """Compare trained models on evaluation data."""
    return _run_deterministic_operation(
        "evaluate_models",
        extra_metrics={"selected_model": "ModelB", "f1_score": 0.924},
        **kwargs,
    )


def aggregate_results(**kwargs: Any) -> dict[str, Any]:
    """Aggregate upstream task outputs into a final summary artifact."""
    return _run_deterministic_operation(
        "aggregate_results",
        extra_metrics={"artifacts_merged": 1, "report_ready": True},
        **kwargs,
    )


def transform_shard(**kwargs: Any) -> dict[str, Any]:
    """Transform a partitioned data shard in parallel."""
    metadata = kwargs.get("metadata") or {}
    shard_id = metadata.get("shard", 0)
    return _run_deterministic_operation(
        "transform_shard",
        extra_metrics={"shard": shard_id, "transformed": True},
        **kwargs,
    )


TASK_OPERATIONS: dict[str, OperationFn] = {
    "ingest_dataset": ingest_dataset,
    "clean_data": clean_data,
    "extract_features": extract_features,
    "train_model_a": train_model_a,
    "train_model_b": train_model_b,
    "evaluate_models": evaluate_models,
    "aggregate_results": aggregate_results,
    "transform_shard": transform_shard,
}


def execute_operation(
    operation: str,
    *,
    base_duration_sec: float = 0.25,
    capacity: float | None = None,
    worker_capacity: float | None = None,
    simulate_error: bool = False,
    input_data_key: str = "",
    data_size_mb: float = 0.0,
    metadata: dict[str, Any] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Look up a registered operation by name and execute it."""
    op_fn = TASK_OPERATIONS.get(operation)
    if op_fn is None:
        raise KeyError(f"Unknown task operation: '{operation}'")
    return op_fn(
        base_duration_sec=base_duration_sec,
        capacity=capacity,
        worker_capacity=worker_capacity,
        simulate_error=simulate_error,
        input_data_key=input_data_key,
        data_size_mb=data_size_mb,
        metadata=metadata,
        **kwargs,
    )


DEFAULT_WORKER_PROFILES: tuple[WorkerProfile, ...] = (
    WorkerProfile(
        worker_id="W1",
        name="Worker-1",
        capacity=1.5,
        local_datasets={"raw_dataset", "features_cache", "model_a_data"},
    ),
    WorkerProfile(
        worker_id="W2",
        name="Worker-2",
        capacity=1.0,
        local_datasets={"cleaned_dataset", "model_b_data"},
    ),
    WorkerProfile(
        worker_id="W3",
        name="Worker-3",
        capacity=0.75,
        local_datasets={"eval_dataset"},
    ),
    WorkerProfile(
        worker_id="W4",
        name="Worker-4",
        capacity=1.25,
        local_datasets={"raw_dataset", "eval_dataset"},
    ),
)


def get_default_worker_profiles(num_workers: int = 3) -> list[WorkerProfile]:
    """Return fresh copies of the first `num_workers` default worker profiles (1 to 4)."""
    if not 1 <= num_workers <= len(DEFAULT_WORKER_PROFILES):
        raise ValueError(
            f"num_workers must be between 1 and {len(DEFAULT_WORKER_PROFILES)}, got {num_workers}"
        )
    return [
        WorkerProfile(
            worker_id=p.worker_id,
            name=p.name,
            capacity=p.capacity,
            local_datasets=set(p.local_datasets),
        )
        for p in DEFAULT_WORKER_PROFILES[:num_workers]
    ]


def _build_workflow(workflow_id: str, name: str, specs: list[TaskSpec]) -> WorkflowDef:
    """Create a WorkflowDef from a list of TaskSpec nodes."""
    return WorkflowDef(
        workflow_id=workflow_id,
        name=name,
        tasks={spec.task_id: spec for spec in specs},
    )


def _build_ml_pipeline() -> WorkflowDef:
    """Dataset -> Data Cleaning -> Feature Extraction -> [Model A, Model B] -> Evaluation -> Final Result."""
    specs = [
        TaskSpec(
            task_id="dataset",
            name="Dataset",
            operation="ingest_dataset",
            dependencies=[],
            input_data_key="raw_dataset",
            data_size_mb=120.0,
            base_duration_sec=0.30,
        ),
        TaskSpec(
            task_id="data_cleaning",
            name="Data Cleaning",
            operation="clean_data",
            dependencies=["dataset"],
            input_data_key="cleaned_dataset",
            data_size_mb=100.0,
            base_duration_sec=0.35,
        ),
        TaskSpec(
            task_id="feature_extraction",
            name="Feature Extraction",
            operation="extract_features",
            dependencies=["data_cleaning"],
            input_data_key="features_cache",
            data_size_mb=80.0,
            base_duration_sec=0.40,
        ),
        TaskSpec(
            task_id="model_a",
            name="Model A",
            operation="train_model_a",
            dependencies=["feature_extraction"],
            input_data_key="model_a_data",
            data_size_mb=60.0,
            base_duration_sec=0.50,
        ),
        TaskSpec(
            task_id="model_b",
            name="Model B",
            operation="train_model_b",
            dependencies=["feature_extraction"],
            input_data_key="model_b_data",
            data_size_mb=60.0,
            base_duration_sec=0.50,
        ),
        TaskSpec(
            task_id="evaluation",
            name="Evaluation",
            operation="evaluate_models",
            dependencies=["model_a", "model_b"],
            input_data_key="eval_dataset",
            data_size_mb=40.0,
            base_duration_sec=0.35,
        ),
        TaskSpec(
            task_id="final_result",
            name="Final Result",
            operation="aggregate_results",
            dependencies=["evaluation"],
            input_data_key="eval_dataset",
            data_size_mb=15.0,
            base_duration_sec=0.20,
        ),
    ]
    return _build_workflow("ml_pipeline", "ML Training & Evaluation Pipeline", specs)


def _build_chain() -> WorkflowDef:
    """5-task sequential dependency chain."""
    chain_defs = [
        ("step_1", "Step 1: Ingest", "ingest_dataset", "raw_dataset", 80.0, 0.25),
        ("step_2", "Step 2: Clean", "clean_data", "cleaned_dataset", 70.0, 0.25),
        ("step_3", "Step 3: Features", "extract_features", "features_cache", 60.0, 0.25),
        ("step_4", "Step 4: Transform", "transform_shard", "model_a_data", 40.0, 0.25),
        ("step_5", "Step 5: Aggregate", "aggregate_results", "eval_dataset", 20.0, 0.20),
    ]
    specs: list[TaskSpec] = []
    for idx, (task_id, name, op, data_key, size_mb, dur) in enumerate(chain_defs):
        deps = [chain_defs[idx - 1][0]] if idx > 0 else []
        specs.append(
            TaskSpec(
                task_id=task_id,
                name=name,
                operation=op,
                dependencies=deps,
                input_data_key=data_key,
                data_size_mb=size_mb,
                base_duration_sec=dur,
            )
        )
    return _build_workflow("chain", "5-Task Sequential Chain", specs)


def _build_fan_out_fan_in() -> WorkflowDef:
    """Scatter-gather parallel fan-out/fan-in DAG."""
    specs = [
        TaskSpec(
            task_id="scatter",
            name="Scatter Dataset",
            operation="ingest_dataset",
            dependencies=[],
            input_data_key="raw_dataset",
            data_size_mb=100.0,
            base_duration_sec=0.25,
        ),
    ]
    shard_keys = ["features_cache", "cleaned_dataset", "model_a_data", "model_b_data"]
    shard_ids: list[str] = []
    for idx, data_key in enumerate(shard_keys, start=1):
        shard_id = f"worker_shard_{idx}"
        shard_ids.append(shard_id)
        specs.append(
            TaskSpec(
                task_id=shard_id,
                name=f"Transform Shard {idx}",
                operation="transform_shard",
                dependencies=["scatter"],
                input_data_key=data_key,
                data_size_mb=35.0,
                base_duration_sec=0.30,
                metadata={"shard": idx},
            )
        )
    specs.append(
        TaskSpec(
            task_id="gather",
            name="Gather Results",
            operation="aggregate_results",
            dependencies=shard_ids,
            input_data_key="eval_dataset",
            data_size_mb=25.0,
            base_duration_sec=0.25,
        )
    )
    return _build_workflow("fan_out_fan_in", "Scatter-Gather Fan-Out/Fan-In", specs)


def _build_independent_branches() -> WorkflowDef:
    """3 independent multi-step branches running concurrently."""
    branch_configs = [
        ("branch_a", "Branch A", "raw_dataset", "features_cache", "model_a_data"),
        ("branch_b", "Branch B", "cleaned_dataset", "model_b_data", "eval_dataset"),
        ("branch_c", "Branch C", "raw_dataset", "eval_dataset", "features_cache"),
    ]
    specs: list[TaskSpec] = []
    for prefix, label, key1, key2, key3 in branch_configs:
        t1 = f"{prefix}_ingest"
        t2 = f"{prefix}_transform"
        t3 = f"{prefix}_aggregate"
        specs.extend(
            [
                TaskSpec(
                    task_id=t1,
                    name=f"{label}: Ingest",
                    operation="ingest_dataset",
                    dependencies=[],
                    input_data_key=key1,
                    data_size_mb=50.0,
                    base_duration_sec=0.25,
                ),
                TaskSpec(
                    task_id=t2,
                    name=f"{label}: Transform",
                    operation="transform_shard",
                    dependencies=[t1],
                    input_data_key=key2,
                    data_size_mb=40.0,
                    base_duration_sec=0.30,
                ),
                TaskSpec(
                    task_id=t3,
                    name=f"{label}: Aggregate",
                    operation="aggregate_results",
                    dependencies=[t2],
                    input_data_key=key3,
                    data_size_mb=20.0,
                    base_duration_sec=0.20,
                ),
            ]
        )
    return _build_workflow("independent_branches", "3 Independent Multi-Step Branches", specs)


def get_preset_workflows() -> dict[str, WorkflowDef]:
    """Return freshly constructed preset WorkflowDef instances keyed by preset name."""
    return {
        "ml_pipeline": _build_ml_pipeline(),
        "chain": _build_chain(),
        "fan_out_fan_in": _build_fan_out_fan_in(),
        "independent_branches": _build_independent_branches(),
    }
