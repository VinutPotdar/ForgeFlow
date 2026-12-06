"""Interactive Plotly DAG visualization for ForgeFlow workflows."""

from __future__ import annotations

from typing import Any

import networkx as nx
import plotly.graph_objects as go

from forgeflow.models import TaskRecord, TaskSpec, TaskStatus, WorkflowDef

STATUS_COLORS: dict[TaskStatus, str] = {
    TaskStatus.PENDING: "#94a3b8",
    TaskStatus.READY: "#f59e0b",
    TaskStatus.RUNNING: "#3b82f6",
    TaskStatus.COMPLETED: "#10b981",
    TaskStatus.FAILED: "#ef4444",
}

_STATUS_ORDER: tuple[TaskStatus, ...] = (
    TaskStatus.PENDING,
    TaskStatus.READY,
    TaskStatus.RUNNING,
    TaskStatus.COMPLETED,
    TaskStatus.FAILED,
)


def _build_workflow_graph(workflow: WorkflowDef) -> nx.DiGraph:
    """Build and validate a directed acyclic graph (dep -> task_id) from a WorkflowDef."""
    graph = nx.DiGraph()
    for task_id, spec in workflow.tasks.items():
        graph.add_node(task_id, spec=spec)

    for task_id, spec in workflow.tasks.items():
        for dep_id in spec.dependencies:
            if dep_id not in workflow.tasks:
                raise ValueError(
                    f"Task '{task_id}' depends on unknown task '{dep_id}' in workflow '{workflow.workflow_id}'."
                )
            graph.add_edge(dep_id, task_id)

    if not nx.is_directed_acyclic_graph(graph):
        raise ValueError(f"Workflow '{workflow.workflow_id}' contains a dependency cycle.")

    return graph


def _compute_layered_positions(
    graph: nx.DiGraph,
    workflow: WorkflowDef,
    *,
    x_spacing: float = 1.6,
    y_spacing: float = 1.3,
) -> dict[str, tuple[float, float]]:
    """Compute left-to-right layered node coordinates using topological generations."""
    order_index = {task_id: idx for idx, task_id in enumerate(workflow.tasks)}
    positions: dict[str, tuple[float, float]] = {}

    for layer_idx, generation in enumerate(nx.topological_generations(graph)):
        if layer_idx == 0:
            ordered = sorted(generation, key=lambda tid: order_index.get(tid, 0))
        else:
            def _sort_key(tid: str) -> tuple[float, int]:
                preds = [p for p in graph.predecessors(tid) if p in positions]
                avg_y = sum(positions[p][1] for p in preds) / len(preds) if preds else 0.0
                # Negative avg_y sorts top-to-bottom so branches stay aligned with predecessors.
                return (-avg_y, order_index.get(tid, 0))

            ordered = sorted(generation, key=_sort_key)

        count = len(ordered)
        x = layer_idx * x_spacing
        for idx, task_id in enumerate(ordered):
            y = ((count - 1) / 2.0 - idx) * y_spacing
            positions[task_id] = (x, y)

    return positions


def _format_node_label(spec: TaskSpec, status: TaskStatus) -> str:
    """Format node display label with task name and status badge."""
    return f"<b>{spec.name}</b><br>[{status.value.upper()}]"


def _format_hover_text(spec: TaskSpec, record: TaskRecord | None, status: TaskStatus) -> str:
    """Build rich HTML hover text for a task node."""
    assigned_worker = (
        record.assigned_worker_id
        if record is not None and record.assigned_worker_id
        else "Unassigned"
    )
    retry_count = record.retry_count if record is not None else 0
    duration_text = (
        f"{record.duration_sec:.3f} s"
        if record is not None and record.duration_sec is not None
        else f"N/A (est. {spec.base_duration_sec:.2f} s)"
    )
    error_text = record.error if record is not None and record.error else "None"

    lines = [
        f"<b>{spec.name}</b>",
        f"task_id: {spec.task_id}",
        f"operation: {spec.operation}",
        f"status: {status.value.upper()}",
        f"assigned_worker_id: {assigned_worker}",
        f"retry_count: {retry_count}",
        f"data_size_mb: {spec.data_size_mb:.1f} MB",
        f"duration_sec: {duration_text}",
        f"error: {error_text}",
    ]
    return "<br>".join(lines)


def build_dag_figure(
    workflow: WorkflowDef,
    task_records: dict[str, TaskRecord] | None = None,
    title: str | None = None,
) -> go.Figure:
    """Build an interactive Plotly DAG figure colored by current TaskStatus."""
    resolved_title = title if title is not None else f"{workflow.name} — Task DAG"

    if not workflow.tasks:
        fig = go.Figure()
        fig.update_layout(
            title=dict(text=resolved_title, x=0.5, xanchor="center"),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(visible=False, showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(visible=False, showgrid=False, zeroline=False, showticklabels=False),
            margin=dict(l=24, r=24, t=64, b=24),
            autosize=True,
            annotations=[
                dict(
                    text="No tasks defined in workflow.",
                    xref="paper",
                    yref="paper",
                    x=0.5,
                    y=0.5,
                    showarrow=False,
                    font=dict(size=14),
                )
            ],
        )
        return fig

    graph = _build_workflow_graph(workflow)
    positions = _compute_layered_positions(graph, workflow)

    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    edge_annotations: list[dict[str, Any]] = []

    for src_id, dst_id in graph.edges():
        x0, y0 = positions[src_id]
        x1, y1 = positions[dst_id]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
        edge_annotations.append(
            dict(
                x=x1,
                y=y1,
                ax=x0,
                ay=y0,
                xref="x",
                yref="y",
                axref="x",
                ayref="y",
                showarrow=True,
                arrowhead=2,
                arrowsize=1.1,
                arrowwidth=1.6,
                arrowcolor="rgba(148, 163, 184, 0.75)",
                standoff=23,
                startstandoff=23,
                text="",
            )
        )

    fig = go.Figure()

    if edge_x:
        fig.add_trace(
            go.Scatter(
                x=edge_x,
                y=edge_y,
                mode="lines",
                line=dict(width=2, color="rgba(148, 163, 184, 0.45)"),
                hoverinfo="skip",
                showlegend=False,
                name="Dependencies",
            )
        )

    grouped: dict[TaskStatus, dict[str, list[Any]]] = {
        status: {"x": [], "y": [], "text": [], "hovertext": []}
        for status in _STATUS_ORDER
    }

    for task_id, spec in workflow.tasks.items():
        record = task_records.get(task_id) if task_records is not None else None
        status = record.status if record is not None else TaskStatus.PENDING
        if status not in grouped:
            status = TaskStatus.PENDING
        x, y = positions[task_id]
        grouped[status]["x"].append(x)
        grouped[status]["y"].append(y)
        grouped[status]["text"].append(_format_node_label(spec, status))
        grouped[status]["hovertext"].append(_format_hover_text(spec, record, status))

    for status in _STATUS_ORDER:
        bucket = grouped[status]
        color = STATUS_COLORS[status]
        legend_name = status.value.capitalize()
        if bucket["x"]:
            fig.add_trace(
                go.Scatter(
                    x=bucket["x"],
                    y=bucket["y"],
                    mode="markers+text",
                    name=legend_name,
                    legendgroup=status.value,
                    showlegend=True,
                    marker=dict(
                        size=40,
                        color=color,
                        line=dict(width=2, color="rgba(255, 255, 255, 0.85)"),
                    ),
                    text=bucket["text"],
                    textposition="bottom center",
                    textfont=dict(size=11),
                    hoverinfo="text",
                    hovertext=bucket["hovertext"],
                )
            )
        else:
            fig.add_trace(
                go.Scatter(
                    x=[None],
                    y=[None],
                    mode="markers",
                    name=legend_name,
                    legendgroup=status.value,
                    showlegend=True,
                    marker=dict(
                        size=14,
                        color=color,
                        line=dict(width=1.5, color="rgba(255, 255, 255, 0.85)"),
                    ),
                    hoverinfo="skip",
                )
            )

    xs = [pos[0] for pos in positions.values()]
    ys = [pos[1] for pos in positions.values()]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    fig.update_layout(
        title=dict(text=resolved_title, x=0.5, xanchor="center", y=0.97, yanchor="top"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hovermode="closest",
        autosize=True,
        margin=dict(l=24, r=24, t=56, b=56),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.06,
            xanchor="center",
            x=0.5,
            itemsizing="constant",
        ),
        xaxis=dict(
            visible=False,
            showgrid=False,
            zeroline=False,
            showticklabels=False,
            range=[min_x - 0.8, max_x + 0.8],
        ),
        yaxis=dict(
            visible=False,
            showgrid=False,
            zeroline=False,
            showticklabels=False,
            range=[min_y - 0.9, max_y + 0.65],
        ),
        annotations=edge_annotations,
    )

    return fig
