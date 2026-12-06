"""DAG validation, topological ordering, readiness evaluation, and failure propagation."""

from __future__ import annotations

from typing import Any

import networkx as nx

from forgeflow.models import TaskRecord, TaskStatus, WorkflowDef


class WorkflowValidationError(ValueError):
    """Raised when a workflow definition violates DAG structural requirements."""


class DependencyManager:
    """Pure DAG validation and dependency readiness/failure propagation logic."""

    def validate_workflow(self, workflow: WorkflowDef) -> nx.DiGraph:
        """Validate a WorkflowDef as a non-empty DAG and return its DiGraph (parent -> child)."""
        if workflow is None:
            raise WorkflowValidationError("Workflow definition must not be None.")

        if not workflow.tasks:
            raise WorkflowValidationError(
                f"Workflow '{workflow.workflow_id}' is empty: at least one task is required."
            )

        graph = nx.DiGraph()

        for key, spec in workflow.tasks.items():
            if not isinstance(key, str) or not key.strip():
                raise WorkflowValidationError(
                    f"Workflow '{workflow.workflow_id}' contains an invalid or blank task_id key: {key!r}."
                )
            if not isinstance(spec.task_id, str) or not spec.task_id.strip():
                raise WorkflowValidationError(
                    f"Task '{key}' has an invalid or blank TaskSpec.task_id: {spec.task_id!r}."
                )
            if key != spec.task_id:
                raise WorkflowValidationError(
                    f"Workflow '{workflow.workflow_id}' has mismatched task key '{key}' "
                    f"and TaskSpec.task_id '{spec.task_id}'."
                )
            graph.add_node(key, spec=spec)

        for task_id, spec in workflow.tasks.items():
            for dep_id in spec.dependencies:
                if not isinstance(dep_id, str) or not dep_id.strip():
                    raise WorkflowValidationError(
                        f"Task '{task_id}' has an invalid or blank dependency ID: {dep_id!r}."
                    )
                if dep_id == task_id:
                    raise WorkflowValidationError(
                        f"Task '{task_id}' cannot depend on itself (self-dependency)."
                    )
                if dep_id not in workflow.tasks:
                    raise WorkflowValidationError(
                        f"Task '{task_id}' depends on unknown task '{dep_id}'."
                    )
                graph.add_edge(dep_id, task_id)

        if not nx.is_directed_acyclic_graph(graph):
            cycle_edges = nx.find_cycle(graph, orientation="original")
            cycle_path = " -> ".join([edge[0] for edge in cycle_edges] + [cycle_edges[-1][1]])
            raise WorkflowValidationError(
                f"Workflow '{workflow.workflow_id}' contains a dependency cycle: {cycle_path}."
            )

        return graph

    def get_topological_order(self, workflow: WorkflowDef) -> list[str]:
        """Validate the workflow DAG and return task IDs in topological order."""
        graph = self.validate_workflow(workflow)
        return list(nx.topological_sort(graph))

    def find_ready_task_ids(
        self,
        workflow: WorkflowDef,
        task_records: dict[str, TaskRecord],
    ) -> list[str]:
        """Return PENDING task IDs whose dependencies are all COMPLETED, in topological order."""
        topo_order = self.get_topological_order(workflow)
        ready_ids: list[str] = []

        for task_id in topo_order:
            record = task_records.get(task_id)
            if record is None or record.status != TaskStatus.PENDING:
                continue

            spec = workflow.tasks[task_id]
            if all(
                (dep_record := task_records.get(dep_id)) is not None
                and dep_record.status == TaskStatus.COMPLETED
                for dep_id in spec.dependencies
            ):
                ready_ids.append(task_id)

        return ready_ids

    def release_ready_tasks(self, workflow: WorkflowDef, state_manager: Any) -> list[str]:
        """Transition all newly ready PENDING tasks to READY via state_manager."""
        task_records = self._get_task_records(workflow, state_manager)
        ready_ids = self.find_ready_task_ids(workflow, task_records)

        released_ids: list[str] = []
        for task_id in ready_ids:
            result = state_manager.mark_task_ready(task_id)
            if result is not False:
                released_ids.append(task_id)

        return released_ids

    def propagate_upstream_failures(
        self,
        workflow: WorkflowDef,
        state_manager: Any,
    ) -> list[str]:
        """Mark PENDING tasks blocked by FAILED dependencies as permanently FAILED in topological order."""
        topo_order = self.get_topological_order(workflow)
        task_records = self._get_task_records(workflow, state_manager)
        statuses: dict[str, TaskStatus] = {
            task_id: record.status for task_id, record in task_records.items()
        }

        newly_failed: list[str] = []
        for task_id in topo_order:
            if statuses.get(task_id) != TaskStatus.PENDING:
                continue

            spec = workflow.tasks[task_id]
            failed_dep = next(
                (dep_id for dep_id in spec.dependencies if statuses.get(dep_id) == TaskStatus.FAILED),
                None,
            )
            if failed_dep is None:
                continue

            reason = f"Blocked by failed dependency '{failed_dep}'"
            state_manager.mark_task_permanently_failed(task_id, reason)
            statuses[task_id] = TaskStatus.FAILED
            newly_failed.append(task_id)

        return newly_failed

    @staticmethod
    def _get_task_records(workflow: WorkflowDef, state_manager: Any) -> dict[str, TaskRecord]:
        """Extract a task_id -> TaskRecord mapping from state_manager."""
        if hasattr(state_manager, "get_all_tasks"):
            tasks = state_manager.get_all_tasks()
            if isinstance(tasks, dict):
                return tasks
            return {record.spec.task_id: record for record in tasks}

        records: dict[str, TaskRecord] = {}
        for task_id in workflow.tasks:
            record = state_manager.get_task(task_id)
            if record is not None:
                records[task_id] = record
        return records
