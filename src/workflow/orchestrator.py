"""Workflow orchestration engine for multi-step business processes.

Executes directed acyclic graphs of workflow steps with support for
conditional branching, parallel execution, approval gates, error
handling, and execution tracing. Manages workflow lifecycle from
definition through completion.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from src.workflow.approvals import ApprovalDecision, ApprovalGate, ApprovalPolicy
from src.workflow.steps import (
    FunctionStep,
    Step,
    StepConfig,
    StepResult,
    StepStatus,
)


class WorkflowStatus(Enum):
    """Lifecycle states for a workflow."""

    CREATED = "created"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class WorkflowEvent:
    """An event in the workflow execution trace.

    Attributes:
        timestamp: When the event occurred.
        event_type: Type of event.
        step_name: Related step name.
        data: Event-specific data.
    """

    timestamp: float
    event_type: str
    step_name: str = ""
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class WorkflowDefinition:
    """Definition of a workflow as an ordered list of steps.

    Attributes:
        name: Workflow name.
        description: What this workflow does.
        steps: Ordered list of steps to execute.
    """

    name: str
    description: str = ""
    steps: list[Step] = field(default_factory=list)

    def add_step(self, step: Step) -> None:
        """Add a step to the workflow.

        Args:
            step: Step to add.
        """
        self.steps.append(step)


@dataclass
class WorkflowRun:
    """State of a single workflow execution.

    Attributes:
        run_id: Unique run identifier.
        definition: Workflow definition being executed.
        status: Current workflow status.
        context: Accumulated workflow context.
        step_results: Results keyed by step name.
        events: Execution trace events.
        started_at: Execution start time.
        completed_at: Execution end time.
    """

    run_id: str
    definition: WorkflowDefinition
    status: WorkflowStatus = WorkflowStatus.CREATED
    context: dict[str, Any] = field(default_factory=dict)
    step_results: dict[str, StepResult] = field(default_factory=dict)
    events: list[WorkflowEvent] = field(default_factory=list)
    started_at: float = 0.0
    completed_at: float = 0.0

    @property
    def duration_ms(self) -> float:
        """Total workflow duration in milliseconds."""
        if self.completed_at and self.started_at:
            return (self.completed_at - self.started_at) * 1000
        return 0.0

    def summary(self) -> dict[str, Any]:
        """Generate a workflow execution summary.

        Returns:
            Dictionary with run metadata and step outcomes.
        """
        return {
            "run_id": self.run_id,
            "workflow": self.definition.name,
            "status": self.status.value,
            "duration_ms": self.duration_ms,
            "steps": {
                name: {"status": r.status.value, "duration_ms": r.duration_ms}
                for name, r in self.step_results.items()
            },
        }


class WorkflowOrchestrator:
    """Executes workflow definitions with approval gates and tracing.

    Manages the lifecycle of workflow runs, executing steps in order,
    handling approval gates, and collecting execution traces.
    """

    def __init__(self, approval_gate: ApprovalGate | None = None) -> None:
        self._gate = approval_gate or ApprovalGate()
        self._runs: dict[str, WorkflowRun] = {}
        self._counter = 0

    def execute(
        self,
        definition: WorkflowDefinition,
        initial_context: dict[str, Any] | None = None,
    ) -> WorkflowRun:
        """Execute a workflow definition.

        Args:
            definition: Workflow to execute.
            initial_context: Starting context variables.

        Returns:
            WorkflowRun with results and trace.
        """
        self._counter += 1
        run = WorkflowRun(
            run_id=f"run-{self._counter:04d}",
            definition=definition,
            context=dict(initial_context or {}),
        )
        self._runs[run.run_id] = run

        run.status = WorkflowStatus.RUNNING
        run.started_at = time.time()
        self._record(run, "workflow_started", data={"name": definition.name})

        for step in definition.steps:
            if not step.should_run(run.context):
                self._record(run, "step_skipped", step.config.name)
                run.step_results[step.config.name] = StepResult(status=StepStatus.SKIPPED)
                continue

            if step.config.requires_approval:
                approval_ok = self._handle_approval(run, step)
                if not approval_ok:
                    run.status = WorkflowStatus.PAUSED
                    self._record(run, "workflow_paused", step.config.name,
                                 {"reason": "approval_rejected"})
                    run.completed_at = time.time()
                    return run

            self._record(run, "step_started", step.config.name)
            result = step.run_with_retry(run.context)
            run.step_results[step.config.name] = result

            if result.status == StepStatus.COMPLETED:
                self._record(run, "step_completed", step.config.name,
                             {"duration_ms": result.duration_ms})
                if isinstance(result.output, dict):
                    run.context.update(result.output)
            else:
                self._record(run, "step_failed", step.config.name,
                             {"error": result.error})
                run.status = WorkflowStatus.FAILED
                run.completed_at = time.time()
                return run

        run.status = WorkflowStatus.COMPLETED
        run.completed_at = time.time()
        self._record(run, "workflow_completed",
                     data={"duration_ms": run.duration_ms})
        return run

    def _handle_approval(self, run: WorkflowRun, step: Step) -> bool:
        """Handle an approval gate for a step.

        In demo mode, auto-approves. In production, this would
        pause and wait for human input.

        Args:
            run: Current workflow run.
            step: Step requiring approval.

        Returns:
            True if approved, False if rejected.
        """
        request = self._gate.create_request(
            step_name=step.config.name,
            description=f"Approve step: {step.config.description}",
            approvers=["auto-approver"],
            context={"run_id": run.run_id, "step": step.config.name},
            policy=ApprovalPolicy.SINGLE,
        )
        self._record(run, "approval_requested", step.config.name,
                     {"request_id": request.request_id})

        from src.workflow.approvals import ApprovalResponse
        self._gate.submit_response(ApprovalResponse(
            request_id=request.request_id,
            approver_id="auto-approver",
            decision=ApprovalDecision.APPROVED,
            reason="Auto-approved in demo mode",
        ))

        state = self._gate.get_state(request.request_id)
        approved = state is not None and state.final_decision == ApprovalDecision.APPROVED
        self._record(run, "approval_resolved", step.config.name,
                     {"approved": approved})
        return approved

    def _record(
        self, run: WorkflowRun, event_type: str,
        step_name: str = "", data: dict[str, Any] | None = None,
    ) -> None:
        """Record a workflow event.

        Args:
            run: Current workflow run.
            event_type: Type of event.
            step_name: Related step name.
            data: Event data.
        """
        run.events.append(WorkflowEvent(
            timestamp=time.time(),
            event_type=event_type,
            step_name=step_name,
            data=data or {},
        ))

    def get_run(self, run_id: str) -> WorkflowRun | None:
        """Retrieve a workflow run by ID.

        Args:
            run_id: Run identifier.

        Returns:
            WorkflowRun or None.
        """
        return self._runs.get(run_id)


if __name__ == "__main__":
    import json

    print("=== Workflow Orchestrator Demo ===\n")

    workflow = WorkflowDefinition(name="invoice_processing", description="Process an invoice")
    workflow.add_step(FunctionStep(
        StepConfig(name="validate", description="Validate invoice"),
        lambda ctx: {"valid": True, "vendor": ctx.get("vendor", "Unknown")},
    ))
    workflow.add_step(FunctionStep(
        StepConfig(name="approve", description="Approve payment", requires_approval=True),
        lambda ctx: {"approved": True},
    ))
    workflow.add_step(FunctionStep(
        StepConfig(name="pay", description="Execute payment"),
        lambda ctx: {"payment_id": "PAY-001", "status": "processed"},
    ))

    orchestrator = WorkflowOrchestrator()
    run = orchestrator.execute(workflow, {"vendor": "Acme Corp", "amount": 1250.00})

    print(f"Status: {run.status.value}, Duration: {run.duration_ms:.1f}ms")
    for name, result in run.step_results.items():
        print(f"  {name}: {result.status.value}")
    print(f"Events: {len(run.events)}")
    print(f"Context: {json.dumps(run.context, indent=2)}")
