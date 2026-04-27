"""Human-in-the-loop approval gates for workflow orchestration.

Implements approval mechanisms that pause workflow execution at
critical decision points, collect human decisions (approve/reject),
and enforce approval policies (single approver, quorum, escalation).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ApprovalDecision(Enum):
    """Possible approval decisions."""

    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    ESCALATED = "escalated"
    TIMED_OUT = "timed_out"


class ApprovalPolicy(Enum):
    """Approval policy types."""

    SINGLE = "single"
    QUORUM = "quorum"
    UNANIMOUS = "unanimous"


@dataclass
class ApprovalRequest:
    """A request for human approval.

    Attributes:
        request_id: Unique identifier.
        step_name: Workflow step requesting approval.
        description: What needs to be approved.
        context: Relevant data for the decision.
        approvers: List of authorized approver IDs.
        policy: Approval policy to apply.
        timeout_seconds: Time before auto-escalation.
        created_at: Request creation timestamp.
    """

    request_id: str
    step_name: str
    description: str
    context: dict[str, Any] = field(default_factory=dict)
    approvers: list[str] = field(default_factory=list)
    policy: ApprovalPolicy = ApprovalPolicy.SINGLE
    timeout_seconds: float = 3600.0
    created_at: float = field(default_factory=time.time)


@dataclass
class ApprovalResponse:
    """A response to an approval request.

    Attributes:
        request_id: ID of the request being responded to.
        approver_id: Who made the decision.
        decision: The approval decision.
        reason: Explanation for the decision.
        timestamp: When the decision was made.
    """

    request_id: str
    approver_id: str
    decision: ApprovalDecision
    reason: str = ""
    timestamp: float = field(default_factory=time.time)


@dataclass
class ApprovalState:
    """Current state of an approval request.

    Attributes:
        request: The original request.
        responses: Collected responses.
        final_decision: Resolved decision (None if still pending).
    """

    request: ApprovalRequest
    responses: list[ApprovalResponse] = field(default_factory=list)
    final_decision: ApprovalDecision | None = None

    @property
    def is_resolved(self) -> bool:
        """Whether a final decision has been reached."""
        return self.final_decision is not None

    @property
    def approval_count(self) -> int:
        """Number of approvals received."""
        return sum(1 for r in self.responses if r.decision == ApprovalDecision.APPROVED)

    @property
    def rejection_count(self) -> int:
        """Number of rejections received."""
        return sum(1 for r in self.responses if r.decision == ApprovalDecision.REJECTED)


class ApprovalGate:
    """Manages approval requests and policy resolution.

    Tracks pending approvals, collects responses, and resolves
    decisions based on the configured policy (single, quorum,
    or unanimous).
    """

    def __init__(self, quorum_fraction: float = 0.5) -> None:
        self._states: dict[str, ApprovalState] = {}
        self._counter = 0
        self.quorum_fraction = quorum_fraction

    def create_request(
        self,
        step_name: str,
        description: str,
        approvers: list[str],
        context: dict[str, Any] | None = None,
        policy: ApprovalPolicy = ApprovalPolicy.SINGLE,
        timeout_seconds: float = 3600.0,
    ) -> ApprovalRequest:
        """Create a new approval request.

        Args:
            step_name: Name of the requesting workflow step.
            description: What needs approval.
            approvers: Authorized approver IDs.
            context: Decision context data.
            policy: Approval policy.
            timeout_seconds: Timeout before escalation.

        Returns:
            The created ApprovalRequest.
        """
        self._counter += 1
        request = ApprovalRequest(
            request_id=f"approval-{self._counter:04d}",
            step_name=step_name,
            description=description,
            context=context or {},
            approvers=approvers,
            policy=policy,
            timeout_seconds=timeout_seconds,
        )
        self._states[request.request_id] = ApprovalState(request=request)
        return request

    def submit_response(self, response: ApprovalResponse) -> ApprovalState:
        """Submit an approval response and check for resolution.

        Args:
            response: The approver's response.

        Returns:
            Updated ApprovalState.

        Raises:
            KeyError: If the request ID is not found.
            ValueError: If the approver is not authorized.
        """
        state = self._states.get(response.request_id)
        if not state:
            raise KeyError(f"Unknown request: {response.request_id}")

        if response.approver_id not in state.request.approvers:
            raise ValueError(f"Unauthorized approver: {response.approver_id}")

        if state.is_resolved:
            return state

        state.responses.append(response)
        self._try_resolve(state)
        return state

    def _try_resolve(self, state: ApprovalState) -> None:
        """Try to resolve an approval based on its policy.

        Args:
            state: Current approval state.
        """
        request = state.request
        total = len(request.approvers)

        if request.policy == ApprovalPolicy.SINGLE:
            if state.approval_count >= 1:
                state.final_decision = ApprovalDecision.APPROVED
            elif state.rejection_count >= 1:
                state.final_decision = ApprovalDecision.REJECTED

        elif request.policy == ApprovalPolicy.QUORUM:
            needed = max(1, int(total * self.quorum_fraction))
            if state.approval_count >= needed:
                state.final_decision = ApprovalDecision.APPROVED
            elif state.rejection_count > total - needed:
                state.final_decision = ApprovalDecision.REJECTED

        elif request.policy == ApprovalPolicy.UNANIMOUS:
            if state.approval_count == total:
                state.final_decision = ApprovalDecision.APPROVED
            elif state.rejection_count >= 1:
                state.final_decision = ApprovalDecision.REJECTED

    def check_timeouts(self) -> list[ApprovalState]:
        """Check for timed-out approval requests.

        Returns:
            List of states that have timed out.
        """
        now = time.time()
        timed_out: list[ApprovalState] = []
        for state in self._states.values():
            if not state.is_resolved:
                elapsed = now - state.request.created_at
                if elapsed > state.request.timeout_seconds:
                    state.final_decision = ApprovalDecision.TIMED_OUT
                    timed_out.append(state)
        return timed_out

    def get_pending(self) -> list[ApprovalState]:
        """Get all pending approval requests.

        Returns:
            List of unresolved approval states.
        """
        return [s for s in self._states.values() if not s.is_resolved]

    def get_state(self, request_id: str) -> ApprovalState | None:
        """Get the state of a specific request.

        Args:
            request_id: Request identifier.

        Returns:
            ApprovalState or None if not found.
        """
        return self._states.get(request_id)


if __name__ == "__main__":
    print("=== Approval Gate Demo ===\n")

    gate = ApprovalGate(quorum_fraction=0.5)

    req1 = gate.create_request(
        step_name="deploy_production",
        description="Deploy v2.1 to production",
        approvers=["manager-1", "lead-1"],
        context={"version": "2.1", "environment": "production"},
        policy=ApprovalPolicy.SINGLE,
    )
    print(f"Created: {req1.request_id} (policy={req1.policy.value})")

    state = gate.submit_response(ApprovalResponse(
        request_id=req1.request_id,
        approver_id="manager-1",
        decision=ApprovalDecision.APPROVED,
        reason="Looks good, tests pass",
    ))
    print(f"After manager approval: {state.final_decision}")

    req2 = gate.create_request(
        step_name="budget_increase",
        description="Increase Q2 budget by 20%",
        approvers=["cfo", "vp-eng", "director"],
        policy=ApprovalPolicy.QUORUM,
    )
    print(f"\nCreated: {req2.request_id} (policy={req2.policy.value})")

    gate.submit_response(ApprovalResponse(
        request_id=req2.request_id, approver_id="cfo",
        decision=ApprovalDecision.APPROVED, reason="Within limits",
    ))
    state2 = gate.get_state(req2.request_id)
    print(f"After 1 approval: {state2.final_decision if state2 else 'N/A'}")

    gate.submit_response(ApprovalResponse(
        request_id=req2.request_id, approver_id="vp-eng",
        decision=ApprovalDecision.APPROVED, reason="Agreed",
    ))
    state2 = gate.get_state(req2.request_id)
    print(f"After 2 approvals (quorum): {state2.final_decision if state2 else 'N/A'}")

    print(f"\nPending requests: {len(gate.get_pending())}")
