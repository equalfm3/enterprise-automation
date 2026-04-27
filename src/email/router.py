"""Email routing logic based on classification results.

Routes classified emails to appropriate departments, queues, or
handlers based on intent, priority, and business rules. Supports
rule-based routing, priority escalation, and SLA tracking.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from src.email.classifier import ClassificationResult, EmailIntent, EmailMessage


class Priority(Enum):
    """Email priority levels."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class Department:
    """A department that can receive routed emails.

    Attributes:
        name: Department name.
        queue_id: Routing queue identifier.
        handles: Set of intents this department handles.
        sla_hours: SLA response time in hours.
        escalation_contact: Contact for escalations.
    """

    name: str
    queue_id: str
    handles: set[EmailIntent] = field(default_factory=set)
    sla_hours: float = 24.0
    escalation_contact: str = ""


@dataclass
class RoutingDecision:
    """Result of the routing decision.

    Attributes:
        department: Target department.
        priority: Assigned priority.
        queue_id: Target queue identifier.
        sla_hours: SLA for this routing.
        reason: Explanation for the routing decision.
        tags: Classification tags for tracking.
        auto_response: Suggested auto-response template.
    """

    department: str
    priority: Priority
    queue_id: str
    sla_hours: float = 24.0
    reason: str = ""
    tags: list[str] = field(default_factory=list)
    auto_response: str = ""


@dataclass
class RoutingRule:
    """A rule for routing emails.

    Attributes:
        name: Rule name.
        intent: Intent to match.
        department: Target department name.
        priority: Priority to assign.
        condition: Optional additional condition.
        auto_response_template: Template for auto-response.
    """

    name: str
    intent: EmailIntent
    department: str
    priority: Priority = Priority.MEDIUM
    condition: str = ""
    auto_response_template: str = ""


DEFAULT_DEPARTMENTS: list[Department] = [
    Department("Finance", "finance-queue",
               {EmailIntent.BILLING_INQUIRY}, sla_hours=24),
    Department("Engineering", "eng-queue",
               {EmailIntent.SUPPORT_REQUEST, EmailIntent.URGENT_INCIDENT}, sla_hours=4),
    Department("Sales", "sales-queue",
               {EmailIntent.SALES_LEAD}, sla_hours=8),
    Department("Customer Success", "cs-queue",
               {EmailIntent.COMPLAINT}, sla_hours=4),
    Department("Business Development", "bd-queue",
               {EmailIntent.PARTNERSHIP}, sla_hours=48),
    Department("General", "general-queue",
               {EmailIntent.GENERAL_INQUIRY}, sla_hours=48),
]

AUTO_RESPONSES: dict[EmailIntent, str] = {
    EmailIntent.BILLING_INQUIRY: (
        "Thank you for your billing inquiry. Our finance team will review "
        "your request within 24 hours. Reference: {ticket_id}"
    ),
    EmailIntent.SUPPORT_REQUEST: (
        "We've received your support request and a team member will "
        "respond within 4 hours. Reference: {ticket_id}"
    ),
    EmailIntent.URGENT_INCIDENT: (
        "URGENT: Your incident report has been escalated to our on-call "
        "engineering team. Expected response within 1 hour. Reference: {ticket_id}"
    ),
    EmailIntent.SALES_LEAD: (
        "Thank you for your interest! A sales representative will "
        "reach out within 1 business day. Reference: {ticket_id}"
    ),
    EmailIntent.COMPLAINT: (
        "We're sorry to hear about your experience. A customer success "
        "manager will contact you within 4 hours. Reference: {ticket_id}"
    ),
}


class EmailRouter:
    """Routes classified emails to departments based on business rules.

    Uses a department registry and intent-based routing with priority
    escalation for urgent cases and SLA tracking.
    """

    def __init__(self, departments: list[Department] | None = None) -> None:
        self._departments = {d.name: d for d in (departments or DEFAULT_DEPARTMENTS)}
        self._ticket_counter = 0
        self._routing_log: list[dict[str, Any]] = []

    def route(
        self,
        email: EmailMessage,
        classification: ClassificationResult,
    ) -> RoutingDecision:
        """Route a classified email to the appropriate department.

        Args:
            email: The email message.
            classification: Classification result.

        Returns:
            RoutingDecision with department, priority, and SLA.
        """
        self._ticket_counter += 1
        ticket_id = f"TKT-{self._ticket_counter:06d}"

        intent = classification.primary_intent
        department = self._find_department(intent)
        priority = self._determine_priority(intent, classification.confidence, email)

        if priority == Priority.CRITICAL:
            sla_hours = min(department.sla_hours, 1.0)
        elif priority == Priority.HIGH:
            sla_hours = min(department.sla_hours, 4.0)
        else:
            sla_hours = department.sla_hours

        auto_response = AUTO_RESPONSES.get(intent, "").format(ticket_id=ticket_id)

        decision = RoutingDecision(
            department=department.name,
            priority=priority,
            queue_id=department.queue_id,
            sla_hours=sla_hours,
            reason=f"Intent '{intent.value}' matched to {department.name}",
            tags=[intent.value, priority.value, ticket_id],
            auto_response=auto_response,
        )

        self._routing_log.append({
            "ticket_id": ticket_id,
            "timestamp": time.time(),
            "sender": email.sender,
            "subject": email.subject[:50],
            "intent": intent.value,
            "department": department.name,
            "priority": priority.value,
        })

        return decision

    def _find_department(self, intent: EmailIntent) -> Department:
        """Find the department that handles a given intent.

        Args:
            intent: Email intent.

        Returns:
            Matching department, or General as fallback.
        """
        for dept in self._departments.values():
            if intent in dept.handles:
                return dept
        return self._departments.get("General", Department("General", "general-queue"))

    @staticmethod
    def _determine_priority(
        intent: EmailIntent,
        confidence: float,
        email: EmailMessage,
    ) -> Priority:
        """Determine email priority based on intent and signals.

        Args:
            intent: Classified intent.
            confidence: Classification confidence.
            email: Original email.

        Returns:
            Assigned Priority level.
        """
        if intent == EmailIntent.URGENT_INCIDENT:
            return Priority.CRITICAL

        if intent == EmailIntent.COMPLAINT:
            return Priority.HIGH

        text = email.full_text.lower()
        urgent_signals = ["urgent", "asap", "immediately", "critical", "emergency"]
        if any(signal in text for signal in urgent_signals):
            return Priority.HIGH

        if confidence > 0.8:
            return Priority.MEDIUM

        return Priority.LOW

    @property
    def routing_log(self) -> list[dict[str, Any]]:
        """Return the routing log."""
        return list(self._routing_log)

    def get_queue_stats(self) -> dict[str, int]:
        """Get count of emails routed to each department.

        Returns:
            Dictionary of department name to email count.
        """
        stats: dict[str, int] = {}
        for entry in self._routing_log:
            dept = entry["department"]
            stats[dept] = stats.get(dept, 0) + 1
        return stats


if __name__ == "__main__":
    from src.email.classifier import EmailClassifier

    print("=== Email Router Demo ===\n")

    classifier = EmailClassifier()
    router = EmailRouter()

    emails = [
        EmailMessage("Invoice overdue", "Please process payment for $5,000.", "vendor@acme.com"),
        EmailMessage("URGENT: Production outage", "Main API is down, critical incident.", "ops@client.com"),
        EmailMessage("Enterprise plan inquiry", "We'd like a demo for 500 users.", "cto@prospect.com"),
        EmailMessage("Terrible experience", "Extremely disappointed, want to escalate.", "angry@customer.com"),
    ]

    for email in emails:
        cls_result = classifier.classify(email)
        decision = router.route(email, cls_result)
        print(f"{email.subject}")
        print(f"  → {decision.department} [{decision.priority.value}] SLA: {decision.sla_hours}h\n")

    print("Queue stats:", router.get_queue_stats())
