"""Email intent classification using keyword scoring and LLM.

Classifies incoming emails into business intents (billing inquiry,
support request, sales lead, etc.) using a two-stage approach:
fast keyword-based scoring for common patterns, with LLM fallback
for ambiguous cases. Supports confidence thresholds and multi-label
classification.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from src.utils.llm_client import LLMClient, LLMConfig, LLMProvider


class EmailIntent(Enum):
    """Business email intent categories."""

    BILLING_INQUIRY = "billing_inquiry"
    SUPPORT_REQUEST = "support_request"
    SALES_LEAD = "sales_lead"
    COMPLAINT = "complaint"
    PARTNERSHIP = "partnership"
    GENERAL_INQUIRY = "general_inquiry"
    SPAM = "spam"
    URGENT_INCIDENT = "urgent_incident"


@dataclass
class EmailMessage:
    """An incoming email message.

    Attributes:
        subject: Email subject line.
        body: Email body text.
        sender: Sender email address.
        recipients: Recipient addresses.
        metadata: Additional headers or metadata.
    """

    subject: str
    body: str
    sender: str = ""
    recipients: list[str] = field(default_factory=list)
    metadata: dict[str, str] = field(default_factory=dict)

    @property
    def full_text(self) -> str:
        """Combined subject and body for classification."""
        return f"{self.subject}\n{self.body}"


@dataclass
class ClassificationResult:
    """Result of email classification.

    Attributes:
        primary_intent: Most likely intent.
        confidence: Confidence score (0-1).
        all_scores: Scores for all intents.
        method: Classification method used ('keyword' or 'llm').
        features: Features that contributed to the classification.
    """

    primary_intent: EmailIntent
    confidence: float
    all_scores: dict[str, float] = field(default_factory=dict)
    method: str = "keyword"
    features: list[str] = field(default_factory=list)


INTENT_KEYWORDS: dict[EmailIntent, list[tuple[str, float]]] = {
    EmailIntent.BILLING_INQUIRY: [
        ("invoice", 2.0), ("billing", 2.0), ("payment", 1.5),
        ("charge", 1.5), ("refund", 2.0), ("receipt", 1.0),
        ("subscription", 1.0), ("pricing", 1.5),
    ],
    EmailIntent.SUPPORT_REQUEST: [
        ("help", 1.5), ("issue", 1.5), ("problem", 1.5),
        ("error", 2.0), ("bug", 2.0), ("not working", 2.5),
        ("broken", 2.0), ("fix", 1.5), ("troubleshoot", 2.0),
    ],
    EmailIntent.SALES_LEAD: [
        ("interested", 1.5), ("demo", 2.0), ("pricing", 1.5),
        ("trial", 2.0), ("purchase", 2.0), ("quote", 2.0),
        ("proposal", 1.5), ("enterprise plan", 2.5),
    ],
    EmailIntent.COMPLAINT: [
        ("disappointed", 2.0), ("unacceptable", 2.5), ("terrible", 2.0),
        ("worst", 2.0), ("frustrated", 2.0), ("complaint", 3.0),
        ("escalate", 2.0), ("manager", 1.0),
    ],
    EmailIntent.PARTNERSHIP: [
        ("partnership", 3.0), ("collaborate", 2.0), ("integration", 1.5),
        ("joint venture", 2.5), ("strategic", 1.5), ("alliance", 2.0),
    ],
    EmailIntent.URGENT_INCIDENT: [
        ("urgent", 2.5), ("critical", 2.5), ("down", 2.0),
        ("outage", 3.0), ("emergency", 3.0), ("production", 1.5),
        ("incident", 2.5), ("asap", 2.0),
    ],
    EmailIntent.SPAM: [
        ("unsubscribe", 1.5), ("click here", 2.0), ("limited time", 2.0),
        ("act now", 2.0), ("free", 1.0), ("winner", 2.0),
        ("congratulations", 1.5),
    ],
}


class EmailClassifier:
    """Two-stage email intent classifier.

    Stage 1: Fast keyword scoring with weighted pattern matching.
    Stage 2: LLM-based classification for low-confidence cases.
    """

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        confidence_threshold: float = 0.4,
    ) -> None:
        self.llm = llm_client or LLMClient(LLMConfig(provider=LLMProvider.MOCK))
        self.confidence_threshold = confidence_threshold

    def classify(self, email: EmailMessage) -> ClassificationResult:
        """Classify an email message.

        Args:
            email: Email to classify.

        Returns:
            ClassificationResult with intent and confidence.
        """
        keyword_result = self._keyword_classify(email)

        if keyword_result.confidence >= self.confidence_threshold:
            return keyword_result

        return self._llm_classify(email, keyword_result)

    def _keyword_classify(self, email: EmailMessage) -> ClassificationResult:
        """Classify using keyword scoring.

        Args:
            email: Email to classify.

        Returns:
            ClassificationResult from keyword matching.
        """
        text = email.full_text.lower()
        scores: dict[str, float] = {}
        features: list[str] = []

        for intent, keywords in INTENT_KEYWORDS.items():
            score = 0.0
            for keyword, weight in keywords:
                if keyword.lower() in text:
                    score += weight
                    features.append(f"{intent.value}:{keyword}")
            scores[intent.value] = score

        total = sum(scores.values())
        if total == 0:
            return ClassificationResult(
                primary_intent=EmailIntent.GENERAL_INQUIRY,
                confidence=0.1,
                all_scores=scores,
                method="keyword",
                features=features,
            )

        normalized = {k: v / total for k, v in scores.items()}
        best_intent = max(normalized, key=normalized.get)  # type: ignore[arg-type]
        confidence = normalized[best_intent]

        return ClassificationResult(
            primary_intent=EmailIntent(best_intent),
            confidence=confidence,
            all_scores=normalized,
            method="keyword",
            features=features,
        )

    def _llm_classify(
        self, email: EmailMessage, fallback: ClassificationResult,
    ) -> ClassificationResult:
        """Classify using LLM for ambiguous cases.

        Args:
            email: Email to classify.
            fallback: Keyword-based result to fall back to.

        Returns:
            ClassificationResult from LLM or fallback.
        """
        intents = ", ".join(i.value for i in EmailIntent)
        prompt = (
            f"Classify this email into one of these intents: {intents}\n\n"
            f"Subject: {email.subject}\n"
            f"Body: {email.body[:500]}\n\n"
            f"Return JSON: {{\"intent\": \"...\", \"confidence\": 0.0-1.0}}"
        )

        try:
            data = self.llm.generate_json(prompt)
            intent_str = data.get("intent", "general_inquiry")
            try:
                intent = EmailIntent(intent_str)
            except ValueError:
                return fallback
            return ClassificationResult(
                primary_intent=intent,
                confidence=float(data.get("confidence", 0.5)),
                all_scores=fallback.all_scores,
                method="llm",
                features=fallback.features,
            )
        except (ValueError, RuntimeError):
            return fallback

    def classify_batch(self, emails: list[EmailMessage]) -> list[ClassificationResult]:
        """Classify a batch of emails.

        Args:
            emails: List of emails to classify.

        Returns:
            List of classification results.
        """
        return [self.classify(email) for email in emails]


if __name__ == "__main__":
    print("=== Email Classifier Demo ===\n")

    classifier = EmailClassifier()

    emails = [
        EmailMessage(
            subject="Invoice #1234 - Payment overdue",
            body="Please process the attached invoice. Payment was due last week.",
            sender="vendor@acme.com",
        ),
        EmailMessage(
            subject="URGENT: Production server down",
            body="Our main production server is experiencing an outage. Need help ASAP.",
            sender="ops@client.com",
        ),
        EmailMessage(
            subject="Interested in enterprise plan",
            body="We'd like to schedule a demo and get a quote for 500 seats.",
            sender="cto@prospect.com",
        ),
        EmailMessage(
            subject="Partnership opportunity",
            body="We'd like to explore a strategic partnership and integration.",
            sender="bd@partner.com",
        ),
        EmailMessage(
            subject="This is unacceptable",
            body="I'm extremely frustrated with the service. I want to escalate this complaint.",
            sender="angry@customer.com",
        ),
    ]

    for email in emails:
        result = classifier.classify(email)
        print(f"Subject: {email.subject}")
        print(f"  Intent: {result.primary_intent.value}")
        print(f"  Confidence: {result.confidence:.2f}")
        print(f"  Method: {result.method}")
        print(f"  Features: {result.features[:3]}")
        print()
