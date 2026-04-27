"""LLM abstraction layer for enterprise automation.

Provides a unified interface for language model calls with retry logic,
token tracking, structured output parsing, and provider-agnostic design.
Supports both real API calls (OpenAI) and a local mock mode for demos.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class LLMProvider(Enum):
    """Supported LLM providers."""

    OPENAI = "openai"
    MOCK = "mock"


@dataclass
class LLMResponse:
    """Structured response from an LLM call.

    Attributes:
        text: Raw text output from the model.
        tokens_used: Total tokens consumed (prompt + completion).
        latency_ms: Round-trip latency in milliseconds.
        model: Model identifier used.
        metadata: Provider-specific metadata.
    """

    text: str
    tokens_used: int = 0
    latency_ms: float = 0.0
    model: str = "mock"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMConfig:
    """Configuration for the LLM client.

    Attributes:
        provider: Which LLM backend to use.
        model: Model name (e.g., 'gpt-4o').
        temperature: Sampling temperature.
        max_tokens: Maximum tokens in the response.
        api_key: API key for the provider.
        max_retries: Number of retries on transient failures.
    """

    provider: LLMProvider = LLMProvider.MOCK
    model: str = "gpt-4o"
    temperature: float = 0.0
    max_tokens: int = 2048
    api_key: str = ""
    max_retries: int = 3


class MockLLM:
    """Rule-based mock LLM for demos and testing.

    Returns canned responses based on keyword matching in the prompt,
    enabling full pipeline demos without an API key.
    """

    PATTERNS: list[tuple[str, str]] = [
        ("sql", "SELECT id, name, revenue FROM customers ORDER BY revenue DESC LIMIT 10;"),
        ("invoice", '{"vendor": "Acme Corp", "total": 1250.00, "date": "2024-03-15", "items": [{"desc": "Widget A", "qty": 10, "price": 125.00}]}'),
        ("contract", '{"parties": ["Acme Corp", "Beta LLC"], "effective_date": "2024-01-01", "term_months": 24, "value": 500000}'),
        ("classify", '{"intent": "billing_inquiry", "confidence": 0.92, "department": "finance"}'),
        ("route", '{"department": "engineering", "priority": "high", "reason": "production incident report"}'),
        ("approve", '{"decision": "approved", "reason": "Within budget threshold", "next_step": "execute"}'),
        ("workflow", '{"status": "completed", "steps_executed": 3, "output": "Workflow finished successfully"}'),
    ]

    def generate(self, prompt: str, config: LLMConfig) -> LLMResponse:
        """Generate a mock response based on keyword matching.

        Args:
            prompt: The input prompt.
            config: LLM configuration (used for model name).

        Returns:
            LLMResponse with a canned answer.
        """
        lower = prompt.lower()
        for keyword, response in self.PATTERNS:
            if keyword in lower:
                return LLMResponse(
                    text=response,
                    tokens_used=len(prompt.split()) + len(response.split()),
                    latency_ms=5.0,
                    model="mock",
                )
        return LLMResponse(
            text='{"result": "No specific handler matched. This is a generic response."}',
            tokens_used=len(prompt.split()) + 10,
            latency_ms=3.0,
            model="mock",
        )


class LLMClient:
    """Unified LLM client with retry logic and token tracking.

    Wraps provider-specific APIs behind a single generate() method.
    Tracks cumulative token usage and supports structured JSON output.
    """

    def __init__(self, config: LLMConfig | None = None) -> None:
        self.config = config or LLMConfig()
        self._mock = MockLLM()
        self._total_tokens = 0
        self._call_count = 0

    def generate(self, prompt: str, system_prompt: str = "") -> LLMResponse:
        """Generate a response from the configured LLM.

        Args:
            prompt: User prompt text.
            system_prompt: Optional system-level instruction.

        Returns:
            LLMResponse with the model's output.

        Raises:
            RuntimeError: If all retries are exhausted.
        """
        full_prompt = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt

        for attempt in range(self.config.max_retries):
            try:
                start = time.time()
                if self.config.provider == LLMProvider.OPENAI:
                    response = self._call_openai(full_prompt)
                else:
                    response = self._mock.generate(full_prompt, self.config)
                response.latency_ms = (time.time() - start) * 1000
                self._total_tokens += response.tokens_used
                self._call_count += 1
                return response
            except Exception as exc:
                if attempt == self.config.max_retries - 1:
                    raise RuntimeError(f"LLM call failed after {self.config.max_retries} retries: {exc}") from exc
                time.sleep(0.1 * (2 ** attempt))

        raise RuntimeError("Unreachable: retry loop exited without return or raise")

    def generate_json(self, prompt: str, system_prompt: str = "") -> dict[str, Any]:
        """Generate and parse a JSON response.

        Args:
            prompt: User prompt text.
            system_prompt: Optional system-level instruction.

        Returns:
            Parsed JSON dictionary.

        Raises:
            ValueError: If the response is not valid JSON.
        """
        response = self.generate(prompt, system_prompt)
        text = response.text.strip()
        json_match = re.search(r"\{.*\}", text, re.DOTALL)
        if json_match:
            return json.loads(json_match.group())
        raise ValueError(f"Could not parse JSON from LLM response: {text[:200]}")

    def _call_openai(self, prompt: str) -> LLMResponse:
        """Call the OpenAI API.

        Args:
            prompt: Combined prompt text.

        Returns:
            LLMResponse from OpenAI.
        """
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("openai package required for OpenAI provider") from exc

        client = OpenAI(api_key=self.config.api_key)
        resp = client.chat.completions.create(
            model=self.config.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )
        choice = resp.choices[0]
        return LLMResponse(
            text=choice.message.content or "",
            tokens_used=resp.usage.total_tokens if resp.usage else 0,
            model=self.config.model,
            metadata={"finish_reason": choice.finish_reason},
        )

    @property
    def total_tokens(self) -> int:
        """Total tokens consumed across all calls."""
        return self._total_tokens

    @property
    def call_count(self) -> int:
        """Number of LLM calls made."""
        return self._call_count


if __name__ == "__main__":
    print("=== LLM Client Demo ===\n")

    client = LLMClient(LLMConfig(provider=LLMProvider.MOCK))

    prompts = [
        "Generate SQL to find top customers by revenue",
        "Extract fields from this invoice document",
        "Classify this email: 'Our server is down, need help ASAP'",
    ]

    for prompt in prompts:
        resp = client.generate(prompt)
        print(f"Prompt: {prompt}")
        print(f"  Response: {resp.text[:100]}...")
        print(f"  Tokens: {resp.tokens_used}, Latency: {resp.latency_ms:.1f}ms\n")

    data = client.generate_json("Classify this email about billing")
    print(f"Structured output: {json.dumps(data, indent=2)}")
    print(f"\nTotal tokens used: {client.total_tokens}")
    print(f"Total calls: {client.call_count}")
