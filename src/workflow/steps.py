"""Step definitions for workflow orchestration.

Defines the building blocks of automated workflows: individual steps
with typed inputs/outputs, retry policies, timeout handling, and
conditional branching. Steps can be composed into directed acyclic
graphs for complex multi-step business processes.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable


class StepStatus(Enum):
    """Lifecycle states for a workflow step."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"
    WAITING_APPROVAL = "waiting_approval"


@dataclass
class StepResult:
    """Result of executing a workflow step.

    Attributes:
        status: Final step status.
        output: Step output data.
        error: Error message if failed.
        duration_ms: Execution time in milliseconds.
        retries_used: Number of retries consumed.
    """

    status: StepStatus
    output: Any = None
    error: str | None = None
    duration_ms: float = 0.0
    retries_used: int = 0


@dataclass
class RetryPolicy:
    """Retry configuration for a step.

    Attributes:
        max_retries: Maximum number of retry attempts.
        backoff_factor: Multiplier for exponential backoff.
        retry_on: Exception types to retry on (empty = all).
    """

    max_retries: int = 3
    backoff_factor: float = 2.0
    retry_on: list[type] = field(default_factory=list)


@dataclass
class StepConfig:
    """Configuration for a workflow step.

    Attributes:
        name: Step identifier.
        description: Human-readable description.
        timeout_seconds: Maximum execution time.
        retry_policy: Retry configuration.
        requires_approval: Whether this step needs human approval.
        condition: Optional condition function for conditional execution.
    """

    name: str
    description: str = ""
    timeout_seconds: float = 300.0
    retry_policy: RetryPolicy = field(default_factory=RetryPolicy)
    requires_approval: bool = False
    condition: Callable[[dict[str, Any]], bool] | None = None


class Step(ABC):
    """Abstract base class for workflow steps.

    Each step receives a context dictionary with accumulated workflow
    state and returns a StepResult. Steps can be conditional, require
    approval, and have retry policies.
    """

    def __init__(self, config: StepConfig) -> None:
        self.config = config
        self.status = StepStatus.PENDING

    @abstractmethod
    def execute(self, context: dict[str, Any]) -> StepResult:
        """Execute the step logic.

        Args:
            context: Workflow context with accumulated state.

        Returns:
            StepResult with output or error.
        """
        ...

    def should_run(self, context: dict[str, Any]) -> bool:
        """Check if this step should execute based on its condition.

        Args:
            context: Current workflow context.

        Returns:
            True if the step should run.
        """
        if self.config.condition is None:
            return True
        return self.config.condition(context)

    def run_with_retry(self, context: dict[str, Any]) -> StepResult:
        """Execute the step with retry logic.

        Args:
            context: Workflow context.

        Returns:
            StepResult from the successful attempt or final failure.
        """
        policy = self.config.retry_policy
        last_error: str | None = None

        for attempt in range(policy.max_retries + 1):
            start = time.time()
            self.status = StepStatus.RUNNING

            try:
                result = self.execute(context)
                result.retries_used = attempt
                if result.status == StepStatus.COMPLETED:
                    self.status = StepStatus.COMPLETED
                    return result
                last_error = result.error
            except Exception as exc:
                last_error = str(exc)
                if policy.retry_on and type(exc) not in policy.retry_on:
                    break

            if attempt < policy.max_retries:
                time.sleep(0.01 * (policy.backoff_factor ** attempt))

        self.status = StepStatus.FAILED
        return StepResult(
            status=StepStatus.FAILED,
            error=f"Step '{self.config.name}' failed after {policy.max_retries + 1} attempts: {last_error}",
            retries_used=policy.max_retries,
        )


class FunctionStep(Step):
    """A step that wraps a callable function.

    Convenient for simple steps that don't need a full class.
    """

    def __init__(self, config: StepConfig, func: Callable[[dict[str, Any]], Any]) -> None:
        super().__init__(config)
        self._func = func

    def execute(self, context: dict[str, Any]) -> StepResult:
        """Execute the wrapped function.

        Args:
            context: Workflow context.

        Returns:
            StepResult wrapping the function's return value.
        """
        start = time.time()
        try:
            output = self._func(context)
            return StepResult(
                status=StepStatus.COMPLETED,
                output=output,
                duration_ms=(time.time() - start) * 1000,
            )
        except Exception as exc:
            return StepResult(
                status=StepStatus.FAILED,
                error=str(exc),
                duration_ms=(time.time() - start) * 1000,
            )


class LLMStep(Step):
    """A step that calls an LLM with a prompt template.

    Formats the prompt using workflow context variables and
    parses the LLM response as JSON.
    """

    def __init__(self, config: StepConfig, prompt_template: str, llm_client: Any = None) -> None:
        super().__init__(config)
        self.prompt_template = prompt_template
        self._llm = llm_client

    def execute(self, context: dict[str, Any]) -> StepResult:
        """Execute the LLM call.

        Args:
            context: Workflow context for prompt formatting.

        Returns:
            StepResult with parsed LLM output.
        """
        start = time.time()
        try:
            prompt = self.prompt_template.format(**context)
            if self._llm:
                output = self._llm.generate_json(prompt)
            else:
                output = {"result": f"[Mock LLM response for: {prompt[:50]}...]"}
            return StepResult(
                status=StepStatus.COMPLETED,
                output=output,
                duration_ms=(time.time() - start) * 1000,
            )
        except Exception as exc:
            return StepResult(
                status=StepStatus.FAILED,
                error=str(exc),
                duration_ms=(time.time() - start) * 1000,
            )


if __name__ == "__main__":
    print("=== Workflow Steps Demo ===\n")

    def validate_data(ctx: dict[str, Any]) -> dict[str, Any]:
        data = ctx.get("input_data", {})
        return {"valid": bool(data), "field_count": len(data)}

    def transform_data(ctx: dict[str, Any]) -> dict[str, Any]:
        data = ctx.get("input_data", {})
        return {k.upper(): v for k, v in data.items()}

    step1 = FunctionStep(
        StepConfig(name="validate", description="Validate input data"),
        validate_data,
    )
    step2 = FunctionStep(
        StepConfig(name="transform", description="Transform data"),
        transform_data,
    )
    step3 = LLMStep(
        StepConfig(name="summarize", description="Summarize results"),
        prompt_template="Summarize this workflow output: {input_data}",
    )

    context = {"input_data": {"name": "Acme Corp", "amount": 1500}}

    for step in [step1, step2, step3]:
        if step.should_run(context):
            result = step.run_with_retry(context)
            print(f"Step '{step.config.name}': {result.status.value}")
            print(f"  Output: {result.output}")
            print(f"  Duration: {result.duration_ms:.1f}ms")
            if result.output and isinstance(result.output, dict):
                context.update(result.output)
        print()
