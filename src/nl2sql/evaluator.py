"""Execution accuracy metrics for NL-to-SQL evaluation.

Measures how well generated SQL matches expected results using
execution-based evaluation (comparing result sets) rather than
string-based SQL comparison. Supports exact match, subset match,
and order-sensitive evaluation modes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.nl2sql.executor import ExecutionResult, SafeExecutor


@dataclass
class EvalCase:
    """A single evaluation case.

    Attributes:
        query: Natural language question.
        gold_sql: Reference SQL query.
        predicted_sql: Generated SQL query.
        description: Optional description of what this tests.
    """

    query: str
    gold_sql: str
    predicted_sql: str
    description: str = ""


@dataclass
class EvalResult:
    """Result of evaluating a single case.

    Attributes:
        case: The evaluation case.
        exact_match: Whether result sets are identical.
        subset_match: Whether predicted results are a subset of gold.
        order_match: Whether row ordering matches.
        gold_result: Execution result of the gold SQL.
        predicted_result: Execution result of the predicted SQL.
        error: Error message if evaluation failed.
    """

    case: EvalCase
    exact_match: bool = False
    subset_match: bool = False
    order_match: bool = False
    gold_result: ExecutionResult | None = None
    predicted_result: ExecutionResult | None = None
    error: str | None = None


@dataclass
class EvalSummary:
    """Aggregate evaluation metrics.

    Attributes:
        total: Total number of cases.
        exact_match_count: Cases with exact result match.
        subset_match_count: Cases with subset match.
        execution_success_count: Cases where both queries executed.
        error_count: Cases with execution errors.
    """

    total: int = 0
    exact_match_count: int = 0
    subset_match_count: int = 0
    execution_success_count: int = 0
    error_count: int = 0

    @property
    def exact_match_accuracy(self) -> float:
        """Fraction of cases with exact match."""
        return self.exact_match_count / max(self.total, 1)

    @property
    def execution_accuracy(self) -> float:
        """Fraction of cases that executed successfully."""
        return self.execution_success_count / max(self.total, 1)

    def format_report(self) -> str:
        """Format a human-readable evaluation report.

        Returns:
            Multi-line report string.
        """
        lines = [
            "=== NL-to-SQL Evaluation Report ===",
            f"Total cases:          {self.total}",
            f"Execution success:    {self.execution_success_count} ({self.execution_accuracy:.1%})",
            f"Exact match:          {self.exact_match_count} ({self.exact_match_accuracy:.1%})",
            f"Subset match:         {self.subset_match_count}",
            f"Errors:               {self.error_count}",
        ]
        return "\n".join(lines)


class SQLEvaluator:
    """Evaluates NL-to-SQL generation quality using execution-based metrics.

    Compares the result sets of gold (reference) and predicted SQL
    queries rather than comparing SQL strings, which is more robust
    to syntactic variations that produce identical results.
    """

    def __init__(self, executor: SafeExecutor) -> None:
        self.executor = executor

    def evaluate_case(self, case: EvalCase) -> EvalResult:
        """Evaluate a single NL-to-SQL case.

        Args:
            case: Evaluation case with gold and predicted SQL.

        Returns:
            EvalResult with match metrics.
        """
        gold_result = self.executor.execute(case.gold_sql)
        pred_result = self.executor.execute(case.predicted_sql)

        if not gold_result.success:
            return EvalResult(case=case, gold_result=gold_result, error=f"Gold SQL error: {gold_result.error}")
        if not pred_result.success:
            return EvalResult(case=case, gold_result=gold_result, predicted_result=pred_result,
                              error=f"Predicted SQL error: {pred_result.error}")

        gold_set = set(gold_result.rows)
        pred_set = set(pred_result.rows)

        exact = gold_set == pred_set and gold_result.columns == pred_result.columns
        subset = pred_set.issubset(gold_set)
        order = gold_result.rows == pred_result.rows

        return EvalResult(
            case=case,
            exact_match=exact,
            subset_match=subset,
            order_match=order,
            gold_result=gold_result,
            predicted_result=pred_result,
        )

    def evaluate_batch(self, cases: list[EvalCase]) -> tuple[list[EvalResult], EvalSummary]:
        """Evaluate a batch of cases and compute aggregate metrics.

        Args:
            cases: List of evaluation cases.

        Returns:
            Tuple of (individual results, aggregate summary).
        """
        results: list[EvalResult] = []
        summary = EvalSummary(total=len(cases))

        for case in cases:
            result = self.evaluate_case(case)
            results.append(result)

            if result.error:
                summary.error_count += 1
            else:
                summary.execution_success_count += 1
                if result.exact_match:
                    summary.exact_match_count += 1
                if result.subset_match:
                    summary.subset_match_count += 1

        return results, summary


if __name__ == "__main__":
    from src.nl2sql.executor import ExecutorConfig, create_sample_db

    print("=== NL-to-SQL Evaluator Demo ===\n")

    config = ExecutorConfig(read_only=False)
    executor = SafeExecutor(config)
    create_sample_db(executor)
    config.read_only = True

    cases = [
        EvalCase(
            query="Top 3 customers by revenue",
            gold_sql="SELECT name, revenue FROM customers ORDER BY revenue DESC LIMIT 3",
            predicted_sql="SELECT name, revenue FROM customers ORDER BY revenue DESC LIMIT 3",
            description="Exact match case",
        ),
        EvalCase(
            query="Count orders by status",
            gold_sql="SELECT status, COUNT(*) as cnt FROM orders GROUP BY status ORDER BY cnt DESC",
            predicted_sql="SELECT status, COUNT(id) as cnt FROM orders GROUP BY status ORDER BY cnt DESC",
            description="Equivalent but different syntax",
        ),
        EvalCase(
            query="Average product price",
            gold_sql="SELECT AVG(price) as avg_price FROM products",
            predicted_sql="SELECT AVG(price) as avg_price FROM products WHERE category = 'electronics'",
            description="Subset match — predicted is more restrictive",
        ),
    ]

    evaluator = SQLEvaluator(executor)
    results, summary = evaluator.evaluate_batch(cases)

    for r in results:
        status = "✓" if r.exact_match else ("⊂" if r.subset_match else "✗")
        print(f"  {status} {r.case.description}: exact={r.exact_match}, subset={r.subset_match}")

    print()
    print(summary.format_report())

    executor.close()
