"""SQL generation from natural language queries.

Takes a natural language question, links it to the database schema,
builds a schema-aware prompt, and uses an LLM to generate SQL.
Includes post-processing to clean and validate the generated SQL.
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass, field
from typing import Any

from src.nl2sql.schema_linker import LinkedSchema, SchemaGraph, SchemaLinker, build_sample_schema
from src.utils.llm_client import LLMClient, LLMConfig, LLMProvider


SYSTEM_PROMPT = """You are an expert SQL generator. Given a database schema and a natural language question,
generate a single SQL query that answers the question. Rules:
- Use standard SQL syntax compatible with SQLite and PostgreSQL
- Use table aliases for readability
- Include appropriate JOINs when multiple tables are needed
- Use aggregate functions (COUNT, SUM, AVG) when the question implies aggregation
- Add ORDER BY and LIMIT when the question asks for "top N" or ranking
- Return ONLY the SQL query, no explanation"""


@dataclass
class GenerationResult:
    """Result of SQL generation.

    Attributes:
        query: Natural language input.
        sql: Generated SQL statement.
        linked_schema: Schema elements used for generation.
        confidence: Generation confidence score.
        raw_response: Raw LLM output before cleaning.
    """

    query: str
    sql: str
    linked_schema: LinkedSchema
    confidence: float = 0.0
    raw_response: str = ""


class SQLPostProcessor:
    """Cleans and validates generated SQL statements."""

    DANGEROUS_KEYWORDS = {"DROP", "DELETE", "TRUNCATE", "ALTER", "INSERT", "UPDATE", "GRANT", "REVOKE"}

    @classmethod
    def clean(cls, raw_sql: str) -> str:
        """Extract and clean SQL from LLM output.

        Strips markdown fences, comments, and trailing semicolons.

        Args:
            raw_sql: Raw text from the LLM.

        Returns:
            Cleaned SQL string.
        """
        sql = raw_sql.strip()
        fence_match = re.search(r"```(?:sql)?\s*(.*?)```", sql, re.DOTALL | re.IGNORECASE)
        if fence_match:
            sql = fence_match.group(1).strip()
        sql = re.sub(r"--.*$", "", sql, flags=re.MULTILINE)
        sql = sql.rstrip(";").strip()
        return sql

    @classmethod
    def validate(cls, sql: str) -> tuple[bool, str]:
        """Validate SQL for safety and basic correctness.

        Args:
            sql: SQL statement to validate.

        Returns:
            Tuple of (is_valid, error_message).
        """
        if not sql:
            return False, "Empty SQL statement"

        upper = sql.upper().split()
        if not upper:
            return False, "Empty SQL statement"

        if upper[0] not in ("SELECT", "WITH"):
            return False, f"Only SELECT/WITH queries allowed, got: {upper[0]}"

        for keyword in cls.DANGEROUS_KEYWORDS:
            if keyword in upper:
                return False, f"Dangerous keyword detected: {keyword}"

        open_parens = sql.count("(")
        close_parens = sql.count(")")
        if open_parens != close_parens:
            return False, f"Unbalanced parentheses: {open_parens} open, {close_parens} close"

        return True, ""


class SQLGenerator:
    """Generates SQL from natural language using schema linking and LLM.

    Pipeline: query -> schema linking -> prompt building -> LLM -> post-processing.
    """

    def __init__(
        self,
        schema: SchemaGraph,
        llm_client: LLMClient | None = None,
    ) -> None:
        self.linker = SchemaLinker(schema)
        self.llm = llm_client or LLMClient(LLMConfig(provider=LLMProvider.MOCK))
        self.post_processor = SQLPostProcessor()
        self._history: list[GenerationResult] = []

    def generate(self, query: str) -> GenerationResult:
        """Generate SQL from a natural language query.

        Args:
            query: Natural language question about the database.

        Returns:
            GenerationResult with the generated SQL.

        Raises:
            ValueError: If the generated SQL fails validation.
        """
        linked = self.linker.link(query)
        prompt = self.linker.build_prompt(query, linked)

        response = self.llm.generate(prompt, system_prompt=SYSTEM_PROMPT)
        raw_sql = response.text
        cleaned = self.post_processor.clean(raw_sql)

        is_valid, error = self.post_processor.validate(cleaned)
        if not is_valid:
            raise ValueError(f"Generated SQL failed validation: {error}\nSQL: {cleaned}")

        confidence = linked.confidence * 0.7 + 0.3
        result = GenerationResult(
            query=query,
            sql=cleaned,
            linked_schema=linked,
            confidence=confidence,
            raw_response=raw_sql,
        )
        self._history.append(result)
        return result

    @property
    def history(self) -> list[GenerationResult]:
        """Return generation history."""
        return list(self._history)


def main() -> None:
    """CLI entrypoint for SQL generation."""
    parser = argparse.ArgumentParser(description="Generate SQL from natural language")
    parser.add_argument("--query", type=str, required=True, help="Natural language query")
    parser.add_argument("--provider", type=str, default="mock", choices=["mock", "openai"])
    args = parser.parse_args()

    schema = build_sample_schema()
    provider = LLMProvider.OPENAI if args.provider == "openai" else LLMProvider.MOCK
    llm = LLMClient(LLMConfig(provider=provider))
    generator = SQLGenerator(schema, llm)

    result = generator.generate(args.query)
    print(f"Query: {result.query}")
    print(f"SQL:   {result.sql}")
    print(f"Tables: {result.linked_schema.matched_tables}")
    print(f"Confidence: {result.confidence:.2f}")


if __name__ == "__main__":
    main()
