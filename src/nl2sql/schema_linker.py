"""Schema-aware prompt building for NL-to-SQL generation.

Links natural language queries to database schema elements (tables,
columns, relationships) and builds structured prompts that guide
the LLM toward correct SQL generation. Uses fuzzy matching and
column-type awareness to resolve ambiguous references.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Column:
    """Database column metadata.

    Attributes:
        name: Column name.
        dtype: SQL data type (e.g., 'INTEGER', 'VARCHAR').
        description: Human-readable description.
        is_primary: Whether this is a primary key.
        is_foreign: Whether this is a foreign key.
        references: Foreign key target as 'table.column'.
    """

    name: str
    dtype: str = "TEXT"
    description: str = ""
    is_primary: bool = False
    is_foreign: bool = False
    references: str = ""


@dataclass
class Table:
    """Database table metadata.

    Attributes:
        name: Table name.
        columns: List of column definitions.
        description: Human-readable description.
    """

    name: str
    columns: list[Column] = field(default_factory=list)
    description: str = ""

    def column_names(self) -> list[str]:
        """Return all column names in this table."""
        return [c.name for c in self.columns]


@dataclass
class SchemaGraph:
    """Database schema representation with tables and relationships.

    Attributes:
        tables: Mapping of table name to Table object.
    """

    tables: dict[str, Table] = field(default_factory=dict)

    def add_table(self, table: Table) -> None:
        """Register a table in the schema graph.

        Args:
            table: Table to add.
        """
        self.tables[table.name] = table

    def get_relationships(self) -> list[tuple[str, str, str, str]]:
        """Extract foreign key relationships.

        Returns:
            List of (source_table, source_col, target_table, target_col) tuples.
        """
        rels: list[tuple[str, str, str, str]] = []
        for table in self.tables.values():
            for col in table.columns:
                if col.is_foreign and col.references:
                    parts = col.references.split(".")
                    if len(parts) == 2:
                        rels.append((table.name, col.name, parts[0], parts[1]))
        return rels


@dataclass
class LinkedSchema:
    """Result of schema linking — relevant tables and columns for a query.

    Attributes:
        matched_tables: Tables relevant to the query.
        matched_columns: Columns relevant to the query, keyed by table.
        relationships: Foreign key paths between matched tables.
        confidence: Overall linking confidence score.
    """

    matched_tables: list[str] = field(default_factory=list)
    matched_columns: dict[str, list[str]] = field(default_factory=dict)
    relationships: list[tuple[str, str, str, str]] = field(default_factory=list)
    confidence: float = 0.0


class SchemaLinker:
    """Links natural language queries to database schema elements.

    Uses token overlap and fuzzy matching to identify which tables
    and columns are referenced by a natural language query, then
    builds a focused prompt containing only the relevant schema.
    """

    def __init__(self, schema: SchemaGraph) -> None:
        self.schema = schema
        self._token_index = self._build_token_index()

    def _build_token_index(self) -> dict[str, list[tuple[str, str]]]:
        """Build an inverted index from tokens to (table, column) pairs.

        Returns:
            Mapping of lowercase token to list of (table_name, column_name).
        """
        index: dict[str, list[tuple[str, str]]] = {}
        for table in self.schema.tables.values():
            for token in self._tokenize(table.name):
                index.setdefault(token, []).append((table.name, "*"))
            for token in self._tokenize(table.description):
                index.setdefault(token, []).append((table.name, "*"))
            for col in table.columns:
                for token in self._tokenize(col.name):
                    index.setdefault(token, []).append((table.name, col.name))
                for token in self._tokenize(col.description):
                    index.setdefault(token, []).append((table.name, col.name))
        return index

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """Split text into lowercase tokens, expanding snake_case.

        Args:
            text: Input text.

        Returns:
            List of lowercase tokens.
        """
        expanded = re.sub(r"_", " ", text)
        return [t.lower() for t in re.findall(r"[a-zA-Z]+", expanded) if len(t) > 1]

    def link(self, query: str) -> LinkedSchema:
        """Link a natural language query to schema elements.

        Args:
            query: Natural language question.

        Returns:
            LinkedSchema with matched tables, columns, and relationships.
        """
        query_tokens = set(self._tokenize(query))
        table_scores: dict[str, float] = {}
        column_hits: dict[str, set[str]] = {}

        for token in query_tokens:
            if token in self._token_index:
                for table_name, col_name in self._token_index[token]:
                    table_scores[table_name] = table_scores.get(table_name, 0) + 1.0
                    if col_name != "*":
                        column_hits.setdefault(table_name, set()).add(col_name)

        if not table_scores:
            return LinkedSchema(confidence=0.0)

        max_score = max(table_scores.values())
        threshold = max_score * 0.3
        matched = [t for t, s in table_scores.items() if s >= threshold]

        matched_cols: dict[str, list[str]] = {}
        for table_name in matched:
            if table_name in column_hits:
                matched_cols[table_name] = sorted(column_hits[table_name])
            else:
                matched_cols[table_name] = self.schema.tables[table_name].column_names()

        all_rels = self.schema.get_relationships()
        relevant_rels = [
            r for r in all_rels if r[0] in matched and r[2] in matched
        ]

        confidence = min(1.0, max_score / max(len(query_tokens), 1))

        return LinkedSchema(
            matched_tables=matched,
            matched_columns=matched_cols,
            relationships=relevant_rels,
            confidence=confidence,
        )

    def build_prompt(self, query: str, linked: LinkedSchema | None = None) -> str:
        """Build a schema-aware prompt for SQL generation.

        Args:
            query: Natural language question.
            linked: Pre-computed linked schema (computed if None).

        Returns:
            Formatted prompt string with schema context.
        """
        if linked is None:
            linked = self.link(query)

        parts = ["Given the following database schema:\n"]

        for table_name in linked.matched_tables:
            table = self.schema.tables[table_name]
            cols = linked.matched_columns.get(table_name, table.column_names())
            col_defs = []
            for col in table.columns:
                if col.name in cols:
                    pk = " PRIMARY KEY" if col.is_primary else ""
                    fk = f" REFERENCES {col.references}" if col.is_foreign else ""
                    col_defs.append(f"  {col.name} {col.dtype}{pk}{fk}")
            parts.append(f"CREATE TABLE {table_name} (")
            parts.append(",\n".join(col_defs))
            parts.append(");\n")

        if linked.relationships:
            parts.append("Relationships:")
            for src_t, src_c, tgt_t, tgt_c in linked.relationships:
                parts.append(f"  {src_t}.{src_c} -> {tgt_t}.{tgt_c}")
            parts.append("")

        parts.append(f"Question: {query}")
        parts.append("Generate a SQL query to answer this question. Return only the SQL.")

        return "\n".join(parts)


def build_sample_schema() -> SchemaGraph:
    """Build a sample e-commerce schema for demos.

    Returns:
        SchemaGraph with customers, orders, and products tables.
    """
    schema = SchemaGraph()
    schema.add_table(Table(
        name="customers",
        description="Customer accounts",
        columns=[
            Column("id", "INTEGER", "Customer ID", is_primary=True),
            Column("name", "VARCHAR(100)", "Customer name"),
            Column("email", "VARCHAR(200)", "Email address"),
            Column("revenue", "DECIMAL(10,2)", "Total revenue from customer"),
            Column("created_at", "TIMESTAMP", "Account creation date"),
        ],
    ))
    schema.add_table(Table(
        name="orders",
        description="Customer orders",
        columns=[
            Column("id", "INTEGER", "Order ID", is_primary=True),
            Column("customer_id", "INTEGER", "Customer reference", is_foreign=True, references="customers.id"),
            Column("total", "DECIMAL(10,2)", "Order total"),
            Column("status", "VARCHAR(20)", "Order status"),
            Column("created_at", "TIMESTAMP", "Order date"),
        ],
    ))
    schema.add_table(Table(
        name="products",
        description="Product catalog",
        columns=[
            Column("id", "INTEGER", "Product ID", is_primary=True),
            Column("name", "VARCHAR(200)", "Product name"),
            Column("price", "DECIMAL(10,2)", "Unit price"),
            Column("category", "VARCHAR(50)", "Product category"),
        ],
    ))
    return schema


if __name__ == "__main__":
    print("=== Schema Linker Demo ===\n")

    schema = build_sample_schema()
    linker = SchemaLinker(schema)

    queries = [
        "Show me top 10 customers by revenue",
        "How many orders were placed last month?",
        "List customers with their order totals",
    ]

    for q in queries:
        linked = linker.link(q)
        print(f"Query: {q}")
        print(f"  Tables: {linked.matched_tables}, Confidence: {linked.confidence:.2f}\n")

    print("--- Generated Prompt ---")
    print(linker.build_prompt("Show me top 10 customers by revenue"))
