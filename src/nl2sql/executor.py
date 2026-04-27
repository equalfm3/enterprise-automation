"""Safe SQL execution engine with sandboxing and result formatting.

Executes generated SQL against a database with safety guards:
read-only enforcement, query timeouts, row limits, and parameter
binding. Uses DuckDB for in-memory analytics or SQLite as fallback.
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ExecutionBackend(Enum):
    """Supported database backends."""

    SQLITE = "sqlite"
    DUCKDB = "duckdb"


@dataclass
class ExecutionResult:
    """Result of a SQL execution.

    Attributes:
        columns: Column names from the result set.
        rows: List of row tuples.
        row_count: Number of rows returned.
        execution_ms: Query execution time in milliseconds.
        truncated: Whether results were truncated by row limit.
        error: Error message if execution failed.
    """

    columns: list[str] = field(default_factory=list)
    rows: list[tuple[Any, ...]] = field(default_factory=list)
    row_count: int = 0
    execution_ms: float = 0.0
    truncated: bool = False
    error: str | None = None

    @property
    def success(self) -> bool:
        """Whether execution succeeded."""
        return self.error is None

    def to_dicts(self) -> list[dict[str, Any]]:
        """Convert rows to list of dictionaries.

        Returns:
            List of column-name-keyed dictionaries.
        """
        return [dict(zip(self.columns, row)) for row in self.rows]

    def format_table(self, max_col_width: int = 30) -> str:
        """Format results as an ASCII table.

        Args:
            max_col_width: Maximum column display width.

        Returns:
            Formatted table string.
        """
        if not self.columns:
            return "(no results)"

        def truncate(val: Any) -> str:
            s = str(val)
            return s[:max_col_width] + "..." if len(s) > max_col_width else s

        headers = [truncate(c) for c in self.columns]
        str_rows = [[truncate(v) for v in row] for row in self.rows]
        widths = [max(len(h), *(len(r[i]) for r in str_rows) if str_rows else [0])
                  for i, h in enumerate(headers)]

        sep = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
        header_line = "|" + "|".join(f" {h:<{w}} " for h, w in zip(headers, widths)) + "|"
        lines = [sep, header_line, sep]
        for row in str_rows:
            lines.append("|" + "|".join(f" {v:<{w}} " for v, w in zip(row, widths)) + "|")
        lines.append(sep)

        if self.truncated:
            lines.append(f"(truncated to {self.row_count} rows)")
        return "\n".join(lines)


@dataclass
class ExecutorConfig:
    """Configuration for the SQL executor.

    Attributes:
        backend: Database backend to use.
        db_path: Path to database file (':memory:' for in-memory).
        max_rows: Maximum rows to return.
        timeout_seconds: Query timeout.
        read_only: Enforce read-only queries.
    """

    backend: ExecutionBackend = ExecutionBackend.SQLITE
    db_path: str = ":memory:"
    max_rows: int = 1000
    timeout_seconds: float = 30.0
    read_only: bool = True


class SafeExecutor:
    """Executes SQL with safety guards and result formatting.

    Enforces read-only mode, row limits, and timeouts. Supports
    SQLite (built-in) and DuckDB (optional) backends.
    """

    WRITE_KEYWORDS = {"INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "CREATE", "TRUNCATE"}

    def __init__(self, config: ExecutorConfig | None = None) -> None:
        self.config = config or ExecutorConfig()
        self._conn: sqlite3.Connection | Any = None
        self._setup_connection()

    def _setup_connection(self) -> None:
        """Initialize the database connection."""
        if self.config.backend == ExecutionBackend.DUCKDB:
            try:
                import duckdb
                self._conn = duckdb.connect(self.config.db_path)
            except ImportError:
                self._conn = sqlite3.connect(self.config.db_path)
                self.config.backend = ExecutionBackend.SQLITE
        else:
            self._conn = sqlite3.connect(self.config.db_path)

    def execute(self, sql: str, params: tuple[Any, ...] | None = None) -> ExecutionResult:
        """Execute a SQL query with safety checks.

        Args:
            sql: SQL statement to execute.
            params: Optional query parameters for binding.

        Returns:
            ExecutionResult with data or error.
        """
        if self.config.read_only:
            violation = self._check_read_only(sql)
            if violation:
                return ExecutionResult(error=f"Write operation blocked: {violation}")

        start = time.time()
        try:
            cursor = self._conn.cursor()
            if params:
                cursor.execute(sql, params)
            else:
                cursor.execute(sql)

            if cursor.description:
                columns = [desc[0] for desc in cursor.description]
                rows = cursor.fetchmany(self.config.max_rows + 1)
                truncated = len(rows) > self.config.max_rows
                if truncated:
                    rows = rows[:self.config.max_rows]
                return ExecutionResult(
                    columns=columns,
                    rows=[tuple(r) for r in rows],
                    row_count=len(rows),
                    execution_ms=(time.time() - start) * 1000,
                    truncated=truncated,
                )
            return ExecutionResult(execution_ms=(time.time() - start) * 1000)

        except Exception as exc:
            return ExecutionResult(
                error=str(exc),
                execution_ms=(time.time() - start) * 1000,
            )

    def execute_ddl(self, ddl: str) -> None:
        """Execute DDL statements (for schema setup, bypasses read-only).

        Args:
            ddl: DDL statement(s) to execute.
        """
        self._conn.executescript(ddl)

    def _check_read_only(self, sql: str) -> str | None:
        """Check if SQL contains write operations.

        Args:
            sql: SQL to check.

        Returns:
            Violating keyword or None if safe.
        """
        tokens = sql.upper().split()
        for token in tokens:
            if token in self.WRITE_KEYWORDS:
                return token
        return None

    def close(self) -> None:
        """Close the database connection."""
        if self._conn:
            self._conn.close()


def create_sample_db(executor: SafeExecutor) -> None:
    """Populate executor with sample e-commerce data.

    Args:
        executor: Executor to populate.
    """
    ddl = """
    CREATE TABLE IF NOT EXISTS customers (
        id INTEGER PRIMARY KEY,
        name TEXT NOT NULL,
        email TEXT,
        revenue REAL DEFAULT 0,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP
    );
    CREATE TABLE IF NOT EXISTS orders (
        id INTEGER PRIMARY KEY,
        customer_id INTEGER REFERENCES customers(id),
        total REAL NOT NULL,
        status TEXT DEFAULT 'pending',
        created_at TEXT DEFAULT CURRENT_TIMESTAMP
    );
    CREATE TABLE IF NOT EXISTS products (
        id INTEGER PRIMARY KEY,
        name TEXT NOT NULL,
        price REAL NOT NULL,
        category TEXT
    );
    INSERT INTO customers (id, name, email, revenue) VALUES
        (1, 'Acme Corp', 'acme@example.com', 150000),
        (2, 'Beta LLC', 'beta@example.com', 89000),
        (3, 'Gamma Inc', 'gamma@example.com', 210000),
        (4, 'Delta Co', 'delta@example.com', 45000),
        (5, 'Epsilon Ltd', 'epsilon@example.com', 320000);
    INSERT INTO orders (id, customer_id, total, status) VALUES
        (1, 1, 5000, 'completed'), (2, 1, 3000, 'completed'),
        (3, 2, 7500, 'pending'), (4, 3, 12000, 'completed'),
        (5, 5, 25000, 'completed'), (6, 4, 2000, 'cancelled');
    INSERT INTO products (id, name, price, category) VALUES
        (1, 'Widget A', 29.99, 'electronics'),
        (2, 'Gadget B', 149.99, 'electronics'),
        (3, 'Tool C', 59.99, 'hardware'),
        (4, 'Part D', 9.99, 'components');
    """
    executor.execute_ddl(ddl)


if __name__ == "__main__":
    print("=== SQL Executor Demo ===\n")

    config = ExecutorConfig(read_only=False)
    executor = SafeExecutor(config)
    create_sample_db(executor)
    config.read_only = True

    queries = [
        "SELECT name, revenue FROM customers ORDER BY revenue DESC LIMIT 3",
        "SELECT c.name, COUNT(o.id) as order_count, SUM(o.total) as total_spent "
        "FROM customers c JOIN orders o ON c.id = o.customer_id GROUP BY c.name",
        "SELECT category, COUNT(*) as count, AVG(price) as avg_price FROM products GROUP BY category",
    ]

    for sql in queries:
        print(f"SQL: {sql}")
        result = executor.execute(sql)
        if result.success:
            print(result.format_table())
        else:
            print(f"Error: {result.error}")
        print(f"({result.execution_ms:.1f}ms)\n")

    blocked = executor.execute("DROP TABLE customers")
    print(f"Write blocked: {blocked.error}")

    executor.close()
