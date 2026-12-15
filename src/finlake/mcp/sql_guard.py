from pathlib import Path
from typing import Any

import duckdb
import sqlglot
from deltalake import DeltaTable
from pydantic import BaseModel, Field
from sqlglot import errors as sqlglot_errors
from sqlglot import exp

ALLOWED_TABLES: frozenset[str] = frozenset(
    {"gold_financial_metrics", "gold_entity_summary"}
)

FORBIDDEN_NODES: tuple[type[exp.Expression], ...] = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Drop,
    exp.Alter,
    exp.Create,
    exp.Command,
    exp.Copy,
    exp.Attach,
    exp.Pragma,
)

BLOCKED_FUNC_PREFIXES: tuple[str, ...] = (
    "read_",
    "glob",
    "parquet_",
    "csv_",
    "json_",
    "duckdb_",
    "pragma_",
    "getenv",
)


class SQLGuardError(ValueError):
    """Raised whenever a query violates FinLake's read-only SQL policy."""


class SafeQueryResult(BaseModel):
    """Structured result returned by the guardrailed Gold SQL engine."""

    executed_sql: str
    columns: list[str]
    row_count: int = Field(ge=0)
    rows: list[dict[str, Any]]


def validate_and_rewrite_sql(sql: str, max_rows: int = 100) -> str:
    """Validate SQL against read-only + table-allowlist rules and enforce a row cap."""
    cleaned = sql.strip()
    if not cleaned:
        raise SQLGuardError("SQL query cannot be empty.")

    try:
        statements = sqlglot.parse(cleaned, read="duckdb")
    except sqlglot_errors.ParseError as exc:
        raise SQLGuardError(f"Invalid SQL syntax: {exc}") from exc

    statements = [stmt for stmt in statements if stmt is not None]
    if len(statements) != 1:
        raise SQLGuardError("Only a single SQL statement is allowed per query.")

    tree = statements[0]
    if not isinstance(tree, (exp.Select, exp.Union)):
        raise SQLGuardError(
            f"Only read-only SELECT queries are allowed (got {type(tree).__name__})."
        )

    for node in tree.walk():
        if isinstance(node, FORBIDDEN_NODES):
            raise SQLGuardError(f"Forbidden SQL operation: {type(node).__name__}")

        if isinstance(node, exp.Anonymous):
            func_name = node.name.lower()
            if func_name.startswith(BLOCKED_FUNC_PREFIXES):
                raise SQLGuardError(f"Blocked SQL function: {func_name}")

    # Allow real Gold tables plus any CTE names defined in the same WITH clause
    cte_names = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}
    permitted_tables = ALLOWED_TABLES | cte_names

    for table in tree.find_all(exp.Table):
        table_name = table.name.lower()
        if table_name not in permitted_tables:
            raise SQLGuardError(
                f"Table '{table.name}' is not allowed. "
                f"Permitted tables: {sorted(ALLOWED_TABLES)}"
            )

    if tree.args.get("limit") is None:
        tree = tree.limit(max_rows)

    return tree.sql(dialect="duckdb")


class SafeGoldQueryEngine:
    """Executes SQLGlot-validated queries against Gold Delta tables in a sandbox."""

    def __init__(self, base_dir: Path = Path("data")) -> None:
        self.gold_metrics_path = base_dir / "gold" / "gold_financial_metrics"
        self.gold_summary_path = base_dir / "gold" / "gold_entity_summary"

    def run_query(self, sql: str, max_rows: int = 100) -> SafeQueryResult:
        safe_sql = validate_and_rewrite_sql(sql, max_rows=max_rows)

        metrics_arrow = DeltaTable(str(self.gold_metrics_path)).to_pyarrow_table(
            engine="datafusion"
        )
        summary_arrow = DeltaTable(str(self.gold_summary_path)).to_pyarrow_table(
            engine="datafusion"
        )

        # Lock 2: disable filesystem/network access inside DuckDB itself
        with duckdb.connect(
            database=":memory:", config={"enable_external_access": False}
        ) as con:
            con.register("gold_financial_metrics", metrics_arrow)
            con.register("gold_entity_summary", summary_arrow)

            cursor = con.execute(safe_sql)
            columns = [desc[0] for desc in cursor.description]
            raw_rows = cursor.fetchmany(max_rows)

        records = [dict(zip(columns, row, strict=True)) for row in raw_rows]
        return SafeQueryResult(
            executed_sql=safe_sql,
            columns=columns,
            row_count=len(records),
            rows=records,
        )