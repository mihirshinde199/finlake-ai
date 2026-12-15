from pathlib import Path
from typing import Any

from fastmcp import FastMCP

from finlake.mcp.sql_guard import ALLOWED_TABLES, SafeGoldQueryEngine, SQLGuardError
from finlake.rag.hybrid_index import HybridDocumentIndex

GOLD_SCHEMA_DESCRIPTION: dict[str, dict[str, str]] = {
    "gold_financial_metrics": {
        "record_key": "Unique deterministic metric ID",
        "document_id": "Source Bronze document ID",
        "entity_name": "Canonical company name (e.g., Commonwealth Bank of Australia)",
        "reporting_period": "Reporting period (e.g., FY26)",
        "metric_name": "Human-readable financial metric name",
        "metric_slug": "Lowercase underscore metric key (e.g., cash_npat)",
        "raw_value": "Exact numeric value as printed in the PDF",
        "unit": "Original unit (billions, millions, thousands, units, percent, bps)",
        "currency": "3-letter ISO currency code (AUD, USD) or NONE for ratios",
        "normalized_value_millions": "Monetary value standardized to millions (NULL for ratios/per-share)",
        "page_number": "1-indexed PDF page number proving the figure",
        "evidence_text": "Verbatim quote from the PDF supporting the figure",
        "confidence": "Extraction confidence score (0.0 to 1.0)",
    },
    "gold_entity_summary": {
        "entity_name": "Canonical company name",
        "reporting_period": "Reporting period (e.g., FY26)",
        "total_metrics": "Total extracted metrics in Silver",
        "passed_metrics": "Count of metrics that passed data quality checks",
        "flagged_metrics": "Count of metrics flagged with data quality warnings",
        "avg_confidence": "Average extraction confidence score",
        "last_updated_utc": "Latest extraction timestamp (UTC)",
    },
}


class FinLakeToolset:
    """Core tool implementations exposed by the FinLake AI MCP server."""

    def __init__(
        self,
        base_dir: Path = Path("data"),
        hybrid_index: HybridDocumentIndex | None = None,
    ) -> None:
        self.sql_engine = SafeGoldQueryEngine(base_dir=base_dir)
        self.hybrid_index = hybrid_index or HybridDocumentIndex(
            index_path=base_dir / "gold" / "hybrid_index.json"
        )

    def get_lakehouse_schema(self) -> dict[str, Any]:
        """Return allowed Gold Delta table names and column descriptions."""
        return {
            "allowed_tables": sorted(ALLOWED_TABLES),
            "tables": GOLD_SCHEMA_DESCRIPTION,
        }

    def query_gold_sql(self, sql: str, max_rows: int = 50) -> dict[str, Any]:
        """Execute a read-only SQL query against Gold financial Delta tables."""
        capped_rows = max(1, min(max_rows, 100))
        try:
            result = self.sql_engine.run_query(sql, max_rows=capped_rows)
        except SQLGuardError as exc:
            return {"status": "blocked", "error": str(exc)}
        except FileNotFoundError as exc:
            return {"status": "error", "error": f"Gold tables not built yet: {exc}"}

        return {
            "status": "ok",
            "executed_sql": result.executed_sql,
            "columns": result.columns,
            "row_count": result.row_count,
            "rows": result.rows,
        }

    def search_financial_docs(self, query: str, top_k: int = 5) -> dict[str, Any]:
        """Run hybrid keyword + semantic search across PDF pages with citations."""
        capped_k = max(1, min(top_k, 10))
        try:
            hits = self.hybrid_index.search(query, top_k=capped_k)
        except FileNotFoundError as exc:
            return {"status": "error", "error": str(exc)}

        return {
            "status": "ok",
            "query": query,
            "hit_count": len(hits),
            "hits": [hit.model_dump() for hit in hits],
        }


def create_mcp_server(toolset: FinLakeToolset | None = None) -> FastMCP:
    """Build and wire the FastMCP server with FinLake's guardrailed tools."""
    active_tools = toolset or FinLakeToolset()
    mcp = FastMCP("FinLake AI")

    @mcp.tool
    def get_lakehouse_schema() -> dict[str, Any]:
        """Inspect available Gold financial tables and their column meanings before writing SQL."""
        return active_tools.get_lakehouse_schema()

    @mcp.tool
    def query_gold_sql(sql: str, max_rows: int = 50) -> dict[str, Any]:
        """Run a read-only DuckDB SQL query against Gold financial metrics or entity summaries."""
        return active_tools.query_gold_sql(sql=sql, max_rows=max_rows)

    @mcp.tool
    def search_financial_docs(query: str, top_k: int = 5) -> dict[str, Any]:
        """Search financial report PDFs using hybrid BM25 + Gemini embeddings with page citations."""
        return active_tools.search_financial_docs(query=query, top_k=top_k)

    return mcp


mcp = create_mcp_server()

if __name__ == "__main__":
    mcp.run()