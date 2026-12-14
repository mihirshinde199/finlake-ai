from pathlib import Path

import duckdb
import pyarrow as pa
from deltalake import DeltaTable, write_deltalake

from finlake.lakehouse.normalizer import SilverMetricRow

# Explicit schema prevents PyArrow from inferring Null type on all-None batches
SILVER_SCHEMA = pa.schema(
    [
        ("record_key", pa.string()),
        ("document_id", pa.string()),
        ("original_filename", pa.string()),
        ("entity_name", pa.string()),
        ("reporting_period", pa.string()),
        ("metric_name", pa.string()),
        ("metric_slug", pa.string()),
        ("raw_value", pa.float64()),
        ("unit", pa.string()),
        ("currency", pa.string()),
        ("normalized_value_millions", pa.float64()),
        ("page_number", pa.int64()),
        ("evidence_text", pa.string()),
        ("confidence", pa.float64()),
        ("model_used", pa.string()),
        ("prompt_version", pa.string()),
        ("extracted_at_utc", pa.string()),
        ("dq_status", pa.string()),
        ("dq_issues", pa.string()),
    ]
)


class DeltaLakeStore:
    """Manages ACID Silver and Gold Delta Lake tables locally."""

    def __init__(self, base_dir: Path = Path("data")) -> None:
        self.silver_path = base_dir / "silver" / "financial_metrics"
        self.gold_metrics_path = base_dir / "gold" / "gold_financial_metrics"
        self.gold_summary_path = base_dir / "gold" / "gold_entity_summary"

    def upsert_silver(self, rows: list[SilverMetricRow]) -> dict[str, int]:
        """Idempotently MERGE normalized rows into the Silver Delta table."""
        if not rows:
            return {"version": -1, "total_rows": 0}

        source_table = pa.Table.from_pylist(
            [row.model_dump() for row in rows],
            schema=SILVER_SCHEMA,
        )
        self.silver_path.parent.mkdir(parents=True, exist_ok=True)

        if not (self.silver_path / "_delta_log").exists():
            write_deltalake(str(self.silver_path), source_table, mode="overwrite")
        else:
            dt = DeltaTable(str(self.silver_path))
            (
                dt.merge(
                    source=source_table,
                    predicate="target.record_key = source.record_key",
                    source_alias="source",
                    target_alias="target",
                )
                .when_matched_update_all()
                .when_not_matched_insert_all()
                .execute()
            )

        updated_dt = DeltaTable(str(self.silver_path))
        return {
            "version": updated_dt.version(),
            "total_rows": updated_dt.to_pyarrow_table(engine="datafusion").num_rows,
        }

    def build_gold_tables(self) -> dict[str, int]:
        """Aggregate validated Silver records into analytics-ready Gold Delta tables."""
        silver_arrow = DeltaTable(str(self.silver_path)).to_pyarrow_table(engine="datafusion")
        self.gold_metrics_path.parent.mkdir(parents=True, exist_ok=True)

        with duckdb.connect() as con:
            con.register("silver_metrics", silver_arrow)

            # Gold Table 1: Curated, passed-DQ metrics ready for Text-to-SQL / MCP
            gold_metrics = con.sql(
                """
                SELECT
                    record_key,
                    document_id,
                    entity_name,
                    reporting_period,
                    metric_name,
                    metric_slug,
                    raw_value,
                    unit,
                    currency,
                    normalized_value_millions,
                    page_number,
                    evidence_text,
                    confidence
                FROM silver_metrics
                WHERE dq_status = 'passed'
                ORDER BY entity_name, reporting_period, metric_slug
                """
            ).to_arrow_table()

            # Gold Table 2: Executive entity-level quality & coverage rollup
            gold_summary = con.sql(
                """
                SELECT
                    entity_name,
                    reporting_period,
                    COUNT(*) AS total_metrics,
                    SUM(CASE WHEN dq_status = 'passed' THEN 1 ELSE 0 END) AS passed_metrics,
                    SUM(CASE WHEN dq_status != 'passed' THEN 1 ELSE 0 END) AS flagged_metrics,
                    ROUND(AVG(confidence), 3) AS avg_confidence,
                    MAX(extracted_at_utc) AS last_updated_utc
                FROM silver_metrics
                GROUP BY entity_name, reporting_period
                ORDER BY entity_name, reporting_period
                """
            ).to_arrow_table()

        write_deltalake(str(self.gold_metrics_path), gold_metrics, mode="overwrite")
        write_deltalake(str(self.gold_summary_path), gold_summary, mode="overwrite")

        return {
            "gold_metrics_rows": gold_metrics.num_rows,
            "gold_summary_rows": gold_summary.num_rows,
        }