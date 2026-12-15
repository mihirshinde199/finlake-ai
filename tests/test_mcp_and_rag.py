from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest

from finlake.extraction.models import (
    DocumentExtractionPayload,
    ExtractedMetric,
    ExtractionEnvelope,
)
from finlake.ingestion.bronze_ingestor import BronzeIngestor
from finlake.lakehouse.delta_store import DeltaLakeStore
from finlake.lakehouse.normalizer import normalize_envelope
from finlake.mcp.server import FinLakeToolset, create_mcp_server
from finlake.mcp.sql_guard import SQLGuardError, validate_and_rewrite_sql
from finlake.rag.hybrid_index import HybridDocumentIndex, split_page_into_chunks


class FakeEmbeddingClient:
    """Offline fake Gemini client that builds tiny deterministic meaning vectors."""

    def __init__(self) -> None:
        self.models = SimpleNamespace(embed_content=self._embed_content)

    def _embed_content(self, contents: list[str], **_kwargs: object) -> SimpleNamespace:
        embeddings = []
        for text in contents:
            lower = text.lower()
            # 3-number vector: [margin_score, expense_score, capital_score]
            vec = [
                1.0 if ("margin" in lower or "funding" in lower or "lending" in lower) else 0.1,
                1.0 if ("expense" in lower or "cost" in lower) else 0.1,
                1.0 if ("cet1" in lower or "capital" in lower) else 0.1,
            ]
            embeddings.append(SimpleNamespace(values=vec))
        return SimpleNamespace(embeddings=embeddings)


def _seed_temp_gold_tables(tmp_path: Path) -> None:
    envelope = ExtractionEnvelope(
        document_id="doc123",
        original_filename="cba_fy26.pdf",
        model_used="gemini-test",
        prompt_version="v1.0",
        latency_seconds=0.5,
        payload=DocumentExtractionPayload(
            document_summary="CBA FY26 financial highlights.",
            metrics=[
                ExtractedMetric(
                    entity_name="CBA",
                    reporting_period="FY26",
                    metric_name="Cash NPAT",
                    metric_value=10.982,
                    currency="AUD",
                    unit="billions",
                    page_number=1,
                    evidence_text="Cash NPAT of $10.982 billion",
                    confidence=0.99,
                ),
            ],
        ),
    )
    store = DeltaLakeStore(base_dir=tmp_path)
    store.upsert_silver(normalize_envelope(envelope))
    store.build_gold_tables()


def test_sql_guard_allows_select_cte_and_injects_limit() -> None:
    rewritten = validate_and_rewrite_sql(
        "WITH top_banks AS (SELECT entity_name FROM gold_entity_summary) "
        "SELECT * FROM top_banks",
        max_rows=25,
    )
    assert "LIMIT 25" in rewritten.upper()


@pytest.mark.parametrize(
    "bad_sql",
    [
        "",
        "DROP TABLE gold_financial_metrics",
        "DELETE FROM gold_financial_metrics",
        "SELECT * FROM gold_financial_metrics; DROP TABLE gold_financial_metrics",
        "SELECT * FROM secret_users_table",
        "SELECT * FROM read_text('.env')",
    ],
)
def test_sql_guard_blocks_unsafe_queries(bad_sql: str) -> None:
    with pytest.raises(SQLGuardError):
        validate_and_rewrite_sql(bad_sql)


def test_chunk_splitting_keeps_overlap() -> None:
    long_text = "word " * 300  # 1,500 chars
    chunks = split_page_into_chunks(long_text, chunk_size=1000, overlap=150)
    assert len(chunks) == 2
    assert chunks[0][-100:] in chunks[1]


def test_hybrid_index_builds_and_searches_offline(tmp_path: Path) -> None:
    pdf_path = tmp_path / "nab_fy26.pdf"
    with pymupdf.open() as doc:
        p1 = doc.new_page()
        p1.insert_textbox(
            pymupdf.Rect(50, 50, 550, 750),
            "Operating expenses rose slightly due to technology investments and payroll costs.",
        )
        p2 = doc.new_page()
        p2.insert_textbox(
            pymupdf.Rect(50, 50, 550, 750),
            "Net interest margin benefited from lower funding costs offset by lending competition.",
        )
        doc.save(pdf_path)

    ingestor = BronzeIngestor(bronze_dir=tmp_path / "bronze")
    ingestor.ingest_file(pdf_path)

    index = HybridDocumentIndex(
        index_path=tmp_path / "gold" / "hybrid_index.json",
        dimensions=3,
        client=FakeEmbeddingClient(),
    )
    chunk_count = index.build_from_manifest(manifest_path=ingestor.manifest_path)
    assert chunk_count == 2

    hits = index.search("What affected net interest margin and funding?", top_k=2)
    assert hits[0].page_number == 2
    assert hits[0].original_filename == "nab_fy26.pdf"


def test_mcp_toolset_and_server_wiring(tmp_path: Path) -> None:
    _seed_temp_gold_tables(tmp_path)
    toolset = FinLakeToolset(base_dir=tmp_path)

    schema = toolset.get_lakehouse_schema()
    assert "gold_financial_metrics" in schema["allowed_tables"]

    ok_res = toolset.query_gold_sql(
        "SELECT entity_name, normalized_value_millions FROM gold_financial_metrics"
    )
    assert ok_res["status"] == "ok"
    assert ok_res["row_count"] == 1
    assert ok_res["rows"][0]["normalized_value_millions"] == 10982.0

    blocked_res = toolset.query_gold_sql("DELETE FROM gold_financial_metrics")
    assert blocked_res["status"] == "blocked"

    # Confirm FastMCP server wires all tools cleanly without errors
    server = create_mcp_server(toolset=toolset)
    assert server.name == "FinLake AI"