from pathlib import Path
from types import SimpleNamespace

import pymupdf

from finlake.eval.cases import (
    GoldAccuracyCase,
    RagRetrievalCase,
    get_all_case_counts,
)
from finlake.eval.runner import EvalRunner, render_markdown_report
from finlake.extraction.models import (
    DocumentExtractionPayload,
    ExtractedMetric,
    ExtractionEnvelope,
)
from finlake.ingestion.bronze_ingestor import BronzeIngestor
from finlake.lakehouse.delta_store import DeltaLakeStore
from finlake.lakehouse.normalizer import normalize_envelope
from finlake.rag.hybrid_index import HybridDocumentIndex


class FakeEvalEmbeddingClient:
    """Offline fake embedding client for evaluation harness tests."""

    def __init__(self) -> None:
        self.models = SimpleNamespace(embed_content=self._embed_content)

    def _embed_content(self, contents: list[str], **_kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(
            embeddings=[
                SimpleNamespace(
                    values=[1.0 if "margin" in text.lower() else 0.1, 0.5]
                )
                for text in contents
            ]
        )


def test_benchmark_has_exactly_50_cases() -> None:
    counts = get_all_case_counts()
    assert counts["total"] == 50
    assert counts["sql_guard"] == 15
    assert counts["gold_accuracy"] == 15
    assert counts["hybrid_rag"] == 10
    assert counts["contract_dq"] == 10


def test_eval_runner_executes_all_four_categories_offline(tmp_path: Path) -> None:
    # Seed temporary Delta Gold tables
    envelope = ExtractionEnvelope(
        document_id="eval123",
        original_filename="cba_fy26.pdf",
        model_used="gemini-test",
        prompt_version="v1.0",
        latency_seconds=0.2,
        payload=DocumentExtractionPayload(
            document_summary="CBA FY26 test summary.",
            metrics=[
                ExtractedMetric(
                    entity_name="CBA",
                    reporting_period="FY26",
                    metric_name="Cash NPAT",
                    metric_value=10.982,
                    currency="AUD",
                    unit="billions",
                    page_number=1,
                    evidence_text="Cash NPAT of $10.982bn",
                    confidence=0.99,
                )
            ],
        ),
    )
    store = DeltaLakeStore(base_dir=tmp_path)
    store.upsert_silver(normalize_envelope(envelope))
    store.build_gold_tables()

    # Seed temporary Hybrid Index
    pdf_path = tmp_path / "cba_fy26.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_textbox(
            pymupdf.Rect(50, 50, 550, 750),
            "Net interest margin improved due to lower wholesale funding costs in FY26.",
        )
        doc.save(pdf_path)

    ingestor = BronzeIngestor(bronze_dir=tmp_path / "bronze")
    ingestor.ingest_file(pdf_path)

    index = HybridDocumentIndex(
        index_path=tmp_path / "gold" / "hybrid_index.json",
        dimensions=2,
        client=FakeEvalEmbeddingClient(),
    )
    index.build_from_manifest(manifest_path=ingestor.manifest_path)

    runner = EvalRunner(
        base_dir=tmp_path,
        hybrid_index=index,
        gold_cases=[
            GoldAccuracyCase(
                case_id="tmp_gold_1",
                description="Temp CBA Cash NPAT check",
                sql="SELECT normalized_value_millions FROM gold_financial_metrics",
                expected_value=10982.0,
            )
        ],
        rag_cases=[
            RagRetrievalCase(
                case_id="tmp_rag_1",
                description="Temp margin search check",
                query="What drove net interest margin?",
                expected_filename_substring="cba_fy26.pdf",
                expected_any_keywords=["margin", "funding"],
            )
        ],
    )

    report = runner.run_all()
    assert report.total_cases == 27  # 15 sql_guard + 1 gold + 1 rag + 10 dq
    assert report.total_passed == 27
    assert report.overall_pass_rate_pct == 100.0

    md = render_markdown_report(report)
    assert "# FinLake AI — Evaluation Scorecard" in md
    assert "all evaluation cases passed" in md