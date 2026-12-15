import json
from pathlib import Path
from types import SimpleNamespace

from deltalake import DeltaTable

from finlake.extraction.models import (
    DocumentExtractionPayload,
    ExtractedMetric,
    ExtractionEnvelope,
    QuarantinedDocument,
)
from finlake.lakehouse.delta_store import DeltaLakeStore
from finlake.lakehouse.dq_triage import DataQualityTriageAgent
from finlake.lakehouse.normalizer import normalize_envelope


def _make_sample_envelope() -> ExtractionEnvelope:
    return ExtractionEnvelope(
        document_id="doc1234567890abc",
        original_filename="cba_fy26.pdf",
        model_used="gemini-3.5-flash-lite",
        prompt_version="v1.0",
        latency_seconds=1.2,
        payload=DocumentExtractionPayload(
            document_summary="CBA FY26 financial highlights summary.",
            metrics=[
                # Duplicate metric (lower confidence) — should be dropped in favor of 0.98
                ExtractedMetric(
                    entity_name="CBA",
                    reporting_period="fy26",
                    metric_name="Cash NPAT",
                    metric_value=10.5,
                    currency="AUD",
                    unit="billions",
                    page_number=1,
                    evidence_text="Cash NPAT approx $10.5bn",
                    confidence=0.80,
                ),
                ExtractedMetric(
                    entity_name="Commonwealth Bank",
                    reporting_period="FY26",
                    metric_name="Cash NPAT",
                    metric_value=10.982,
                    currency="AUD",
                    unit="billions",
                    page_number=2,
                    evidence_text="Cash NPAT of $10.982bn",
                    confidence=0.98,
                ),
                # Per-share metric — normalized_value_millions must be None
                ExtractedMetric(
                    entity_name="CBA",
                    reporting_period="FY26",
                    metric_name="Dividend per share",
                    metric_value=5.05,
                    currency="AUD",
                    unit="units",
                    page_number=1,
                    evidence_text="Final dividend of $5.05 per share",
                    confidence=0.99,
                ),
                # Bad data: low confidence + missing currency on monetary metric -> warning
                ExtractedMetric(
                    entity_name="CBA",
                    reporting_period="FY26",
                    metric_name="Operating Expenses",
                    metric_value=13755.0,
                    currency="NONE",
                    unit="millions",
                    page_number=3,
                    evidence_text="Operating expenses 13,755m",
                    confidence=0.60,
                ),
            ],
        ),
    )


def test_normalizer_scales_units_deduplicates_and_flags_dq() -> None:
    rows = normalize_envelope(_make_sample_envelope())
    by_slug = {r.metric_slug: r for r in rows}

    assert len(rows) == 3  # Duplicate Cash NPAT collapsed into 1 row

    npat = by_slug["cash_npat"]
    assert npat.entity_name == "Commonwealth Bank of Australia"
    assert npat.normalized_value_millions == 10982.0
    assert npat.confidence == 0.98
    assert npat.dq_status == "passed"

    dps = by_slug["dividend_per_share"]
    assert dps.normalized_value_millions is None
    assert dps.dq_status == "passed"

    opex = by_slug["operating_expenses"]
    assert opex.dq_status == "warning"
    assert "LOW_CONFIDENCE" in opex.dq_issues
    assert "MISSING_MONETARY_CURRENCY" in opex.dq_issues


def test_delta_store_idempotent_merge_and_gold_filtering(tmp_path: Path) -> None:
    rows = normalize_envelope(_make_sample_envelope())
    store = DeltaLakeStore(base_dir=tmp_path)

    run1 = store.upsert_silver(rows)
    run2 = store.upsert_silver(rows)

    assert run1 == {"version": 0, "total_rows": 3}
    assert run2 == {"version": 1, "total_rows": 3}

    gold_stats = store.build_gold_tables()
    # 2 passed rows in Gold metrics; 1 warning row excluded
    assert gold_stats["gold_metrics_rows"] == 2
    assert gold_stats["gold_summary_rows"] == 1

    summary = DeltaTable(str(store.gold_summary_path)).to_pyarrow_table(
        engine="datafusion"
    ).to_pylist()[0]
    assert summary["total_metrics"] == 3
    assert int(summary["passed_metrics"]) == 2
    assert int(summary["flagged_metrics"]) == 1


def test_dq_triage_skips_llm_when_batch_is_healthy(tmp_path: Path) -> None:
    passed_rows = [r for r in normalize_envelope(_make_sample_envelope()) if r.dq_status == "passed"]

    class ShouldNotBeCalledClient:
        @property
        def interactions(self) -> object:
            raise AssertionError("Gemini API must not be called when there are no anomalies!")

    agent = DataQualityTriageAgent(client=ShouldNotBeCalledClient())
    report = agent.triage(passed_rows, quarantine_dir=tmp_path / "empty_quarantine")

    assert report.status == "healthy"
    assert report.model_used is None
    assert report.finding is None


def test_dq_triage_diagnoses_flagged_rows_and_quarantine(tmp_path: Path) -> None:
    rows = normalize_envelope(_make_sample_envelope())
    q_dir = tmp_path / "quarantine"
    q_dir.mkdir()
    q_doc = QuarantinedDocument(
        document_id="bad0001",
        original_filename="corrupt_scan.pdf",
        model_used="gemini-3.5-flash-lite",
        prompt_version="v1.0",
        error_type="ValidationError",
        error_message="Currency must be a 3-letter ISO code",
    )
    (q_dir / "bad0001.json").write_text(q_doc.model_dump_json(), encoding="utf-8")

    fake_finding = json.dumps(
        {
            "severity": "medium",
            "root_cause_category": "unit_or_currency_drift",
            "diagnosis": "Monetary rows arrived with currency='NONE' and invalid ISO text.",
            "recommended_fix": "Tighten extraction prompt to enforce ISO-4217 currency on monetary units.",
        }
    )

    class FakeClient:
        def __init__(self) -> None:
            self.interactions = SimpleNamespace(
                create=lambda **_kwargs: SimpleNamespace(output_text=fake_finding)
            )

    agent = DataQualityTriageAgent(model="gemini-test", client=FakeClient())
    report = agent.triage(rows, quarantine_dir=q_dir)

    assert report.status == "action_required"
    assert report.flagged_silver_count == 1
    assert report.quarantined_doc_count == 1
    assert report.finding is not None
    assert report.finding.root_cause_category == "unit_or_currency_drift"