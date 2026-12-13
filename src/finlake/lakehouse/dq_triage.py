import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel, Field

from finlake.extraction.models import QuarantinedDocument
from finlake.lakehouse.normalizer import SilverMetricRow

load_dotenv()

TRIAGE_PROMPT = """
You are a Senior Data Platform & Financial Data Quality Engineer.
Inspect the flagged Silver metrics and quarantined documents below and diagnose
the root cause of the pipeline anomalies.

Return a concise, actionable engineering triage report. Focus on concrete fixes
(prompt rule adjustments, Pydantic schema updates, unit normalization, or source OCR issues).
""".strip()


class TriageFinding(BaseModel):
    """Structured diagnosis produced by Gemini when anomalies exist."""

    severity: Literal["low", "medium", "high"]
    root_cause_category: Literal[
        "schema_violation",
        "unit_or_currency_drift",
        "ocr_or_extraction_noise",
        "source_document_error",
        "other",
    ]
    diagnosis: str = Field(min_length=10)
    recommended_fix: str = Field(min_length=10)


class DataQualityTriageReport(BaseModel):
    """Audit envelope combining deterministic counts with optional AI diagnosis."""

    checked_at_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    flagged_silver_count: int = Field(ge=0)
    quarantined_doc_count: int = Field(ge=0)
    status: Literal["healthy", "action_required"]
    model_used: str | None = None
    finding: TriageFinding | None = None


class DataQualityTriageAgent:
    """Diagnoses Silver DQ warnings and Quarantine failures using Gemini."""

    def __init__(
        self,
        model: str | None = None,
        client: genai.Client | None = None,
    ) -> None:
        self.model = model or os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite")
        self.client = client

    def _get_client(self) -> genai.Client:
        if self.client is None:
            self.client = genai.Client()
        return self.client

    def triage(
        self,
        silver_rows: list[SilverMetricRow],
        quarantine_dir: Path = Path("data/quarantine"),
    ) -> DataQualityTriageReport:
        flagged = [r for r in silver_rows if r.dq_status != "passed"]
        quarantined: list[QuarantinedDocument] = []

        if quarantine_dir.exists():
            for q_file in sorted(quarantine_dir.glob("*.json")):
                quarantined.append(
                    QuarantinedDocument.model_validate_json(
                        q_file.read_text(encoding="utf-8")
                    )
                )

        # Short-circuit: zero anomalies -> zero LLM tokens spent
        if not flagged and not quarantined:
            return DataQualityTriageReport(
                flagged_silver_count=0,
                quarantined_doc_count=0,
                status="healthy",
            )

        anomaly_context = {
            "flagged_silver_rows": [
                {
                    "entity": r.entity_name,
                    "metric": r.metric_name,
                    "raw_value": r.raw_value,
                    "unit": r.unit,
                    "currency": r.currency,
                    "confidence": r.confidence,
                    "dq_issues": r.dq_issues,
                }
                for r in flagged[:10]
            ],
            "quarantined_documents": [
                {
                    "filename": q.original_filename,
                    "error_type": q.error_type,
                    "error_message": q.error_message[:300],
                }
                for q in quarantined[:5]
            ],
        }

        client = self._get_client()
        interaction = client.interactions.create(
            model=self.model,
            input=f"{TRIAGE_PROMPT}\n\nANOMALIES JSON:\n{json.dumps(anomaly_context, indent=2)}",
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": TriageFinding.model_json_schema(),
            },
        )
        finding = TriageFinding.model_validate_json(interaction.output_text)

        return DataQualityTriageReport(
            flagged_silver_count=len(flagged),
            quarantined_doc_count=len(quarantined),
            status="action_required",
            model_used=self.model,
            finding=finding,
        )