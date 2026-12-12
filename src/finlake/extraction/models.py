from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

# --- Layer 1: Schemas sent to Gemini (ONLY facts read from the PDF) ---


class ExtractedMetric(BaseModel):
    """Single financial figure extracted from a report with source proof."""

    entity_name: str = Field(min_length=1, description="Company or bank name")
    reporting_period: str = Field(
        min_length=2, description="Period label, e.g., FY26 or 1H26"
    )
    metric_name: str = Field(
        min_length=2, description="Metric name, e.g., Cash NPAT, Net Interest Margin"
    )
    metric_value: float = Field(description="Numeric value as reported")
    currency: str = Field(
        description="3-letter ISO currency code (e.g., AUD, USD) or NONE for ratios"
    )
    unit: Literal["units", "thousands", "millions", "billions", "percent", "bps"]
    page_number: int = Field(ge=1, description="1-indexed PDF page number")
    evidence_text: str = Field(
        min_length=5,
        description="Short verbatim snippet from the PDF proving this figure",
    )
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("currency")
    @classmethod
    def normalize_currency(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if cleaned == "NONE":
            return cleaned
        if len(cleaned) != 3 or not cleaned.isalpha():
            raise ValueError(
                f"Currency must be a 3-letter ISO code or 'NONE', got '{value}'"
            )
        return cleaned


class DocumentExtractionPayload(BaseModel):
    """Top-level JSON structure Gemini returns for one financial document."""

    document_summary: str = Field(
        min_length=10, description="2-sentence executive summary of the filing"
    )
    metrics: list[ExtractedMetric] = Field(default_factory=list)


# --- Layer 2: Schemas stamped by Python (Audit trail & Quarantine) ---


class ExtractionEnvelope(BaseModel):
    """Validated extraction output enriched with deterministic pipeline metadata."""

    document_id: str
    original_filename: str
    model_used: str
    prompt_version: str
    extracted_at_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    latency_seconds: float = Field(ge=0.0)
    payload: DocumentExtractionPayload


class QuarantinedDocument(BaseModel):
    """Dead-letter record written whenever Gemini output fails validation."""

    document_id: str
    original_filename: str
    model_used: str
    prompt_version: str
    failed_at_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    error_type: str
    error_message: str
    raw_response_text: str | None = None