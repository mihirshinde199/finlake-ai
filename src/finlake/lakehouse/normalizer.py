import hashlib
import re
from pathlib import Path

from pydantic import BaseModel

from finlake.extraction.models import ExtractionEnvelope

UNIT_TO_MILLIONS: dict[str, float] = {
    "billions": 1_000.0,
    "millions": 1.0,
    "thousands": 0.001,
}

ENTITY_ALIASES: dict[str, str] = {
    "cba": "Commonwealth Bank of Australia",
    "commonwealth bank": "Commonwealth Bank of Australia",
    "commonwealth bank of australia": "Commonwealth Bank of Australia",
    "nab": "National Australia Bank",
    "national australia bank": "National Australia Bank",
    "national australia bank limited": "National Australia Bank",
    "anz": "ANZ Group Holdings",
    "westpac": "Westpac Banking Corporation",
}

LOW_CONFIDENCE_THRESHOLD = 0.75


class SilverMetricRow(BaseModel):
    """Flat, normalized row ready to be upserted into the Silver Delta table."""

    record_key: str
    document_id: str
    original_filename: str
    entity_name: str
    reporting_period: str
    metric_name: str
    metric_slug: str
    raw_value: float
    unit: str
    currency: str
    normalized_value_millions: float | None
    page_number: int
    evidence_text: str
    confidence: float
    model_used: str
    prompt_version: str
    extracted_at_utc: str
    dq_status: str
    dq_issues: str


def canonicalize_entity(raw_name: str) -> str:
    cleaned = re.sub(r"\s+", " ", raw_name.strip())
    return ENTITY_ALIASES.get(cleaned.lower(), cleaned)


def slugify_metric(metric_name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", metric_name.strip().lower()).strip("_")
    return slug or "unknown_metric"


def normalize_to_millions(value: float, unit: str) -> float | None:
    multiplier = UNIT_TO_MILLIONS.get(unit)
    if multiplier is None:
        return None
    return round(value * multiplier, 6)


def build_record_key(
    document_id: str, entity_name: str, reporting_period: str, metric_slug: str
) -> str:
    """Deterministic primary key for idempotent Delta Lake MERGE upserts."""
    raw_key = f"{document_id}|{entity_name.lower()}|{reporting_period.strip().upper()}|{metric_slug}"
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:20]


def normalize_envelope(envelope: ExtractionEnvelope) -> list[SilverMetricRow]:
    """Flatten, normalize, quality-check, and deduplicate metrics for one document."""
    deduped: dict[str, SilverMetricRow] = {}

    for metric in envelope.payload.metrics:
        entity = canonicalize_entity(metric.entity_name)
        period = metric.reporting_period.strip().upper()
        slug = slugify_metric(metric.metric_name)
        key = build_record_key(envelope.document_id, entity, period, slug)

        issues: list[str] = []
        if metric.confidence < LOW_CONFIDENCE_THRESHOLD:
            issues.append("LOW_CONFIDENCE")
        if metric.unit == "percent" and not (-100.0 <= metric.metric_value <= 200.0):
            issues.append("OUT_OF_RANGE_PERCENT")
        if metric.unit in UNIT_TO_MILLIONS and metric.currency == "NONE":
            issues.append("MISSING_MONETARY_CURRENCY")

        row = SilverMetricRow(
            record_key=key,
            document_id=envelope.document_id,
            original_filename=envelope.original_filename,
            entity_name=entity,
            reporting_period=period,
            metric_name=metric.metric_name.strip(),
            metric_slug=slug,
            raw_value=metric.metric_value,
            unit=metric.unit,
            currency=metric.currency,
            normalized_value_millions=normalize_to_millions(
                metric.metric_value, metric.unit
            ),
            page_number=metric.page_number,
            evidence_text=metric.evidence_text.strip(),
            confidence=metric.confidence,
            model_used=envelope.model_used,
            prompt_version=envelope.prompt_version,
            extracted_at_utc=envelope.extracted_at_utc.isoformat(),
            dq_status="warning" if issues else "passed",
            dq_issues=",".join(issues),
        )

        # Prevent Delta MERGE duplicate-key crashes by keeping highest-confidence row
        existing = deduped.get(key)
        if existing is None or row.confidence > existing.confidence:
            deduped[key] = row

    return list(deduped.values())


def load_and_normalize_dir(extracted_dir: Path) -> list[SilverMetricRow]:
    """Load all extracted JSON envelopes from disk and return normalized Silver rows."""
    rows: list[SilverMetricRow] = []
    for json_file in sorted(extracted_dir.glob("*.json")):
        envelope = ExtractionEnvelope.model_validate_json(
            json_file.read_text(encoding="utf-8")
        )
        rows.extend(normalize_envelope(envelope))
    return rows