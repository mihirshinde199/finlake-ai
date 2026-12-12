import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from finlake.extraction.gemini_extractor import GeminiFinancialExtractor
from finlake.extraction.models import ExtractionEnvelope, QuarantinedDocument
from finlake.ingestion.models import BronzeDocumentRecord


class FakeFilesAPI:
    """Pretend Gemini Files API that tracks uploads and deletes locally."""

    def __init__(self) -> None:
        self.uploaded: list[str] = []
        self.deleted: list[str] = []

    def upload(self, file: str) -> SimpleNamespace:
        self.uploaded.append(file)
        return SimpleNamespace(
            uri="https://fake.gemini/files/doc-123",
            mime_type="application/pdf",
            name="files/doc-123",
        )

    def delete(self, name: str) -> None:
        self.deleted.append(name)


class FakeInteractionsAPI:
    """Pretend Gemini Interactions API with scripted responses or errors."""

    def __init__(self, responses: dict[str, str | Exception]) -> None:
        self.responses = responses
        self.calls: list[str] = []

    def create(self, model: str, **_kwargs: object) -> SimpleNamespace:
        self.calls.append(model)
        outcome = self.responses[model]
        if isinstance(outcome, Exception):
            raise outcome
        return SimpleNamespace(output_text=outcome)


class FakeGeminiClient:
    """Drop-in fake matching the exact client interface used by our extractor."""

    def __init__(self, responses: dict[str, str | Exception]) -> None:
        self.files = FakeFilesAPI()
        self.interactions = FakeInteractionsAPI(responses)


def _make_bronze_record(tmp_path: Path) -> BronzeDocumentRecord:
    pdf_file = tmp_path / "abc1234567890def.pdf"
    pdf_file.write_bytes(b"%PDF-1.4 fake test content")
    return BronzeDocumentRecord(
        document_id="abc1234567890def",
        sha256_hash="a" * 64,
        original_filename="cba_fy26.pdf",
        stored_path=str(pdf_file),
        file_extension=".pdf",
        file_size_bytes=26,
        page_count=1,
        avg_chars_per_page=500.0,
        needs_multimodal_ocr=False,
    )


def _valid_payload_json(currency: str = "AUD") -> str:
    return json.dumps(
        {
            "document_summary": "CBA reported solid FY26 cash earnings and capital ratios.",
            "metrics": [
                {
                    "entity_name": "Commonwealth Bank of Australia",
                    "reporting_period": "FY26",
                    "metric_name": "Cash NPAT",
                    "metric_value": 10.2,
                    "currency": currency,
                    "unit": "billions",
                    "page_number": 1,
                    "evidence_text": "Cash NPAT of $10.2 billion in FY26.",
                    "confidence": 0.96,
                }
            ],
        }
    )


def test_extract_document_success_and_cleans_up_file(tmp_path: Path) -> None:
    record = _make_bronze_record(tmp_path)
    fake_client = FakeGeminiClient({"gemini-primary": _valid_payload_json()})
    extractor = GeminiFinancialExtractor(
        primary_model="gemini-primary",
        fallback_model="gemini-backup",
        client=fake_client,
    )

    result = extractor.extract_document(record)

    assert isinstance(result, ExtractionEnvelope)
    assert result.document_id == record.document_id
    assert result.model_used == "gemini-primary"
    assert len(result.payload.metrics) == 1
    assert result.payload.metrics[0].metric_value == 10.2
    assert fake_client.files.deleted == ["files/doc-123"]


def test_invalid_currency_routes_to_quarantine(tmp_path: Path) -> None:
    record = _make_bronze_record(tmp_path)
    bad_json = _valid_payload_json(currency="Australian Dollars")
    fake_client = FakeGeminiClient({"gemini-primary": bad_json})
    extractor = GeminiFinancialExtractor(
        primary_model="gemini-primary",
        fallback_model="gemini-backup",
        client=fake_client,
    )

    result = extractor.extract_document(record)

    assert isinstance(result, QuarantinedDocument)
    assert result.error_type == "ValidationError"
    assert "Australian Dollars" in result.error_message
    assert fake_client.files.deleted == ["files/doc-123"]


def test_malformed_json_routes_to_quarantine(tmp_path: Path) -> None:
    record = _make_bronze_record(tmp_path)
    fake_client = FakeGeminiClient({"gemini-primary": "not valid json {{"})
    extractor = GeminiFinancialExtractor(
        primary_model="gemini-primary",
        fallback_model="gemini-backup",
        client=fake_client,
    )

    result = extractor.extract_document(record)

    assert isinstance(result, QuarantinedDocument)
    assert result.error_type == "ValidationError"
    assert result.raw_response_text == "not valid json {{"


def test_503_triggers_fallback_to_second_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Skip real waiting during retry backoff so the test finishes instantly
    monkeypatch.setattr("finlake.extraction.gemini_extractor.time.sleep", lambda _s: None)

    record = _make_bronze_record(tmp_path)
    fake_client = FakeGeminiClient(
        {
            "gemini-primary": RuntimeError("503 UNAVAILABLE"),
            "gemini-backup": _valid_payload_json(),
        }
    )
    extractor = GeminiFinancialExtractor(
        primary_model="gemini-primary",
        fallback_model="gemini-backup",
        client=fake_client,
    )

    result = extractor.extract_document(record)

    assert isinstance(result, ExtractionEnvelope)
    assert result.model_used == "gemini-backup"
    assert fake_client.interactions.calls == [
        "gemini-primary",
        "gemini-primary",
        "gemini-backup",
    ]