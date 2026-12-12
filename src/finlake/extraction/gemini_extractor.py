import logging
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import errors
from pydantic import ValidationError

from finlake.extraction.models import (
    DocumentExtractionPayload,
    ExtractionEnvelope,
    QuarantinedDocument,
)
from finlake.ingestion.models import BronzeDocumentRecord

load_dotenv()
logger = logging.getLogger(__name__)

EXTRACTION_PROMPT = """
You are a financial data extraction engine. Analyze the attached financial report PDF
and extract up to 15 key headline financial metrics (such as Cash NPAT, Statutory NPAT,
Operating Income/Revenue, Net Interest Margin, Cost-to-Income Ratio, CET1 Ratio,
Return on Equity, and Dividend per Share).

Strict rules:
1. Extract ONLY figures explicitly printed in the PDF. Never calculate or guess values.
2. For monetary metrics, use the 3-letter ISO currency code (e.g., AUD, USD).
3. For percentages, ratios, or basis points (unit='percent' or 'bps'), set currency='NONE'.
4. Provide the exact 1-indexed page_number and a short verbatim evidence_text quote
   copied directly from that page proving the number.
""".strip()


class GeminiFinancialExtractor:
    """Extracts structured financial metrics from Bronze PDFs with quarantine handling."""

    def __init__(
        self,
        primary_model: str | None = None,
        fallback_model: str | None = None,
        prompt_version: str = "v1.0",
        client: genai.Client | None = None,
    ) -> None:
        self.models = [
            primary_model or os.getenv("GEMINI_MODEL", "gemini-4-hydrogen"),
            fallback_model or os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite"),
        ]
        self.prompt_version = prompt_version
        self.client = client or genai.Client()

    def _generate_json_with_fallback(
        self, file_uri: str, mime_type: str
    ) -> tuple[str, str]:
        """Call Gemini with retry + fallback. Returns (raw_json_text, model_used)."""
        last_error: Exception | None = None

        for model_name in self.models:
            for attempt in range(1, 3):
                try:
                    interaction = self.client.interactions.create(
                        model=model_name,
                        input=[
                            {
                                "type": "document",
                                "uri": file_uri,
                                "mime_type": mime_type,
                            },
                            {"type": "text", "text": EXTRACTION_PROMPT},
                        ],
                        response_format={
                            "type": "text",
                            "mime_type": "application/json",
                            "schema": DocumentExtractionPayload.model_json_schema(),
                        },
                    )
                    return interaction.output_text, model_name
                except Exception as exc:
                    last_error = exc
                    err_text = str(exc).upper()
                    if "503" in err_text or "UNAVAILABLE" in err_text or "429" in err_text:
                        wait_s = 2**attempt
                        logger.warning(
                            "%s busy (attempt %d). Retrying in %ds...",
                            model_name,
                            attempt,
                            wait_s,
                        )
                        time.sleep(wait_s)
                    else:
                        raise
            logger.info("Falling back from %s to next model...", model_name)

        raise RuntimeError(f"All Gemini models failed: {last_error}")

    def extract_document(
        self, bronze_record: BronzeDocumentRecord
    ) -> ExtractionEnvelope | QuarantinedDocument:
        """Upload a Bronze PDF, extract metrics, and return valid envelope or quarantine."""
        pdf_path = Path(bronze_record.stored_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"Bronze file missing: {pdf_path}")

        start_time = time.perf_counter()
        uploaded = self.client.files.upload(file=str(pdf_path))
        model_used = self.models[0]
        raw_text: str | None = None

        try:
            raw_text, model_used = self._generate_json_with_fallback(
                file_uri=uploaded.uri,
                mime_type=uploaded.mime_type or "application/pdf",
            )
            payload = DocumentExtractionPayload.model_validate_json(raw_text)
            latency = round(time.perf_counter() - start_time, 2)

            return ExtractionEnvelope(
                document_id=bronze_record.document_id,
                original_filename=bronze_record.original_filename,
                model_used=model_used,
                prompt_version=self.prompt_version,
                latency_seconds=latency,
                payload=payload,
            )
        except ValidationError as exc:
            return QuarantinedDocument(
                document_id=bronze_record.document_id,
                original_filename=bronze_record.original_filename,
                model_used=model_used,
                prompt_version=self.prompt_version,
                error_type="ValidationError",
                error_message=str(exc),
                raw_response_text=raw_text,
            )
        except Exception as exc:  # noqa: BLE001 - dead-letter boundary isolates bad PDFs
            logger.warning("Quarantining %s due to %s", bronze_record.document_id, exc)
            return QuarantinedDocument(
                document_id=bronze_record.document_id,
                original_filename=bronze_record.original_filename,
                model_used=model_used,
                prompt_version=self.prompt_version,
                error_type=type(exc).__name__,
                error_message=str(exc),
                raw_response_text=raw_text,
            )
        finally:
            try:
                self.client.files.delete(name=uploaded.name)
            except (errors.APIError, OSError) as exc:
                logger.warning("Failed to delete temp Gemini file %s: %s", uploaded.name, exc)