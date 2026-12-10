from datetime import datetime, timezone
from typing import Literal
from pydantic import BaseModel, Field


class BronzeDocumentRecord(BaseModel):
    """Metadata contract for every raw document entering the Bronze layer."""

    # 1. Identity & Deduplication
    document_id: str = Field(description="First 16 characters of the SHA-256 hash")
    sha256_hash: str

    # 2. File Location & Size
    original_filename: str
    stored_path: str
    file_extension: str
    file_size_bytes: int = Field(ge=0)

    # 3. PDF Profiling (Decides how Step 3 parses this file)
    page_count: int = Field(ge=0)
    avg_chars_per_page: float = Field(ge=0.0)
    needs_multimodal_ocr: bool = Field(
        description="True when text density is too low (scanned PDF) and requires Gemini vision"
    )

    # 4. Audit Trail (Always stamped by Python, never by the LLM)
    source_name: str = Field(default="local")
    ingested_at_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    status: Literal["ingested", "duplicate_skipped"] = "ingested"