import shutil
from pathlib import Path

import pymupdf
import pytest

from finlake.ingestion.bronze_ingestor import BronzeIngestor


def _create_sample_pdf(path: Path, text: str) -> Path:
    """Helper to generate a tiny valid PDF on disk for testing."""
    with pymupdf.open() as doc:
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(50, 50, 550, 750), text)
        doc.save(path)
    return path


def test_ingest_digital_pdf_and_skip_duplicate(tmp_path: Path) -> None:
    pdf = _create_sample_pdf(
        tmp_path / "cba_fy26.pdf",
        "Commonwealth Bank FY26 Cash NPAT and Net Interest Margin summary. " * 6,
    )
    ingestor = BronzeIngestor(bronze_dir=tmp_path / "bronze")

    first = ingestor.ingest_file(pdf, source_name="unit_test")
    second = ingestor.ingest_file(pdf, source_name="unit_test")

    assert first.status == "ingested"
    assert first.page_count == 1
    assert first.needs_multimodal_ocr is False
    assert Path(first.stored_path).exists()

    assert second.status == "duplicate_skipped"
    assert second.document_id == first.document_id

    # Manifest must still contain only one entry
    manifest_lines = ingestor.manifest_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(manifest_lines) == 1


def test_renamed_duplicate_is_caught_by_content_hash(tmp_path: Path) -> None:
    original = _create_sample_pdf(tmp_path / "report_v1.pdf", "Revenue $100M " * 20)
    renamed = tmp_path / "report_FINAL_copy.pdf"
    shutil.copy2(original, renamed)

    ingestor = BronzeIngestor(bronze_dir=tmp_path / "bronze")
    first = ingestor.ingest_file(original)
    second = ingestor.ingest_file(renamed)

    assert first.status == "ingested"
    assert second.status == "duplicate_skipped"
    assert second.sha256_hash == first.sha256_hash


def test_low_text_pdf_flags_multimodal_ocr(tmp_path: Path) -> None:
    scanned_like_pdf = _create_sample_pdf(tmp_path / "scanned.pdf", text="")
    ingestor = BronzeIngestor(bronze_dir=tmp_path / "bronze")

    record = ingestor.ingest_file(scanned_like_pdf)

    assert record.status == "ingested"
    assert record.avg_chars_per_page == 0.0
    assert record.needs_multimodal_ocr is True


def test_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    ingestor = BronzeIngestor(bronze_dir=tmp_path / "bronze")
    with pytest.raises(FileNotFoundError):
        ingestor.ingest_file(tmp_path / "does_not_exist.pdf")