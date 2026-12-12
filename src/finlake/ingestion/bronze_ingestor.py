import hashlib
import json
import shutil
from pathlib import Path

import pymupdf

from finlake.ingestion.models import BronzeDocumentRecord

# Pages with fewer than this many selectable characters are likely scanned images
LOW_TEXT_THRESHOLD_CHARS = 150


class BronzeIngestor:
    """Idempotent raw document ingestor for the Bronze layer."""

    def __init__(self, bronze_dir: Path = Path("data/bronze")) -> None:
        self.bronze_dir = bronze_dir
        self.files_dir = bronze_dir / "files"
        self.manifest_path = bronze_dir / "manifest.jsonl"
        self.files_dir.mkdir(parents=True, exist_ok=True)

    def _compute_sha256(self, file_path: Path) -> str:
        """Stream file bytes in 64 KB chunks to compute a content hash safely."""
        hasher = hashlib.sha256()
        with file_path.open("rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                hasher.update(chunk)
        return hasher.hexdigest()

    def _load_existing_hashes(self) -> set[str]:
        """Load all previously ingested SHA-256 hashes from the manifest."""
        if not self.manifest_path.exists():
            return set()
        hashes: set[str] = set()
        with self.manifest_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    hashes.add(json.loads(line)["sha256_hash"])
        return hashes

    def _profile_pdf(self, pdf_path: Path) -> tuple[int, float, bool]:
        """Return (page_count, avg_chars_per_page, needs_multimodal_ocr)."""
        with pymupdf.open(pdf_path) as doc:
            page_count = len(doc)
            if page_count == 0:
                return 0, 0.0, True
            total_chars = sum(len(page.get_text("text").strip()) for page in doc)
            avg_chars = round(total_chars / page_count, 2)
            needs_ocr = avg_chars < LOW_TEXT_THRESHOLD_CHARS
            return page_count, avg_chars, needs_ocr

    def ingest_file(
        self, source_path: Path, source_name: str = "local"
    ) -> BronzeDocumentRecord:
        if not source_path.exists():
            raise FileNotFoundError(f"Source file not found: {source_path}")

        file_hash = self._compute_sha256(source_path)
        doc_id = file_hash[:16]
        ext = source_path.suffix.lower()
        target_path = self.files_dir / f"{doc_id}{ext}"

        if file_hash in self._load_existing_hashes():
            return BronzeDocumentRecord(
                document_id=doc_id,
                sha256_hash=file_hash,
                original_filename=source_path.name,
                stored_path=str(target_path),
                file_extension=ext,
                file_size_bytes=source_path.stat().st_size,
                page_count=0,
                avg_chars_per_page=0.0,
                needs_multimodal_ocr=False,
                source_name=source_name,
                status="duplicate_skipped",
            )

        # Copy untouched raw file into the Bronze archive
        shutil.copy2(source_path, target_path)

        page_count, avg_chars, needs_ocr = (
            self._profile_pdf(target_path) if ext == ".pdf" else (1, 0.0, False)
        )

        record = BronzeDocumentRecord(
            document_id=doc_id,
            sha256_hash=file_hash,
            original_filename=source_path.name,
            stored_path=str(target_path),
            file_extension=ext,
            file_size_bytes=target_path.stat().st_size,
            page_count=page_count,
            avg_chars_per_page=avg_chars,
            needs_multimodal_ocr=needs_ocr,
            source_name=source_name,
            status="ingested",
        )

        with self.manifest_path.open("a", encoding="utf-8") as f:
            f.write(record.model_dump_json() + "\n")

        return record