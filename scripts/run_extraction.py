import logging
from pathlib import Path

from finlake.extraction.gemini_extractor import GeminiFinancialExtractor
from finlake.extraction.models import ExtractionEnvelope
from finlake.ingestion.models import BronzeDocumentRecord

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")


def main() -> None:
    manifest_path = Path("data/bronze/manifest.jsonl")
    if not manifest_path.exists():
        print("No Bronze manifest found. Run scripts/run_bronze.py first.")
        return

    extracted_dir = Path("data/silver/extracted")
    quarantine_dir = Path("data/quarantine")
    extracted_dir.mkdir(parents=True, exist_ok=True)
    quarantine_dir.mkdir(parents=True, exist_ok=True)

    extractor = GeminiFinancialExtractor()

    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue

        bronze_record = BronzeDocumentRecord.model_validate_json(line)
        output_file = extracted_dir / f"{bronze_record.document_id}.json"

        if output_file.exists():
            print(f"[SKIPPED] Already extracted: {bronze_record.original_filename}")
            continue

        print(f"[EXTRACTING] {bronze_record.original_filename} ({bronze_record.page_count} pages)...")
        result = extractor.extract_document(bronze_record)

        if isinstance(result, ExtractionEnvelope):
            output_file.write_text(result.model_dump_json(indent=2), encoding="utf-8")
            print(
                f"  -> [OK] Extracted {len(result.payload.metrics)} metrics "
                f"in {result.latency_seconds}s using {result.model_used}"
            )
            for metric in result.payload.metrics[:3]:
                print(
                    f"     • {metric.entity_name} | {metric.reporting_period} | "
                    f"{metric.metric_name}: {metric.metric_value} {metric.unit} "
                    f"({metric.currency}) [p.{metric.page_number}]"
                )
        else:
            q_file = quarantine_dir / f"{bronze_record.document_id}.json"
            q_file.write_text(result.model_dump_json(indent=2), encoding="utf-8")
            print(f"  -> [QUARANTINED] {result.error_type}: {result.error_message[:120]}")


if __name__ == "__main__":
    main()