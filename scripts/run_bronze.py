from pathlib import Path

from finlake.ingestion.bronze_ingestor import BronzeIngestor


def main() -> None:
    landing_dir = Path("data/landing")
    landing_dir.mkdir(parents=True, exist_ok=True)

    pdf_files = sorted(landing_dir.glob("*.pdf"))
    if not pdf_files:
        print(f"Drop the 2 financial PDFs into {landing_dir.resolve()} and re-run.")
        return

    ingestor = BronzeIngestor()
    for pdf in pdf_files:
        record = ingestor.ingest_file(pdf, source_name="asx_financial_results")
        print(
            f"[{record.status.upper()}] {record.original_filename} "
            f"-> id={record.document_id} | pages={record.page_count} "
            f"| avg_chars/pg={record.avg_chars_per_page} "
            f"| needs_ocr={record.needs_multimodal_ocr}"
        )


if __name__ == "__main__":
    main()