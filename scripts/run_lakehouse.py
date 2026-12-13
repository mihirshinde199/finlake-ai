from pathlib import Path

from deltalake import DeltaTable

from finlake.lakehouse.delta_store import DeltaLakeStore
from finlake.lakehouse.normalizer import load_and_normalize_dir


def main() -> None:
    extracted_dir = Path("data/silver/extracted")
    rows = load_and_normalize_dir(extracted_dir)
    if not rows:
        print("No extracted JSON files found. Run scripts/run_extraction.py first.")
        return

    store = DeltaLakeStore()
    silver_stats = store.upsert_silver(rows)
    gold_stats = store.build_gold_tables()

    print(
        f"[SILVER] Delta version={silver_stats['version']} | "
        f"rows={silver_stats['total_rows']}"
    )
    print(
        f"[GOLD]   gold_financial_metrics={gold_stats['gold_metrics_rows']} rows | "
        f"gold_entity_summary={gold_stats['gold_summary_rows']} rows"
    )

    summary_table = DeltaTable(str(store.gold_summary_path)).to_pyarrow_table(engine="datafusion")
    print("\n--- Gold Entity Summary ---")
    for row in summary_table.to_pylist():
        print(row)


if __name__ == "__main__":
    main()