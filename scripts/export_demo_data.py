import shutil
from pathlib import Path


def main() -> None:
    src_gold = Path("data/gold")
    dst_gold = Path("demo_data/gold")

    if not src_gold.exists():
        raise FileNotFoundError(
            "data/gold not found. Run scripts/run_lakehouse.py and "
            "scripts/build_hybrid_index.py first."
        )

    if dst_gold.exists():
        shutil.rmtree(dst_gold)

    shutil.copytree(src_gold, dst_gold)

    total_kb = (
        sum(p.stat().st_size for p in dst_gold.rglob("*") if p.is_file()) / 1024
    )
    print(f"[EXPORTED] Copied {src_gold} -> {dst_gold} ({total_kb:.1f} KB)")


if __name__ == "__main__":
    main()