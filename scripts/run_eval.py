from pathlib import Path

from finlake.eval.runner import EvalRunner, render_markdown_report


def main() -> None:
    runner = EvalRunner()
    report = runner.run_all()
    markdown = render_markdown_report(report)

    report_path = Path("reports/eval_summary.md")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(markdown, encoding="utf-8")

    print(markdown)
    print(f"[SAVED] Scorecard written to {report_path}")


if __name__ == "__main__":
    main()