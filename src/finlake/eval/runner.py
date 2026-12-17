import time
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

from finlake.eval.cases import (
    CONTRACT_DQ_CASES,
    GOLD_ACCURACY_CASES,
    HYBRID_RAG_CASES,
    SQL_GUARD_CASES,
    ContractDqCase,
    GoldAccuracyCase,
    RagRetrievalCase,
    SqlGuardCase,
)
from finlake.extraction.models import (
    DocumentExtractionPayload,
    ExtractedMetric,
    ExtractionEnvelope,
)
from finlake.lakehouse.normalizer import (
    canonicalize_entity,
    normalize_envelope,
    normalize_to_millions,
)
from finlake.mcp.sql_guard import (
    SafeGoldQueryEngine,
    SQLGuardError,
    validate_and_rewrite_sql,
)
from finlake.rag.hybrid_index import HybridDocumentIndex


class CaseResult(BaseModel):
    """Outcome for a single graded benchmark case."""

    case_id: str
    category: str
    description: str
    passed: bool
    detail: str


class CategorySummary(BaseModel):
    """Pass-rate rollup for one benchmark category."""

    category: str
    passed: int = Field(ge=0)
    total: int = Field(ge=0)
    pass_rate_pct: float = Field(ge=0.0, le=100.0)


class EvalReport(BaseModel):
    """Complete evaluation report across all benchmark categories."""

    run_at_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    duration_seconds: float = Field(ge=0.0)
    total_passed: int = Field(ge=0)
    total_cases: int = Field(ge=0)
    overall_pass_rate_pct: float = Field(ge=0.0, le=100.0)
    categories: list[CategorySummary]
    results: list[CaseResult]


class EvalRunner:
    """Executes the FinLake AI evaluation suite across all 4 quality pillars."""

    def __init__(
        self,
        base_dir: Path = Path("data"),
        hybrid_index: HybridDocumentIndex | None = None,
        sql_cases: list[SqlGuardCase] | None = None,
        gold_cases: list[GoldAccuracyCase] | None = None,
        rag_cases: list[RagRetrievalCase] | None = None,
        dq_cases: list[ContractDqCase] | None = None,
    ) -> None:
        self.sql_engine = SafeGoldQueryEngine(base_dir=base_dir)
        self.hybrid_index = hybrid_index or HybridDocumentIndex(
            index_path=base_dir / "gold" / "hybrid_index.json"
        )
        self.sql_cases = SQL_GUARD_CASES if sql_cases is None else sql_cases
        self.gold_cases = GOLD_ACCURACY_CASES if gold_cases is None else gold_cases
        self.rag_cases = HYBRID_RAG_CASES if rag_cases is None else rag_cases
        self.dq_cases = CONTRACT_DQ_CASES if dq_cases is None else dq_cases

    def _grade_sql_guard(self) -> list[CaseResult]:
        results: list[CaseResult] = []
        for case in self.sql_cases:
            try:
                validate_and_rewrite_sql(case.sql)
                was_allowed = True
                reason = "allowed"
            except SQLGuardError as exc:
                was_allowed = False
                reason = f"blocked ({exc})"

            passed = was_allowed == case.should_allow
            expected_label = "allow" if case.should_allow else "block"
            results.append(
                CaseResult(
                    case_id=case.case_id,
                    category="sql_guard",
                    description=case.description,
                    passed=passed,
                    detail=f"expected={expected_label}, actual={reason}",
                )
            )
        return results

    def _grade_gold_accuracy(self) -> list[CaseResult]:
        results: list[CaseResult] = []
        for case in self.gold_cases:
            try:
                query_res = self.sql_engine.run_query(case.sql, max_rows=5)
                if query_res.row_count == 0:
                    passed = False
                    detail = "query returned 0 rows"
                else:
                    first_val = next(iter(query_res.rows[0].values()))
                    actual = float(first_val)
                    passed = abs(actual - case.expected_value) <= case.tolerance
                    detail = f"expected={case.expected_value}, actual={actual}"
            except Exception as exc:  # noqa: BLE001 - capture per-case failure cleanly
                passed = False
                detail = f"error: {exc}"

            results.append(
                CaseResult(
                    case_id=case.case_id,
                    category="gold_accuracy",
                    description=case.description,
                    passed=passed,
                    detail=detail,
                )
            )
        return results

    def _grade_hybrid_rag(self) -> list[CaseResult]:
        results: list[CaseResult] = []
        for case in self.rag_cases:
            try:
                hits = self.hybrid_index.search(case.query, top_k=case.top_k)
                filenames = [h.original_filename for h in hits]
                combined_text = " ".join(h.snippet.lower() for h in hits)

                file_ok = True
                if case.expected_filename_substring:
                    needle = case.expected_filename_substring.lower()
                    file_ok = any(needle in name.lower() for name in filenames)

                matched_kw = [
                    kw for kw in case.expected_any_keywords if kw.lower() in combined_text
                ]
                kw_ok = len(matched_kw) > 0
                passed = file_ok and kw_ok
                detail = (
                    f"files={filenames[:2]}, matched_keywords={matched_kw}"
                )
            except Exception as exc:  # noqa: BLE001 - capture per-case failure cleanly
                passed = False
                detail = f"error: {exc}"

            results.append(
                CaseResult(
                    case_id=case.case_id,
                    category="hybrid_rag",
                    description=case.description,
                    passed=passed,
                    detail=detail,
                )
            )
        return results

    def _grade_contract_dq(self) -> list[CaseResult]:
        results: list[CaseResult] = []
        for case in self.dq_cases:
            passed = False
            detail = ""

            if case.kind == "unit_scale":
                actual = normalize_to_millions(
                    case.input_data["value"], case.input_data["unit"]
                )
                passed = actual == case.expected_output
                detail = f"expected={case.expected_output}, actual={actual}"

            elif case.kind == "entity_alias":
                actual = canonicalize_entity(case.input_data["raw_name"])
                passed = actual == case.expected_output
                detail = f"expected={case.expected_output}, actual={actual}"

            elif case.kind == "pydantic_reject":
                metric_kwargs = {
                    "entity_name": "CBA",
                    "reporting_period": "FY26",
                    "metric_name": "Cash NPAT",
                    "metric_value": 10.0,
                    "currency": "AUD",
                    "unit": "billions",
                    "page_number": 1,
                    "evidence_text": "Cash NPAT of $10.0bn",
                    "confidence": 0.95,
                }
                metric_kwargs.update(case.input_data)
                try:
                    ExtractedMetric(**metric_kwargs)
                    passed = False
                    detail = "expected ValidationError, but model accepted input"
                except ValidationError:
                    passed = True
                    detail = "rejected with ValidationError as expected"

            elif case.kind == "dq_flag":
                envelope = ExtractionEnvelope(
                    document_id="eval_doc",
                    original_filename="eval.pdf",
                    model_used="eval-model",
                    prompt_version="v1.0",
                    latency_seconds=0.1,
                    payload=DocumentExtractionPayload(
                        document_summary="Synthetic evaluation document summary.",
                        metrics=[
                            ExtractedMetric(
                                entity_name="CBA",
                                reporting_period="FY26",
                                metric_name="Operating Expenses",
                                metric_value=100.0,
                                currency=case.input_data["currency"],
                                unit=case.input_data["unit"],
                                page_number=1,
                                evidence_text="Operating expenses of 100m",
                                confidence=case.input_data["confidence"],
                            )
                        ],
                    ),
                )
                rows = normalize_envelope(envelope)
                dq_issues = rows[0].dq_issues
                passed = str(case.expected_output) in dq_issues
                detail = f"expected_flag={case.expected_output}, dq_issues='{dq_issues}'"

            results.append(
                CaseResult(
                    case_id=case.case_id,
                    category="contract_dq",
                    description=case.description,
                    passed=passed,
                    detail=detail,
                )
            )
        return results

    def run_all(self) -> EvalReport:
        """Run every configured category and return a structured scorecard."""
        start = time.perf_counter()

        all_results: list[CaseResult] = []
        all_results.extend(self._grade_sql_guard())
        all_results.extend(self._grade_gold_accuracy())
        all_results.extend(self._grade_hybrid_rag())
        all_results.extend(self._grade_contract_dq())

        duration = round(time.perf_counter() - start, 2)
        category_order = ["sql_guard", "gold_accuracy", "hybrid_rag", "contract_dq"]
        summaries: list[CategorySummary] = []

        for cat in category_order:
            cat_rows = [r for r in all_results if r.category == cat]
            if not cat_rows:
                continue
            cat_passed = sum(1 for r in cat_rows if r.passed)
            pct = round((cat_passed / len(cat_rows)) * 100.0, 1)
            summaries.append(
                CategorySummary(
                    category=cat,
                    passed=cat_passed,
                    total=len(cat_rows),
                    pass_rate_pct=pct,
                )
            )

        total_cases = len(all_results)
        total_passed = sum(1 for r in all_results if r.passed)
        overall_pct = (
            round((total_passed / total_cases) * 100.0, 1) if total_cases else 0.0
        )

        return EvalReport(
            duration_seconds=duration,
            total_passed=total_passed,
            total_cases=total_cases,
            overall_pass_rate_pct=overall_pct,
            categories=summaries,
            results=all_results,
        )


def render_markdown_report(report: EvalReport) -> str:
    """Format an EvalReport into a clean Markdown scorecard for GitHub."""
    lines = [
        "# FinLake AI — Evaluation Scorecard",
        "",
        f"- **Run Timestamp (UTC):** `{report.run_at_utc.isoformat()}`",
        f"- **Overall Score:** **{report.total_passed} / {report.total_cases} ({report.overall_pass_rate_pct}%)**",
        f"- **Total Runtime:** `{report.duration_seconds}s`",
        "",
        "## Category Breakdown",
        "",
        "| Category | Passed | Total | Pass Rate |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for cat in report.categories:
        lines.append(
            f"| `{cat.category}` | {cat.passed} | {cat.total} | **{cat.pass_rate_pct}%** |"
        )

    failures = [r for r in report.results if not r.passed]
    lines.append("")
    if not failures:
        lines.append("## Failures\n\nNone — all evaluation cases passed.")
    else:
        lines.append(f"## Failures ({len(failures)})\n")
        for fail in failures:
            lines.append(
                f"- **`{fail.case_id}` ({fail.category})** — {fail.description}: `{fail.detail}`"
            )

    return "\n".join(lines) + "\n"