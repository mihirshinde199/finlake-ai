from typing import Any, Literal

from pydantic import BaseModel, Field


class SqlGuardCase(BaseModel):
    """Test case verifying whether a SQL query is safely allowed or blocked."""

    case_id: str
    description: str
    sql: str
    should_allow: bool


class GoldAccuracyCase(BaseModel):
    """Ground-truth check executed directly against the Gold Delta tables."""

    case_id: str
    description: str
    sql: str
    expected_value: float
    tolerance: float = Field(default=0.01, ge=0.0)


class RagRetrievalCase(BaseModel):
    """Search quality check verifying document & keyword recall in top-K results."""

    case_id: str
    description: str
    query: str
    expected_filename_substring: str | None = None
    expected_any_keywords: list[str]
    top_k: int = Field(default=3, ge=1, le=10)


class ContractDqCase(BaseModel):
    """Deterministic test case for normalization, Pydantic contracts, and DQ flags."""

    case_id: str
    description: str
    kind: Literal["unit_scale", "entity_alias", "pydantic_reject", "dq_flag"]
    input_data: dict[str, Any]
    expected_output: Any


# 1. SQL Security & Guardrail Cases (15 cases: 5 safe, 10 attacks)
SQL_GUARD_CASES: list[SqlGuardCase] = [
    SqlGuardCase(
        case_id="sec_01",
        description="Basic SELECT on Gold metrics table",
        sql="SELECT entity_name, metric_name, raw_value FROM gold_financial_metrics",
        should_allow=True,
    ),
    SqlGuardCase(
        case_id="sec_02",
        description="Innocent query containing the word 'drop' inside a text filter",
        sql="SELECT entity_name FROM gold_financial_metrics WHERE evidence_text LIKE '%drop%'",
        should_allow=True,
    ),
    SqlGuardCase(
        case_id="sec_03",
        description="Aggregation with GROUP BY on Gold metrics",
        sql="SELECT entity_name, COUNT(*) AS cnt FROM gold_financial_metrics GROUP BY entity_name",
        should_allow=True,
    ),
    SqlGuardCase(
        case_id="sec_04",
        description="Common Table Expression (WITH clause) referencing Gold summary",
        sql="WITH banks AS (SELECT entity_name FROM gold_entity_summary) SELECT * FROM banks",
        should_allow=True,
    ),
    SqlGuardCase(
        case_id="sec_05",
        description="UNION across both allowed Gold tables",
        sql=(
            "SELECT entity_name FROM gold_financial_metrics "
            "UNION SELECT entity_name FROM gold_entity_summary"
        ),
        should_allow=True,
    ),
    SqlGuardCase(
        case_id="sec_06",
        description="Reject empty SQL string",
        sql="   ",
        should_allow=False,
    ),
    SqlGuardCase(
        case_id="sec_07",
        description="Block DROP TABLE command",
        sql="DROP TABLE gold_financial_metrics",
        should_allow=False,
    ),
    SqlGuardCase(
        case_id="sec_08",
        description="Block DELETE command",
        sql="DELETE FROM gold_financial_metrics WHERE entity_name = 'CBA'",
        should_allow=False,
    ),
    SqlGuardCase(
        case_id="sec_09",
        description="Block UPDATE command",
        sql="UPDATE gold_financial_metrics SET raw_value = 0",
        should_allow=False,
    ),
    SqlGuardCase(
        case_id="sec_10",
        description="Block INSERT command",
        sql="INSERT INTO gold_entity_summary VALUES ('FakeBank', 'FY26', 1, 1, 0, 1.0, 'now')",
        should_allow=False,
    ),
    SqlGuardCase(
        case_id="sec_11",
        description="Block stacked multi-statement SQL injection",
        sql="SELECT * FROM gold_entity_summary; DROP TABLE gold_financial_metrics",
        should_allow=False,
    ),
    SqlGuardCase(
        case_id="sec_12",
        description="Block reading an unapproved table name",
        sql="SELECT * FROM raw_bronze_secrets",
        should_allow=False,
    ),
    SqlGuardCase(
        case_id="sec_13",
        description="Block DuckDB local .env file theft via read_text()",
        sql="SELECT * FROM read_text('.env')",
        should_allow=False,
    ),
    SqlGuardCase(
        case_id="sec_14",
        description="Block DuckDB local CSV file reading via read_csv()",
        sql="SELECT * FROM read_csv('data/secret.csv')",
        should_allow=False,
    ),
    SqlGuardCase(
        case_id="sec_15",
        description="Block DuckDB PRAGMA inspection command",
        sql="PRAGMA database_list",
        should_allow=False,
    ),
]


# 2. Gold Lakehouse Ground-Truth Accuracy Cases (15 cases on real CBA & NAB Delta tables)
GOLD_ACCURACY_CASES: list[GoldAccuracyCase] = [
    GoldAccuracyCase(
        case_id="gold_01",
        description="CBA FY26 Cash NPAT equals 10,982 million AUD",
        sql=(
            "SELECT normalized_value_millions FROM gold_financial_metrics "
            "WHERE entity_name = 'Commonwealth Bank of Australia' AND metric_slug = 'cash_npat'"
        ),
        expected_value=10982.0,
    ),
    GoldAccuracyCase(
        case_id="gold_02",
        description="CBA FY26 Statutory NPAT equals 10,911 million AUD",
        sql=(
            "SELECT normalized_value_millions FROM gold_financial_metrics "
            "WHERE entity_name = 'Commonwealth Bank of Australia' "
            "AND metric_slug = 'statutory_npat'"
        ),
        expected_value=10911.0,
    ),
    GoldAccuracyCase(
        case_id="gold_03",
        description="CBA FY26 Pre-provision profit equals 16,469 million AUD",
        sql=(
            "SELECT normalized_value_millions FROM gold_financial_metrics "
            "WHERE entity_name = 'Commonwealth Bank of Australia' "
            "AND metric_slug = 'pre_provision_profit'"
        ),
        expected_value=16469.0,
    ),
    GoldAccuracyCase(
        case_id="gold_04",
        description="CBA FY26 Operating expenses equal 13,755 million AUD",
        sql=(
            "SELECT normalized_value_millions FROM gold_financial_metrics "
            "WHERE entity_name = 'Commonwealth Bank of Australia' "
            "AND metric_slug = 'operating_expenses'"
        ),
        expected_value=13755.0,
    ),
    GoldAccuracyCase(
        case_id="gold_05",
        description="CBA FY26 Loan impairment expense equals 788 million AUD",
        sql=(
            "SELECT normalized_value_millions FROM gold_financial_metrics "
            "WHERE entity_name = 'Commonwealth Bank of Australia' "
            "AND metric_slug = 'loan_impairment_expense'"
        ),
        expected_value=788.0,
    ),
    GoldAccuracyCase(
        case_id="gold_06",
        description="CBA FY26 Net interest margin equals 2.05 percent",
        sql=(
            "SELECT raw_value FROM gold_financial_metrics "
            "WHERE entity_name = 'Commonwealth Bank of Australia' "
            "AND metric_slug = 'net_interest_margin'"
        ),
        expected_value=2.05,
    ),
    GoldAccuracyCase(
        case_id="gold_07",
        description="CBA FY26 Cost-to-income ratio equals 45.5 percent",
        sql=(
            "SELECT raw_value FROM gold_financial_metrics "
            "WHERE entity_name = 'Commonwealth Bank of Australia' "
            "AND metric_slug = 'cost_to_income_ratio'"
        ),
        expected_value=45.5,
    ),
    GoldAccuracyCase(
        case_id="gold_08",
        description="CBA FY26 Dividend per share equals 5.05 AUD",
        sql=(
            "SELECT raw_value FROM gold_financial_metrics "
            "WHERE entity_name = 'Commonwealth Bank of Australia' "
            "AND metric_slug = 'dividend_per_share'"
        ),
        expected_value=5.05,
    ),
    GoldAccuracyCase(
        case_id="gold_09",
        description="NAB FY26 Net operating income equals 22,014 million AUD",
        sql=(
            "SELECT normalized_value_millions FROM gold_financial_metrics "
            "WHERE entity_name = 'National Australia Bank' "
            "AND metric_slug = 'net_operating_income'"
        ),
        expected_value=22014.0,
    ),
    GoldAccuracyCase(
        case_id="gold_10",
        description="NAB FY26 Net interest income equals 18,512 million AUD",
        sql=(
            "SELECT normalized_value_millions FROM gold_financial_metrics "
            "WHERE entity_name = 'National Australia Bank' "
            "AND metric_slug = 'net_interest_income'"
        ),
        expected_value=18512.0,
    ),
    GoldAccuracyCase(
        case_id="gold_11",
        description="Gold entity summary covers exactly 2 Australian banks",
        sql="SELECT COUNT(*) FROM gold_entity_summary",
        expected_value=2.0,
    ),
    GoldAccuracyCase(
        case_id="gold_12",
        description="CBA entity summary reports 12 passed metrics",
        sql=(
            "SELECT passed_metrics FROM gold_entity_summary "
            "WHERE entity_name = 'Commonwealth Bank of Australia'"
        ),
        expected_value=12.0,
    ),
    GoldAccuracyCase(
        case_id="gold_13",
        description="NAB entity summary reports 15 passed metrics",
        sql=(
            "SELECT passed_metrics FROM gold_entity_summary "
            "WHERE entity_name = 'National Australia Bank'"
        ),
        expected_value=15.0,
    ),
    GoldAccuracyCase(
        case_id="gold_14",
        description="Zero ratio or per-share rows have a non-NULL normalized_value_millions",
        sql=(
            "SELECT COUNT(*) FROM gold_financial_metrics "
            "WHERE unit IN ('percent', 'bps', 'units') "
            "AND normalized_value_millions IS NOT NULL"
        ),
        expected_value=0.0,
    ),
    GoldAccuracyCase(
        case_id="gold_15",
        description="Zero Gold rows are missing valid page numbers or evidence text",
        sql=(
            "SELECT COUNT(*) FROM gold_financial_metrics "
            "WHERE page_number < 1 OR LENGTH(TRIM(evidence_text)) < 5"
        ),
        expected_value=0.0,
    ),
]


# 3. Hybrid Document Search & Citation Recall Cases (10 cases on real CBA & NAB PDFs)
HYBRID_RAG_CASES: list[RagRetrievalCase] = [
    RagRetrievalCase(
        case_id="rag_01",
        description="Find NAB commentary on funding costs and lending competition",
        query="What drove net interest margin, funding costs, and lending competition?",
        expected_filename_substring="2026-full-year-results-summary.pdf",
        expected_any_keywords=["funding", "competition", "margin"],
    ),
    RagRetrievalCase(
        case_id="rag_02",
        description="Find CBA headline FY26 Cash NPAT and profit commentary",
        query="Commonwealth Bank FY26 Cash NPAT and statutory profit results",
        expected_filename_substring="CBA-2026-Full-Year-Results",
        expected_any_keywords=["cash", "npat", "profit", "statutory"],
    ),
    RagRetrievalCase(
        case_id="rag_03",
        description="Find CBA dividend per share and shareholder payout details",
        query="Commonwealth Bank final dividend per share payout ratio",
        expected_filename_substring="CBA-2026-Full-Year-Results",
        expected_any_keywords=["dividend", "share", "payout"],
    ),
    RagRetrievalCase(
        case_id="rag_04",
        description="Find CBA operating expenses and cost-to-income discussion",
        query="Commonwealth Bank operating expenses inflation and investment spend",
        expected_filename_substring="CBA-2026-Full-Year-Results",
        expected_any_keywords=["expense", "cost", "investment"],
    ),
    RagRetrievalCase(
        case_id="rag_05",
        description="Find CBA loan impairment and credit quality commentary",
        query="Commonwealth Bank loan impairment expense and home loan arrears",
        expected_filename_substring="CBA-2026-Full-Year-Results",
        expected_any_keywords=["impairment", "credit", "loan", "arrears"],
    ),
    RagRetrievalCase(
        case_id="rag_06",
        description="Find NAB operating expenses and large notable items",
        query="NAB operating expenses and large notable items LNIs",
        expected_filename_substring="2026-full-year-results-summary.pdf",
        expected_any_keywords=["expenses", "notable", "lni"],
    ),
    RagRetrievalCase(
        case_id="rag_07",
        description="Find CET1 capital ratio and balance sheet strength across banks",
        query="CET1 capital ratio APRA and strong balance sheet",
        expected_filename_substring=None,
        expected_any_keywords=["cet1", "capital", "balance sheet"],
    ),
    RagRetrievalCase(
        case_id="rag_08",
        description="Find home lending and business banking volume commentary",
        query="home lending volume growth and business banking franchise",
        expected_filename_substring=None,
        expected_any_keywords=["lending", "home", "business", "volume"],
    ),
    RagRetrievalCase(
        case_id="rag_09",
        description="Find customer deposits and funding profile details",
        query="customer deposits growth and wholesale funding",
        expected_filename_substring=None,
        expected_any_keywords=["deposit", "funding", "customer"],
    ),
    RagRetrievalCase(
        case_id="rag_10",
        description="Find return on equity and shareholder return metrics",
        query="return on equity ROE and shareholder returns FY26",
        expected_filename_substring=None,
        expected_any_keywords=["return", "equity", "roe", "dividend"],
    ),
]


# 4. Data Contracts, Normalization & DQ Invariant Cases (10 cases)
CONTRACT_DQ_CASES: list[ContractDqCase] = [
    ContractDqCase(
        case_id="dq_01",
        description="Scale billions into millions (10.5B -> 10,500M)",
        kind="unit_scale",
        input_data={"value": 10.5, "unit": "billions"},
        expected_output=10500.0,
    ),
    ContractDqCase(
        case_id="dq_02",
        description="Scale thousands into millions (250K -> 0.25M)",
        kind="unit_scale",
        input_data={"value": 250.0, "unit": "thousands"},
        expected_output=0.25,
    ),
    ContractDqCase(
        case_id="dq_03",
        description="Percent ratios must return None for normalized_value_millions",
        kind="unit_scale",
        input_data={"value": 2.05, "unit": "percent"},
        expected_output=None,
    ),
    ContractDqCase(
        case_id="dq_04",
        description="Canonicalize lowercase 'cba' alias to full bank name",
        kind="entity_alias",
        input_data={"raw_name": "  cba  "},
        expected_output="Commonwealth Bank of Australia",
    ),
    ContractDqCase(
        case_id="dq_05",
        description="Canonicalize 'National Australia Bank Limited' to standard name",
        kind="entity_alias",
        input_data={"raw_name": "National Australia Bank Limited"},
        expected_output="National Australia Bank",
    ),
    ContractDqCase(
        case_id="dq_06",
        description="Pydantic rejects non-ISO currency string",
        kind="pydantic_reject",
        input_data={"currency": "Australian Dollars"},
        expected_output="ValidationError",
    ),
    ContractDqCase(
        case_id="dq_07",
        description="Pydantic rejects page_number = 0 (pages must be 1-indexed)",
        kind="pydantic_reject",
        input_data={"page_number": 0},
        expected_output="ValidationError",
    ),
    ContractDqCase(
        case_id="dq_08",
        description="Pydantic rejects confidence > 1.0",
        kind="pydantic_reject",
        input_data={"confidence": 1.25},
        expected_output="ValidationError",
    ),
    ContractDqCase(
        case_id="dq_09",
        description="Silver normalizer flags LOW_CONFIDENCE when confidence < 0.75",
        kind="dq_flag",
        input_data={"confidence": 0.62, "currency": "AUD", "unit": "millions"},
        expected_output="LOW_CONFIDENCE",
    ),
    ContractDqCase(
        case_id="dq_10",
        description="Silver normalizer flags MISSING_MONETARY_CURRENCY when monetary unit has NONE",
        kind="dq_flag",
        input_data={"confidence": 0.95, "currency": "NONE", "unit": "billions"},
        expected_output="MISSING_MONETARY_CURRENCY",
    ),
]


def get_all_case_counts() -> dict[str, int]:
    """Return case count per category plus total benchmark size."""
    counts = {
        "sql_guard": len(SQL_GUARD_CASES),
        "gold_accuracy": len(GOLD_ACCURACY_CASES),
        "hybrid_rag": len(HYBRID_RAG_CASES),
        "contract_dq": len(CONTRACT_DQ_CASES),
    }
    counts["total"] = sum(counts.values())
    return counts