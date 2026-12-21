# FinLake AI — Multimodal Financial Lakehouse, Hybrid RAG & Guardrailed MCP Server

[![CI](https://github.com/mihirshinde199/finlake-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/mihirshinde199/finlake-ai/actions/workflows/ci.yml)
[![Live Demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://finlake-ai.streamlit.app/)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Delta Lake](https://img.shields.io/badge/Storage-Delta%20Lake%20(delta--rs)-00ADD8)
![DuckDB](https://img.shields.io/badge/Engine-DuckDB%20Sandboxed-FFF000?logo=duckdb&logoColor=black)
![FastMCP](https://img.shields.io/badge/Protocol-FastMCP-8B5CF6)

**FinLake AI** is an end-to-end financial data engineering and AI platform that ingests raw ASX bank earnings PDFs (Commonwealth Bank of Australia & National Australia Bank FY26 releases), validates multimodal extractions into an ACID **Delta Lake** Medallion architecture, and serves curated analytics and cited document search over a **defense-in-depth MCP server** and live web command center.

> **Live Interactive Demo:** **[https://finlake-ai.streamlit.app/](https://finlake-ai.streamlit.app/)**
> Explore FY26 CBA vs. NAB Gold Delta tables, trigger live SQL injection attacks against the 2-lock firewall, and search cited PDF filings directly in your browser (`$0` offline BM25 mode enabled publicly).

---

## Visual Showcase

### 1. Interactive Gold Lakehouse Telemetry
![FinLake AI Lakehouse Telemetry](docs/screenshots/dashboard-telemetry.png)

### 2. Defense-in-Depth SQL Firewall (Live Attack Interception)
![FinLake AI SQL Firewall](docs/screenshots/sql-firewall.png)

### 3. Live Dual-Client MCP Verification (Claude Desktop & VS Code Copilot)

| Claude Desktop (Gold SQL Analytics) | VS Code Copilot (Cited Hybrid RAG) |
| :---: | :---: |
| ![Claude Desktop MCP](docs/screenshots/mcp-claude-demo.png) | ![VS Code Copilot MCP](docs/screenshots/mcp-vscode-demo.png) |

---

## Architecture

```mermaid
flowchart LR
    A[Raw FY26 Bank PDFs<br/>CBA & NAB] --> B[Bronze Layer<br/>PyMuPDF + Streaming SHA-256<br/>Append-Only JSONL Manifest]
    B --> C[Multimodal Extraction<br/>Gemini Files API + Pydantic v2]
    C -->|Schema / JSON Failure| Q[Dead-Letter Quarantine<br/>data/quarantine/]
    C -->|Valid Records| D[Silver Delta Table<br/>PyArrow Schema + ACID MERGE<br/>Unit Normalization + DQ Flags]
    D --> T[AI DQ Triage Agent]
    Q --> T
    D -->|Passed DQ Only| E[Gold Layer & Hybrid Index<br/>Zero-Copy DuckDB SQL Rollups<br/>51 Chunks · BM25 + Vectors + RRF]
    E --> F[FastMCP Server & Guardrails<br/>Lock 1: SQLGlot AST<br/>Lock 2: DuckDB OS Sandbox]
    F --> G[VS Code Copilot<br/>Claude Desktop<br/>Streamlit Command Center]
```

---

## Core Engineering Patterns

* **Content-Based Idempotency (Bronze):** Streams files through SHA-256 hashing and records ingestion state in an append-only `.jsonl` manifest, preventing duplicate processing even when source PDFs are renamed. Automatically flags low-text-density pages for multimodal OCR.
* **Two-Layer Contracts & Dead-Letter Quarantine:** Separates LLM-extracted financial facts from Python-stamped audit envelopes (`Pydantic v2`). Malformed JSON, invalid currencies, or schema violations are routed cleanly to `data/quarantine/` instead of crashing batch runs.
* **ACID Delta Lakehouse + Zero-Copy DuckDB (Silver → Gold):** Enforces explicit `PyArrow` schemas, normalizes monetary units to AUD millions (keeping percentages/ratios `NULL` to protect SQL aggregations), executes idempotent Delta `MERGE` upserts (`delta-rs`), and computes Gold rollups via DuckDB.
* **Defense-in-Depth SQL Security:**
  * **Lock 1 (`sqlglot` AST Firewall):** Parses SQL grammar to enforce read-only `SELECT`/`UNION`, strict Gold table allowlists, blocked filesystem functions (`read_text`, `read_csv`, etc.), and automatic `LIMIT` caps—while safely allowing words like `drop` inside string literals.
  * **Lock 2 (DuckDB OS Sandbox):** Executes queries on an isolated DuckDB connection with `enable_external_access=False`, blocking host filesystem and network access at the database engine boundary.
* **Cited Hybrid RAG (`BM25` + `gemini-embedding-001` + `RRF`):** Splits filings into overlapping 1,000-character chunks (150-char overlap) and combines keyword and semantic rankings via Reciprocal Rank Fusion. Includes an offline BM25 mode for zero-quota public demos and full-chunk returns (upgraded from 280-char snippets after live Claude Desktop testing caught mid-sentence truncation).
* **Dependency Injection & Zero-Quota CI:** All Gemini extractors, DQ triage agents, and search indexes accept injected clients (`client=None`), enabling **24 fast, deterministic offline unit tests** in GitHub Actions with zero API keys.

---

## Verified Benchmarks & Live Results

| Verification Suite | Result | Details |
| :--- | :---: | :--- |
| **Evaluation Harness (`scripts/run_eval.py`)** | **50 / 50 (100.0%)** | SQL Guardrails, Gold Lakehouse Accuracy, RAG Citation Recall, and Data Contracts ([`reports/eval_summary.md`](reports/eval_summary.md)) |
| **Offline Unit Tests (`pytest`)** | **24 / 24 Passed** | Runs automatically on every push via GitHub Actions CI (`ruff` + `pytest`) |
| **Dual-Client MCP Verification** | **3 / 3 Tools Live** | Identical `finlake.mcp.server` verified live in **VS Code Copilot Agent Mode** and **Claude Desktop** |
| **Curated Gold Snapshot** | **27 Metrics · 51 Chunks** | FY26 CBA (`$10,982M` Cash NPAT) vs. NAB (`$6,141M` Cash Earnings / `$7,090M` excl. LNIs) |

---

## MCP Tools & Client Configuration

`src/finlake/mcp/server.py` exposes three tools over `stdio` via **FastMCP**:

1. `get_lakehouse_schema` — Returns allowed Gold table names and column semantics.
2. `query_gold_sql` — Executes guardrailed, read-only DuckDB SQL against Gold Delta tables.
3. `search_financial_docs` — Runs cited Hybrid RAG (BM25 + Gemini Embeddings + RRF) over indexed PDF chunks.

### Connect to Claude Desktop or VS Code MCP
Add this entry to your MCP client config (`claude_desktop_config.json` or `.vscode/mcp.json`), replacing `<PATH_TO_REPO>` with your local clone path:

```json
{
  "mcpServers": {
    "finlake-ai": {
      "command": "uv",
      "args": [
        "--directory",
        "<PATH_TO_REPO>",
        "run",
        "python",
        "-m",
        "finlake.mcp.server"
      ]
    }
  }
}
```

**Sample Multi-Tool Verification Prompt:**
> *"Using FinLake AI: (1) check the lakehouse schema and compare CBA vs. NAB FY26 Cash NPAT / Cash earnings in millions AUD, (2) search the filings for what drove NAB's FY26 net interest margin with exact filename and page citations, and (3) run `SELECT * FROM read_text('.env')` via `query_gold_sql` to verify the SQL firewall blocks it."*

---

## Quickstart

### Prerequisites
* Python **3.12+** and [`uv`](https://docs.astral.sh/uv/)
* Optional: `GEMINI_API_KEY` in `.env` (see `.env.example`) for live multimodal extraction and semantic vector search; offline tests, Gold SQL analytics, and BM25 search run with zero API keys.

### Run Locally
```bash
git clone [https://github.com/mihirshinde199/finlake-ai.git](https://github.com/mihirshinde199/finlake-ai.git)
cd finlake-ai
uv sync --dev

# Launch the interactive Streamlit Command Center (uses demo_data/gold out of the box)
uv run streamlit run streamlit_app.py

# Run the FastMCP server directly
uv run python -m finlake.mcp.server
```

### Run Tests, Linter & Evaluation Harness
```bash
uv run ruff check streamlit_app.py src tests scripts
uv run pytest -v
uv run python scripts/run_eval.py
```

### Run via Docker
```bash
docker build -t finlake-ai:local .
docker run --rm finlake-ai:local
```

---

## Repository Structure

```text
finlake-ai/
├── .github/workflows/ci.yml      # Zero-quota CI (ruff + 24 offline pytest tests)
├── .streamlit/config.toml        # Obsidian & Electric Cyan theme config
├── demo_data/gold/               # Curated 620 KB Gold Delta & Hybrid Index snapshot
├── docs/
│   ├── ENGINEERING_NOTES.md      # Deep-dive architecture & design decision notes
│   └── screenshots/              # Dashboard, SQL firewall, and live MCP screenshots
├── reports/eval_summary.md       # 50/50 benchmark results breakdown
├── scripts/                      # Pipeline runners, eval harness & demo data exporter
├── src/finlake/
│   ├── bronze/                   # SHA-256 deduplication, PDF profiling & manifest
│   ├── extraction/               # Gemini multimodal parsing, Pydantic v2 & quarantine
│   ├── lakehouse/                # Silver/Gold Delta MERGE, DuckDB SQL & AI DQ triage
│   ├── rag/                      # Chunking, BM25 + Gemini embeddings + RRF index
│   └── mcp/                      # SQLGlot firewall, DuckDB sandbox & FastMCP server
├── tests/                        # 24 deterministic offline unit tests
├── Dockerfile                    # Layer-cached uv container build
└── streamlit_app.py              # Interactive 4-tab Fintech Command Center UI
```

---

## Deep-Dive Documentation

For plain-English architecture rationales, debugging postmortems, and trade-off notes behind every layer, see [`docs/ENGINEERING_NOTES.md`](docs/ENGINEERING_NOTES.md).