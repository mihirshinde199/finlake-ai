---

### 2. Create `docs/ENGINEERING_NOTES.md` (Your Complete Project Study Guide!)
Here are **all** the theories, libraries, analogies, architecture trade-offs, and debugging lessons we collected from Step 1 through Step 7—written in simple, interview-ready English.

Create the folder `docs/`, create `docs/ENGINEERING_NOTES.md`, paste everything below, and save (`Ctrl + S`):

```markdown
# FinLake AI — Complete Engineering & Interview Study Notes

A plain-English reference of every library, design pattern, architecture trade-off, and debugging lesson used to build **FinLake AI** from scratch (Steps 1–7).

---

## Part 1: Plain-English Library Glossary

### Project Setup & Code Quality
- **`uv` (Fast Package Manager):** An instant installer and shopping list for Python libraries. Running `uv add <pkg>` installs the package and locks its exact version in `uv.lock`, ensuring the project runs identically on every laptop, Docker container, and CI server (`uv sync --frozen`).
- **`python-dotenv` (Secret Loader):** Reads secrets like `GEMINI_API_KEY` from a local, git-ignored `.env` file at runtime so keys are never hardcoded in `.py` files or leaked to GitHub.
- **`pytest` (Automated Exam Grader):** Runs automated checks using `assert`.
  - **`tmp_path`:** Built-in fixture that creates a temporary throwaway folder per test so tests never pollute your real `data/` folder.
  - **`monkeypatch`:** Temporarily replaces a function during a test (for example, turning `time.sleep` into a no-op so retry tests finish in milliseconds instead of waiting 6 seconds).
  - **`@pytest.mark.parametrize`:** Runs one test function automatically across a whole list of different inputs (e.g., testing 6 SQL attacks with one clean test).
- **`ruff` (Strict Code Proofreader):** Fast linter and formatter that catches messy imports (`I001`), silent error swallowing (`S110`), and risky blind `except Exception` blocks (`BLE001`).
- **`pathlib` (Smart File Addresses):** Python's built-in way to handle paths (`Path("data") / "gold"`). Automatically fixes Windows `\` vs. Linux `/` slashes and provides readable methods like `.exists()`, `.read_text()`, and `.glob("*.pdf")`.

### Ingestion & AI Extraction
- **`pymupdf` (Local PDF Inspector):** Opens PDFs locally with zero internet or AI cost. Used in Bronze to count pages and average selectable characters per page (detecting digital vs. scanned image PDFs), and in RAG to extract page text for chunking.
- **`google-genai` (Official Gemini Connector):** Talks to Google's Gemini API for uploading PDFs via the Files API, requesting strict JSON structured outputs, generating text embeddings (`gemini-embedding-001`), and deleting temporary uploaded files.
- **`pydantic` (The Strict Data Bouncer):** Validates every record against strict rules (e.g., 3-letter ISO currency codes, `page_number >= 1`, `0.0 <= confidence <= 1.0`). Rejects malformed LLM outputs immediately so they can be routed to Quarantine.

### Lakehouse, SQL & Agent Serving
- **`pyarrow` (Universal In-Memory Table Shipping Container):** Standardized columnar format in RAM that both Delta Lake and DuckDB understand natively, avoiding slow data conversions.
- **`deltalake` (`delta-rs` — Local ACID Delta Lake):** Rust-based library that reads and writes genuine Delta Lake tables (Parquet files + `_delta_log/` transaction history, ACID `MERGE`, Time Travel) locally with zero Java or Spark cluster setup. Always pass `engine="datafusion"` on `.to_pyarrow_table()` to use the modern Rust engine without deprecation warnings.
- **`duckdb` (Embedded SQL Engine):** Lightweight, super-fast SQL engine that runs directly inside Python—no separate database server required. Powers Gold table aggregations and read-only MCP SQL queries.
- **`sqlglot` (SQL Grammar / AST Parser):** Parses a SQL query into a structured Abstract Syntax Tree (AST) so we can verify its grammar, allowed commands, and table names before execution.
- **`fastmcp` (MCP Server Framework):** Turns ordinary Python functions into standardized **Model Context Protocol (MCP)** tools using `@mcp.tool`—acting like a "USB-C port for AI assistants."

---

## Part 2: Core Engineering Concepts (Steps 1–7)

### Step 1 — Foundation & API Resilience
- **`src/` Package Layout (`src/finlake/`):** Prevents accidental imports of local working-directory files and ensures tests run against the real installed package.
- **Secret Hygiene (`.env` vs. `.env.example`):** `.env` holds real secrets and is listed in `.gitignore`. `.env.example` is committed to Git with dummy placeholders so collaborators know which environment variables are required.
- **Exponential Backoff + Multi-Model Fallback:** Cloud LLM APIs occasionally return temporary `503 UNAVAILABLE` or `429` rate-limit errors. Waiting `2^attempt` seconds (`2s`, `4s`) avoids hammering a busy server, and falling back from a primary model to a secondary model (`gemini-4-hydrogen` → `gemini-3.5-flash-lite`) keeps batch jobs running.
- **Deterministic vs. Probabilistic Ownership:** Never ask an LLM to generate system metadata like `document_id`, `extracted_at_utc`, or `model_used`. Python stamps deterministic metadata; the LLM extracts only document facts.

### Step 2 — Bronze Layer (Idempotent Ingestion)
- **Content-Based Idempotency (Streaming SHA-256):** Hashing file bytes in chunks generates a unique digital fingerprint. Even if someone renames `cba_report.pdf` to `cba_final_v2.pdf`, the SHA-256 hash matches and ingestion skips it—preventing duplicate rows and wasted API calls.
- **Immutable Raw Landing (`shutil.copy2`):** Bronze copies the original PDF untouched (preserving timestamps) so you can always replay downstream extraction if prompts or models improve later.
- **Append-Only JSONL Manifest (`manifest.jsonl`):** One JSON record per line is simple, crash-safe to append, and easy to inspect or stream line-by-line.
- **PDF Text-Density Profiling:** Measuring `avg_chars_per_page` flags low-text scanned PDFs (`needs_multimodal_ocr=True`) before extraction.

### Step 3 — Multimodal Extraction, Quarantine & Testing
- **Two-Layer Pydantic Schemas:**
  - *Layer 1 (`ExtractedMetric`, `DocumentExtractionPayload`):* Sent as the JSON schema to Gemini—contains **only** facts printed in the PDF.
  - *Layer 2 (`ExtractionEnvelope`, `QuarantinedDocument`):* Wraps Layer 1 with Python-stamped audit fields (`document_id`, `model_used`, `prompt_version`, `latency_seconds`).
- **Why `evidence_text` Is NOT Part of the Primary Key:** Two extractions of the same metric might quote slightly different surrounding words. Putting `evidence_text` in the primary key would create duplicate rows instead of updating the same record. Keep `evidence_text` as an audit column, not a key.
- **Dependency Injection (`client: genai.Client | None = None`):** Think of a coffee machine with a **removable water tank** instead of being permanently glued to the kitchen pipe.
  - *Production:* Call `GeminiFinancialExtractor()` with no arguments → connects to the real Gemini API.
  - *Testing:* Pass `GeminiFinancialExtractor(client=FakeClient())` → uses a fake local object (`SimpleNamespace`) that returns scripted JSON (or intentional errors) in 0.01 seconds, offline, with zero quota spent.
- **Dead-Letter Quarantine Boundary:** If 1 corrupted PDF out of 500 fails Pydantic validation or throws an error, catch it and write a `QuarantinedDocument` to `data/quarantine/` so the remaining 499 PDFs still finish cleanly.
- **`ruff` Error Handling Rules:**
  - **`S110` (`try...except: pass`):** Never swallow errors silently; log a warning with `logger.warning(...)`.
  - **`BLE001` (Blind `except Exception`):** Catch specific exceptions wherever possible (e.g., `except (errors.APIError, OSError)` in cleanup blocks). Only use broad `except Exception` at an intentional top-level quarantine boundary, and document why with `# noqa: BLE001`.

### Step 4 — Silver & Gold Delta Lakehouse + AI DQ Triage
- **Unit Normalization & Why `None` (`NULL`) != `0.0`:**
  - Scaling `billions`, `millions`, and `thousands` into one `normalized_value_millions` column prevents 1,000x SQL comparison errors.
  - Percentages (`percent`), basis points (`bps`), and per-share figures (`units`, like `$5.05` dividend per share) must store **`None` (`NULL`)**—not `0.0`.
  - **`NULL` means "not applicable," not zero.** Storing `0.0` would corrupt SQL `AVG()` and `MIN()` calculations with fake zeros, whereas SQL automatically ignores `NULL`. (This is about data accuracy, not saving RAM.)
- **Entity Alias Canonicalization:** Mapping `"CBA"`, `"Commonwealth Bank"`, and `"Commonwealth Bank of Australia"` to one canonical name ensures SQL `GROUP BY entity_name` aggregates accurately.
- **Pre-`MERGE` Deduplication:** Delta Lake `MERGE` crashes if the incoming source batch has two rows with the same `record_key`. Deduplicate in Python first (keeping the higher-confidence row) before writing to Delta.
- **Explicit PyArrow Schema (`SILVER_SCHEMA`):** If a batch contains only percentage rows, every `normalized_value_millions` value is `None`. Without an explicit schema, PyArrow guesses the column type as `Null`, which Delta rejects. Explicit schemas lock column types (`float64`, `int64`, `string`).
- **Silver `MERGE` vs. Gold `mode="overwrite"`:**
  - **Silver uses `MERGE`** because it is the incremental system of record accumulating history across banks and batches over time.
  - **Gold uses `overwrite`** because it is a derived view recomputed from all of Silver—guaranteeing consistent `COUNT`/`AVG` totals and automatically removing any Silver row later downgraded to `"warning"`. Delta `overwrite` is atomic and preserves Time Travel snapshots.
- **Zero-Cost Short-Circuit + Lazy Initialization (`DataQualityTriageAgent`):**
  - *Short-circuit:* When `flagged_metrics == 0` and quarantine is empty, skip calling Gemini and return `"healthy"` immediately for `$0`.
  - *Lazy vs. Eager Initialization:* Eager init (`self.client = client or genai.Client()` in `__init__`) is like **booking an Uber before checking if it's raining**—it fails immediately if `GEMINI_API_KEY` is missing. Lazy init (`self.client = client`, creating `genai.Client()` only inside `_get_client()` when an anomaly actually happens) allows healthy checks to run 100% offline with no API key.

### Step 5 — Guardrailed SQL, Hybrid RAG & MCP Server
- **Defense in Depth (Two Independent Security Locks):**
  - *Lock 1 (`sqlglot` AST Parser):* Enforces 1 statement only, read-only `SELECT`/`UNION`, explicit table allowlist (`gold_financial_metrics`, `gold_entity_summary`, plus CTEs defined in the query), blocked file/system functions (`read_text`, `read_csv`, `pragma_`), and an automatic `LIMIT` cap.
  - *Lock 2 (DuckDB Sandbox):* Opens DuckDB in-memory with `enable_external_access=False`, physically blocking filesystem and network access even if a query bypassed Lock 1.
- **Why `if "DROP" in sql.upper()` Fails:** Naive word search causes **False Positives** (blocking safe queries like `WHERE evidence_text LIKE '%drop%'`) and **False Negatives** (missing `DELETE`, `TRUNCATE`, or `SELECT * FROM read_text('.env')`). Parsing SQL grammar with `sqlglot` understands the difference between a command and a quoted string.
- **Hybrid Document Search (Why SQL Alone Isn't Enough):** SQL answers exact numeric questions; Hybrid RAG answers qualitative *"why"* questions with PDF page citations by combining:
  1. **BM25 (Keyword Search):** Smart `Ctrl+F` that rewards rare, exact banking terms (`CET1`, `APRA`, `LNIs`).
  2. **Gemini Vector Embeddings + Cosine Similarity (Meaning Search):** Finds concepts phrased differently (e.g., searching *"bad loans"* matches *"credit impairment"*).
  3. **Reciprocal Rank Fusion (`RRF`):** Blends both rankings using `1 / (60 + rank)` so chunks loved by both judges float to the top.
- **Chunking with Overlap (`chunk_size=1000`, `overlap=150`):** Works like **overlapping roof tiles**—repeating the last 150 characters at the start of the next chunk ensures sentences cut near a boundary don't lose their meaning.
- **Why Expose `get_lakehouse_schema()` as an MCP Tool:** Prevents the AI from hallucinating fake column names and teaches it column semantics (such as `normalized_value_millions` being `NULL` for percentages so it queries `raw_value` instead).

### Step 6 — 50-Case Evaluation Harness
- **Unit Tests vs. Evaluation Harness:** Unit tests (`pytest`) are a **factory check** on fake data proving code doesn't crash. An evaluation harness is a **road test** on real data producing a measurable scorecard (`50/50 — 100.0%`).
- **False Positives vs. False Negatives in Security Evals:** Testing *only* 15 hacker attacks can be cheated by blocking every query (100% score, 0% usability). Including 5 safe queries (like `LIKE '%drop%'`) alongside 10 attacks proves the guardrail stops hackers *without* over-blocking real analysts.
- **Saving `reports/eval_summary.md` to Disk:** Enables `git diff` regression tracking whenever you change prompts or upgrade Gemini models, and provides verifiable proof of accuracy directly inside GitHub.

### Step 7 — Git Workflows, CI/CD & Docker
- **GitHub Flow:** Keep `main` always working. Create short-lived branches with clear prefixes (`feat/`, `fix/`, `chore/`), always branching off an up-to-date `main`, and merge via Pull Requests once CI checks pass.
- **GitHub Actions CI (`.github/workflows/ci.yml`):** Automated cloud runner triggered on every push/PR to `main` that installs exact locked dependencies (`uv sync --frozen`) and executes `ruff` + all 24 offline `pytest` tests—zero secrets needed thanks to Dependency Injection.
- **Docker Essentials:**
  - **`.dockerignore`:** Excludes `.env`, `.venv`, `.git`, and local `data/` from the container build context for security and speed.
  - **Docker Layer Caching:** Like **video game checkpoints**—copying `pyproject.toml` and `uv.lock` and running `uv sync` *before* copying `src/` lets Docker skip reinstalling all 95 packages whenever you only edit Python source files.
  - **Running Containers Safely:** `docker build -t <name> .` builds the image; `docker run --rm` auto-cleans the container afterward; `-v "${PWD}/data:/app/data:ro"` mounts local Delta tables inside Linux as **read-only** so the container can query data without modifying it.

---

## Part 3: Real-World Debugging Lessons Caught Along the Way

1. **PowerShell vs. Bash Quoting (`python -c`):** On Windows PowerShell, `\` does **not** escape double quotes inside `"..."` (causing `SyntaxError: unterminated string literal`), and `$10` inside double quotes is expanded as an empty shell variable (turning `$10.2bn` into `.2bn`). Avoid nested double quotes in PowerShell one-liners—or put scripts in `.py` files.
2. **Always Inspect Real Output Data:** Printing the first 8 normalized CBA rows immediately caught `Dividend per share = 5.05 units` being mistakenly divided by `1,000,000` into `5e-06` millions. Removing `"units"` from `UNIT_TO_MILLIONS` fixed it before it ever polluted Gold analytics.
3. **Keep Test Output Warning-Free:** Switching `DeltaTable.to_pyarrow_table()` to `to_pyarrow_table(engine="datafusion")` eliminated `DeprecationWarning` noise and adopted the faster Rust query engine.