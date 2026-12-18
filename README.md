# FinLake AI

[![FinLake AI CI](https://github.com/mihirshinde199/finlake-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/mihirshinde199/finlake-ai/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-blue)
![Delta Lake](https://img.shields.io/badge/Storage-Delta%20Lake-00ADD8)
![MCP](https://img.shields.io/badge/Agent-FastMCP-purple)

**FinLake AI** is a production-grade **multimodal financial data lakehouse**, **hybrid RAG search engine**, and **guardrailed MCP analytics server** powered by Google Gemini, Delta Lake (`delta-rs`), DuckDB, and Pydantic v2.

It ingests raw financial report PDFs (tested on real FY26 ASX results from **Commonwealth Bank of Australia** and **National Australia Bank**), validates extracted metrics through strict data contracts with dead-letter quarantine, builds ACID Silver & Gold Delta tables, and exposes safe read-only SQL + cited document search tools to AI agents.

---

## System Architecture

```text
Raw Financial PDFs (CBA, NAB, etc.)
   │
   ▼  [Bronze Layer: PyMuPDF + Streaming SHA-256]
Immutable Bronze Landing (content-based deduplication + OCR density profiling + JSONL manifest)
   │
   ▼  [Extraction Layer: Gemini Files API + Pydantic v2]
Two-Layer Validation ──► Invalid / Malformed JSON ──► Dead-Letter Quarantine (data/quarantine/)
   │                                                          │
   ▼  [Silver Layer: PyArrow + Delta Lake ACID MERGE]         ▼
Normalized Silver Delta Table (unit scaling, entity aliases, DQ flags) ──► AI DQ Triage Agent
   │
   ▼  [Gold Layer: Zero-Copy DuckDB SQL + Hybrid Index]
Curated Gold Delta Tables (passed-DQ metrics & rollups)  +  Hybrid Index (BM25 + Gemini Vectors + RRF)
   │
   ▼  [Serving Layer: FastMCP Server + Defense-in-Depth]
MCP Tools: get_lakehouse_schema | query_gold_sql (SQLGlot + DuckDB Sandbox) | search_financial_docs