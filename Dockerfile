# Official lightweight Python 3.12 image with uv pre-installed
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

WORKDIR /app

# Copy dependency files first so Docker caches library installs across builds
COPY pyproject.toml uv.lock README.md ./

# Install production dependencies only (skip dev tools like pytest/ruff)
RUN uv sync --frozen --no-dev --no-install-project

# Copy application source code and install the finlake package
COPY src/ ./src/
COPY scripts/ ./scripts/
RUN uv sync --frozen --no-dev

# Default startup command: run the FinLake AI MCP server
CMD ["uv", "run", "--no-sync", "python", "-m", "finlake.mcp.server"]