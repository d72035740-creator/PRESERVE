#!/usr/bin/env bash
set -euo pipefail

# Launch PRESERVE in Judge Demonstration Mode (authenticated MCP + 4D Command Center).
export PYTHONPATH="${PYTHONPATH:-.}"
export PRESERVE_JUDGE_MODE=1
export PRESERVE_MCP_TOKEN="${PRESERVE_MCP_TOKEN:-preserve-judge-demo-token}"
export PRESERVE_DEMO_BUNDLE="${PRESERVE_DEMO_BUNDLE:-submission/evidence/competition_demo_bundle.json}"

echo "[1/3] Generating live 12-step competition demonstration bundle..."
.venv/bin/python scripts/run_competition_demo.py --output "$PRESERVE_DEMO_BUNDLE"

echo "[2/3] Starting authenticated Streamable HTTP MCP server on http://127.0.0.1:8000..."
.venv/bin/python -m preserve.mcp --transport streamable-http --host 127.0.0.1 --port 8000 --require-auth &
MCP_PID=$!
trap 'kill "$MCP_PID" 2>/dev/null || true' EXIT

sleep 2
curl -fsS http://127.0.0.1:8000/healthz && echo ""

echo "[3/3] Launching PRESERVE Command Center on http://127.0.0.1:8501..."
.venv/bin/streamlit run ui/app.py --server.port 8501
