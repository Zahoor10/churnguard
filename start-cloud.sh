#!/usr/bin/env bash
# Cloud entry point. Same two processes as run.sh, but the API listens on a
# private localhost port and the Streamlit UI takes the host's $PORT.
set -e
cd "$(dirname "$0")"

API_PORT="${API_PORT:-8000}"
PORT="${PORT:-8501}"
export API_URL="http://127.0.0.1:${API_PORT}"

uvicorn app.server:app --host 127.0.0.1 --port "$API_PORT" &
API_PID=$!
trap 'kill $API_PID 2>/dev/null' EXIT

# Wait for the API to answer before opening the UI, so the first visitor never
# sees "Cannot reach the API".
for _ in $(seq 1 30); do
  if python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${API_PORT}/health', timeout=2)" 2>/dev/null; then
    break
  fi
  sleep 1
done

streamlit run app/ui.py \
  --server.port "$PORT" \
  --server.address 0.0.0.0 \
  --server.headless true \
  --browser.gatherUsageStats false
