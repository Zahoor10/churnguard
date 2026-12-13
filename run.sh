#!/usr/bin/env bash
# One command to get both processes up.
set -e
cd "$(dirname "$0")"

if [ ! -f models/metrics.json ]; then
  echo "No trained model yet, training first (about 30 seconds)..."
  python -m churn.train
fi

echo "API   -> http://127.0.0.1:8000/docs"
echo "UI    -> http://127.0.0.1:8501"
uvicorn app.server:app --port 8000 &
API_PID=$!
trap 'kill $API_PID 2>/dev/null' EXIT
sleep 2
streamlit run app/ui.py --server.port 8501
