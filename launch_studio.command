#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting Local Skin Editor (macOS)"
echo "Root: $ROOT"
if [ -d "$ROOT/electron/node_modules" ]; then
  cd "$ROOT/electron" && npm start
else
  PY="$ROOT/.venv-macos/bin/python"
  [ -x "$PY" ] || PY="$ROOT/.venv/bin/python"
  [ -x "$PY" ] || PY="python3"
  "$PY" -u "$ROOT/engine/server.py" --port 8742 --idle-unload 300 &
  PID=$!
  trap "kill $PID 2>/dev/null || true" EXIT
  sleep 2
  open "http://127.0.0.1:8742"
  wait $PID
fi
