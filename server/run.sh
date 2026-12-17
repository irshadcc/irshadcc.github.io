#!/usr/bin/env bash
# Run the model explorer server (server/model_explorer) on http://127.0.0.1:8000.
#
# Usage:
#   ./server/run.sh                 # create .venv if needed, install requirements, start
#   ./server/run.sh --reload        # extra arguments are passed to uvicorn
#   PORT=9000 ./server/run.sh       # change the port (HOST to change the bind address)
#   PYTHON=python3.11 ./server/run.sh
#   ./server/run.sh selftest        # run `python -m model_explorer.selftest` instead
#
# The virtual environment lives in server/.venv. Requirements are reinstalled only when
# requirements.txt changes. Set USE_SYSTEM_PYTHON=1 to skip the venv and use an existing env.
set -euo pipefail

SERVER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SERVER_DIR"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
PYTHON="${PYTHON:-python3}"
VENV_DIR="$SERVER_DIR/.venv"

if [[ "${USE_SYSTEM_PYTHON:-0}" != "1" ]]; then
  if [[ ! -x "$VENV_DIR/bin/python" ]]; then
    echo "Creating virtual environment in $VENV_DIR"
    "$PYTHON" -m venv "$VENV_DIR"
  fi
  PY="$VENV_DIR/bin/python"

  # Reinstall only when requirements.txt changed since the last install.
  STAMP="$VENV_DIR/.requirements.sha"
  REQ_HASH="$(shasum requirements.txt | cut -d' ' -f1)"
  if [[ ! -f "$STAMP" || "$(cat "$STAMP")" != "$REQ_HASH" ]]; then
    echo "Installing requirements"
    "$PY" -m pip install --upgrade pip >/dev/null
    "$PY" -m pip install -r requirements.txt
    echo "$REQ_HASH" > "$STAMP"
  fi
else
  PY="$PYTHON"
fi

if [[ "${1:-}" == "selftest" ]]; then
  shift
  exec "$PY" -m model_explorer.selftest "$@"
fi

echo "Model explorer server on http://$HOST:$PORT (open /demo/model-explorer in the dev site)"
exec "$PY" -m uvicorn model_explorer.app:app --host "$HOST" --port "$PORT" "$@"
