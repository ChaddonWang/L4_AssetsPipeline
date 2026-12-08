#!/usr/bin/env bash
set -euo pipefail
PREVIEW_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$PREVIEW_DIR/../.." && pwd)"
if [[ -z "${PREVIEW_PYTHON:-}" ]]; then
  PREVIEW_PYTHON="$PROJECT_DIR/.venv/bin/python"
  if [[ ! -x "$PREVIEW_PYTHON" ]]; then
    PREVIEW_PYTHON=python3
  fi
fi
exec "$PREVIEW_PYTHON" "$PREVIEW_DIR/server.py" "$@"
