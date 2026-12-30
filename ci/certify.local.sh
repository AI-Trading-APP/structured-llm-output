#!/usr/bin/env bash
set -euo pipefail

_CI_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO=$(git rev-parse --show-toplevel 2>/dev/null || dirname "$_CI_DIR")
WS="$(dirname "$REPO")"
IMG=${CERTIFY_IMAGE_PY:-python:3.11-slim}
PIP_CACHE="${HOME}/.cache/pip"
GOLDEN="${SLO_GOLDEN_DATA:-$WS/AITradingAPP/specs/structured-llm-output/golden-data.json}"
mkdir -p "$PIP_CACHE"

echo "  stack: python:3.11-slim, pytest (structured-llm-output)"

GOLDEN_ARGS=()
if [ -f "$GOLDEN" ]; then
  GOLDEN_ARGS=(-v "$GOLDEN:/golden/golden-data.json:ro" -e "SLO_GOLDEN_DATA=/golden/golden-data.json")
fi

docker run --rm \
  -v "$REPO":/app \
  -v "$PIP_CACHE":/root/.cache/pip \
  "${GOLDEN_ARGS[@]}" \
  -w /app \
  -e TESTING=true -e CI=true \
  "$IMG" bash -lc '
    set -e
    pip install --quiet --upgrade pip setuptools wheel
    pip install --quiet -e ".[dev]" 2>/dev/null || (pip install --quiet -e . && pip install --quiet pytest)
    python -m pytest tests/ -q --tb=short
  '
