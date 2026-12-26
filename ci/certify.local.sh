#!/usr/bin/env bash
set -euo pipefail

_CI_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO=$(git rev-parse --show-toplevel 2>/dev/null || dirname "$_CI_DIR")
IMG=${CERTIFY_IMAGE_PY:-python:3.11-slim}
PIP_CACHE="${HOME}/.cache/pip"
mkdir -p "$PIP_CACHE"

echo "  stack: python:3.11-slim, pytest (structured-llm-output)"

docker run --rm \
  -v "$REPO":/app \
  -v "$PIP_CACHE":/root/.cache/pip \
  -w /app \
  -e TESTING=true -e CI=true \
  "$IMG" bash -lc '
    set -e
    pip install --quiet --upgrade pip setuptools wheel
    pip install --quiet -e ".[dev]" 2>/dev/null || (pip install --quiet -e . && pip install --quiet pytest)
    python -m pytest tests/ -q --tb=short
  '
