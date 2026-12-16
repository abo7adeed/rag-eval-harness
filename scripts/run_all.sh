#!/usr/bin/env bash
# Download the data if needed, run the full evaluation, then the tests.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m rag_eval.cli evaluate
python -m pytest -q
