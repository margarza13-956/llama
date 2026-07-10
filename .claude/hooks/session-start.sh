#!/bin/bash
# SessionStart hook: install the llama package and its dependencies so that
# Claude Code on the web can run the examples and import the package without a
# manual setup step.
#
# Idempotent and non-interactive: safe to run on every session start.
set -euo pipefail

# Only run in the remote (Claude Code on the web) environment. Locally, users
# manage their own conda/venv per the README, so we don't touch their setup.
if [ "${CLAUDE_CODE_REMOTE:-}" != "true" ]; then
  exit 0
fi

cd "${CLAUDE_PROJECT_DIR:-.}"

# Install the package in editable mode. This pulls in the pinned dependencies
# from requirements.txt (torch, fairscale, fire, sentencepiece) and exposes the
# `llama` package on the import path.
python3 -m pip install -e .
