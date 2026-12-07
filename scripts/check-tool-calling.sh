#!/usr/bin/env bash
#
# Tool-calling capability scanner
#
# Scans Hugging Face metadata before downloading model weights. With no
# arguments, audits the ACCT/MODEL defaults in scripts/model-*.sh. With one or
# more repo ids, scans those repos instead.
#
# Examples:
#   ./scripts/check-tool-calling.sh
#   ./scripts/check-tool-calling.sh Qwen/Qwen3-Coder-Next-FP8
#   ./scripts/check-tool-calling.sh --json cyankiwi/Qwen3-Coder-Next-AWQ-4bit
#   ./scripts/check-tool-calling.sh --strict
#
# HUGGING_FACE_HUB_TOKEN/HF_TOKEN is used when present for gated/private repos.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

exec python3 "$REPO_ROOT/libexec/tool-calling-scan.py" "$@"
