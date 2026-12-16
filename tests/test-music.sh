#!/usr/bin/env bash
#
# test-music.sh - Smoke-test a running ACE-Step music API.
#
# ACE-Step is not an OpenAI chat endpoint, so test-query.sh can't exercise it.
# This script checks GET /health and GET /v1/models. It intentionally does not
# submit a generation job by default because even a short job downloads/loads
# large models and uses the GPU.
#
# Usage:
#   ./tests/test-music.sh [OPTIONS]
#
# Options:
#   -p, --port PORT     Target host port. Default: 8013
#   -h, --host HOST     Host or IP. Default: $REMOTE_HOST or `ai`
#       --HOST HOST     Same as --host (overrides the `ai` default).
#   -k, --api-key KEY   Bearer token for ACESTEP_API_KEY-protected servers.
#       --help          Show usage and exit.
#
# Environment:
#   REMOTE_HOST         Default host when -h is not passed (default: ai).
#   ACESTEP_API_KEY     Bearer token used when the server enables auth.
#   CONNECT_TIMEOUT     Curl --connect-timeout in seconds (default: 5).
#   MAX_TIME            Curl --max-time in seconds (default: 30).
#
# Examples:
#   ./tests/test-music.sh              # ping ai:8013
#   ./tests/test-music.sh -h localhost # server running on this machine
#   ./tests/test-music.sh -p 9013      # custom port
#
set -uo pipefail
REMOTE_HOST="${REMOTE_HOST:-ai}"
CONNECT_TIMEOUT="${CONNECT_TIMEOUT:-5}"
MAX_TIME="${MAX_TIME:-30}"
usage() { echo "Usage: $0 [-p PORT] [-h HOST] [-k ACESTEP_API_KEY]"; exit 0; }
TARGET_PORT=""
API_KEY="${ACESTEP_API_KEY:-}"
while [[ $# -gt 0 ]]; do case $1 in -h|--host|--HOST) REMOTE_HOST="$2"; shift 2;; -p|--port) TARGET_PORT="$2"; shift 2;; -k|--api-key) API_KEY="$2"; shift 2;; --help) usage;; *) echo "unknown arg: $1" >&2; exit 2;; esac; done
TARGET_PORT="${TARGET_PORT:-8013}"
BASE_URL="http://${REMOTE_HOST}:${TARGET_PORT}"

curl_err() {
  case "$1" in
    6)  echo "could not resolve host '${REMOTE_HOST}' (DNS failure)";;
    7)  echo "connection refused — nothing listening on ${REMOTE_HOST}:${TARGET_PORT}, or firewall blocking it";;
    28) echo "timed out after ${MAX_TIME}s — host reachable but no response";;
    35) echo "TLS/SSL handshake failed";;
    52) echo "server returned empty reply (crashed or not an HTTP server?)";;
    56) echo "receive error — connection dropped mid-response";;
    *)  echo "curl exit code $1";;
  esac
}

do_curl() {
  local url="$1"
  local err_file response
  err_file="$(mktemp)"
  local -a auth_args=()
  if [ -n "$API_KEY" ]; then
    auth_args=(-H "Authorization: Bearer $API_KEY")
  fi
  response=$(curl -sS --connect-timeout "$CONNECT_TIMEOUT" --max-time "$MAX_TIME" \
    -w "\n%{http_code}" "${auth_args[@]}" "$url" 2>"$err_file")
  CURL_EXIT=$?
  CURL_ERR="$(cat "$err_file")"
  rm -f "$err_file"
  if [ "$CURL_EXIT" -ne 0 ]; then
    HTTP_CODE=""; BODY=""
    return 1
  fi
  HTTP_CODE="$(printf '%s' "$response" | tail -n1)"
  BODY="$(printf '%s' "$response" | sed '$d')"
  return 0
}

fail() { echo "FAIL: $1"; exit 1; }

echo "=== Host: $REMOTE_HOST | Port: $TARGET_PORT ==="

if ! do_curl "${BASE_URL}/health"; then
  fail "GET /health failed — $(curl_err "$CURL_EXIT")
       curl: $CURL_ERR"
fi
[ "$HTTP_CODE" = "200" ] || fail "GET /health returned HTTP $HTTP_CODE: ${BODY:0:300}"
echo "health: $BODY"

if ! do_curl "${BASE_URL}/v1/models"; then
  fail "GET /v1/models failed — $(curl_err "$CURL_EXIT")
       curl: $CURL_ERR"
fi
[ "$HTTP_CODE" = "200" ] || fail "GET /v1/models returned HTTP $HTTP_CODE: ${BODY:0:500}"

if command -v jq >/dev/null 2>&1; then
  code=$(printf '%s' "$BODY" | jq -r '.code // empty' 2>/dev/null)
  [ -z "$code" ] || [ "$code" = "200" ] || fail "/v1/models wrapper code is $code"
  printf '%s' "$BODY" | jq '.data // .' 2>/dev/null || printf '%s\n' "$BODY"
else
  printf '%s\n' "$BODY"
fi

echo "OK (200): ACE-Step music API is responding"
