#!/usr/bin/env bash
#
# Music Model Runner — ACE-Step 1.5 text-to-music REST API
#
# Serves ACE-Step 1.5 (ACE-Music/ACE-Step-1.5) as a native Python process.
# ACE-Step is a diffusion-transformer music generator with an optional 5Hz
# language-model planner. It is not OpenAI-audio-compatible: clients submit
# asynchronous generation tasks and poll for completion.
#
# Why a native process instead of Docker:
#   - ACE-Step explicitly supports Linux aarch64 CUDA (DGX Spark/GB10) and
#     Apple Silicon MLX through uv-managed dependencies
#   - the prebuilt upstream GHCR image is linux/amd64 only, so it cannot run
#     natively on the GB10
#   - the upstream Dockerfile builds from the same uv lockfile this runner uses
#
# Port: 8013 (unique; ACE-Step's upstream default 8001 collides with model-code)
# API:  GET  /health          — liveness
#       GET  /v1/models       — loaded/available music model metadata
#       POST /release_task    — submit music generation
#       POST /query_result    — poll task status/result
#       GET  /v1/audio?path=… — download generated audio
#
# Usage:
#   ./scripts/model-music.sh                     # start API on port 8013
#   HOST_PORT=9013 ./scripts/model-music.sh      # custom port
#   ACESTEP_CONFIG_PATH=acestep-v15-turbo ./scripts/model-music.sh
#   ACESTEP_INIT_LLM=false ./scripts/model-music.sh   # DiT-only, lower VRAM
#
# Test:
#   ./tests/test-music.sh -h localhost -p 8013
#
# Example generation:
#   curl -X POST http://localhost:8013/release_task \
#     -H 'Content-Type: application/json' \
#     -d '{"prompt":"upbeat instrumental synthwave","audio_duration":10,"batch_size":1}'
#   curl -X POST http://localhost:8013/query_result \
#     -H 'Content-Type: application/json' \
#     -d '{"task_id_list":["<task_id>"]}'
#
# Security note: ACE-Step exposes generation, model-management, and training
# routes. Like the other playground endpoints it is unauthenticated unless
# ACESTEP_API_KEY is set. Prefer setting ACESTEP_API_KEY in .env when binding
# beyond loopback, and keep the service on a tailnet/LAN you trust.
#
# Useful environment overrides:
#   HOST_PORT                    client/API port (default: 8013)
#   ACESTEP_HOST                 bind address (default: 0.0.0.0)
#   ACESTEP_HOME                 install/cache root (default: $LOCAL_CACHE_DIR/acestep-1.5,
#                                or ~/.cache/acestep-1.5 when LOCAL_CACHE_DIR is unset)
#   ACESTEP_CHECKPOINTS_DIR      model checkpoint cache (default: $ACESTEP_HOME/checkpoints)
#   ACESTEP_CONFIG_PATH          DiT model (NVIDIA default: acestep-v15-xl-turbo;
#                                other systems: acestep-v15-turbo)
#   ACESTEP_CONFIG_PATH2/3       optional extra DiT slots for /v1/models selection
#   ACESTEP_INIT_LLM             auto|true|false (default: auto)
#   ACESTEP_LM_MODEL_PATH        acestep-5Hz-lm-0.6B, 1.7B, or 4B (default: auto by VRAM)
#   ACESTEP_LM_BACKEND           vllm|pt|mlx (default: auto by platform/VRAM)
#   ACESTEP_NO_INIT              true lazy-loads models on first request (default);
#                                false loads models during server startup
#   ACESTEP_API_KEY              optional bearer/API token for all protected routes
#   ACESTEP_DOWNLOAD_SOURCE      auto|huggingface|modelscope (default: auto)
#   ACESTEP_REF                  source commit pin (default: ca1e85fe…, functionally
#                                identical to 2026-12-14 HEAD except a README commit)
#   ACESTEP_UPDATE               set 1 to re-fetch the pinned commit before launch
#
# See:
#   - https://github.com/ACE-Music/ACE-Step-1.5
#   - https://github.com/ACE-Music/ACE-Step-1.5/blob/main/docs/en/API.md
#   - https://github.com/ACE-Music/ACE-Step-1.5/blob/main/docs/en/GPU_COMPATIBILITY.md
#

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../libexec/runner-lib.sh
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
RUNTIME="${RUNTIME:-native}"
source "$REPO_ROOT/libexec/runner-lib.sh"

ACESTEP_REPO_URL="${ACESTEP_REPO_URL:-https://github.com/ACE-Music/ACE-Step-1.5.git}"
# Pinned source. This is the newest code commit as of 2026-12-15; the only
# later upstream commit is README-only. Pinning keeps uv.lock and server behavior
# reproducible while still using a commit old enough to have seen upstream review.
ACESTEP_REF="${ACESTEP_REF:-ca1e85fe9430179831e6bc6be790c332190a3866}"
ACESTEP_UPDATE="${ACESTEP_UPDATE:-0}"
ACESTEP_PYTHON_VERSION="${ACESTEP_PYTHON_VERSION:-3.11}"

abs_path() {
  python3 -c 'import os, sys; print(os.path.abspath(os.path.expanduser(sys.argv[1])))' "$1"
}

configure_music() {
  local system
  system="$(detect_system)"
  echo "Detected system: $system"

  case "$system" in
    nvidia)
      # Primary target is GB10 128GB. XL turbo trades ~4 GB more DiT VRAM than
      # the 2B turbo for higher audio quality while keeping 8-step generation.
      ACESTEP_CONFIG_PATH="${ACESTEP_CONFIG_PATH:-acestep-v15-xl-turbo}"
      ;;
    apple-silicon|vulkan|cpu)
      # Keep the lighter 2B turbo default outside the GB10-class NVIDIA target.
      ACESTEP_CONFIG_PATH="${ACESTEP_CONFIG_PATH:-acestep-v15-turbo}"
      ;;
    *)
      echo "Error: Unsupported system '$system' for ACE-Step music." >&2
      exit 1
      ;;
  esac

  HOST_PORT="${HOST_PORT:-8013}"
  ACESTEP_HOST="${ACESTEP_HOST:-${ACESTEP_API_HOST:-0.0.0.0}}"
  ACESTEP_HOME="$(abs_path "${ACESTEP_HOME:-${LOCAL_CACHE_DIR:-$HOME/.cache}/acestep-1.5}")"
  ACESTEP_SRC_DIR="$(abs_path "${ACESTEP_SRC_DIR:-$ACESTEP_HOME/src}")"
  ACESTEP_CHECKPOINTS_DIR="$(abs_path "${ACESTEP_CHECKPOINTS_DIR:-$ACESTEP_HOME/checkpoints}")"
  ACESTEP_INIT_LLM="${ACESTEP_INIT_LLM:-auto}"
  ACESTEP_NO_INIT="${ACESTEP_NO_INIT:-true}"
  ACESTEP_DOWNLOAD_SOURCE="${ACESTEP_DOWNLOAD_SOURCE:-auto}"
  TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

  # load_env() sources .env into shell variables without exporting them. Export
  # the ACESTEP_* namespace so every documented upstream override reaches the
  # Python server, and normalize the Hugging Face token for model downloads.
  local acestep_var
  while IFS= read -r acestep_var; do
    export "${acestep_var?}"
  done < <(compgen -v ACESTEP_)
  export TOKENIZERS_PARALLELISM

  local token
  token="$(hf_token)"
  if [ -n "$token" ]; then
    export HF_TOKEN="$token" HUGGING_FACE_HUB_TOKEN="$token" HF_HUB_TOKEN="$token"
  fi

  # Name matched by stop_existing_container()'s native pgrep path. The server
  # is launched with `python -m acestep.api_server`, so this string is in argv.
  MUSIC_CONTAINER_NAME="${MUSIC_CONTAINER_NAME:-acestep.api_server}"
}

prepare_acestep_dirs() {
  if ! mkdir -p "$ACESTEP_HOME" "$ACESTEP_CHECKPOINTS_DIR" 2>/dev/null; then
    echo "Error: cannot create ACE-Step cache directories under $ACESTEP_HOME" >&2
    echo "Set LOCAL_CACHE_DIR or ACESTEP_HOME to a writable external-cache path." >&2
    exit 1
  fi
}

ensure_acestep_checkout() {
  command -v git >/dev/null 2>&1 || {
    echo "Error: git is required to fetch ACE-Step." >&2
    exit 1
  }

  if [ ! -d "$ACESTEP_SRC_DIR/.git" ]; then
    echo "Cloning ACE-Step 1.5 into $ACESTEP_SRC_DIR"
    mkdir -p "$(dirname "$ACESTEP_SRC_DIR")"
    git clone --filter=blob:none --no-checkout "$ACESTEP_REPO_URL" "$ACESTEP_SRC_DIR"
  fi

  if ! git -C "$ACESTEP_SRC_DIR" cat-file -e "$ACESTEP_REF^{commit}" 2>/dev/null || [ "$ACESTEP_UPDATE" = "1" ]; then
    echo "Fetching pinned ACE-Step commit: $ACESTEP_REF"
    git -C "$ACESTEP_SRC_DIR" fetch --filter=blob:none --depth=1 origin "$ACESTEP_REF"
  fi

  if ! git -C "$ACESTEP_SRC_DIR" diff --quiet || ! git -C "$ACESTEP_SRC_DIR" diff --cached --quiet; then
    echo "Error: $ACESTEP_SRC_DIR has tracked local modifications." >&2
    echo "Commit/stash them or point ACESTEP_SRC_DIR elsewhere; the managed checkout must stay clean." >&2
    exit 1
  fi

  local current
  current="$(git -C "$ACESTEP_SRC_DIR" rev-parse HEAD 2>/dev/null || true)"
  if [ "$current" != "$ACESTEP_REF" ]; then
    git -C "$ACESTEP_SRC_DIR" checkout --detach "$ACESTEP_REF"
  fi
}

ensure_acestep_environment() {
  command -v uv >/dev/null 2>&1 || {
    echo "Error: uv is required for ACE-Step." >&2
    echo "Install with: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
    echo "Or enter this repo's devbox environment, which includes uv." >&2
    exit 1
  }

  echo "Syncing ACE-Step Python environment (uv lockfile, Python $ACESTEP_PYTHON_VERSION)"
  (cd "$ACESTEP_SRC_DIR" && uv sync --frozen --no-dev --python "$ACESTEP_PYTHON_VERSION")
}

usage() {
  cat <<'EOF'
Usage: ./scripts/model-music.sh [--help]

Starts the ACE-Step 1.5 asynchronous music-generation API on port 8013.
Configuration is environment-driven; see the header comments in this script or
the README's music-generation section.
EOF
}

main() {
  case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    "") ;;
    *) echo "Error: unknown argument '$1'." >&2; usage >&2; exit 2 ;;
  esac

  load_env
  configure_music

  echo "ACE-Step source: $ACESTEP_SRC_DIR @ $ACESTEP_REF"
  echo "ACE-Step checkpoints: $ACESTEP_CHECKPOINTS_DIR"
  echo "ACE-Step API: http://$ACESTEP_HOST:$HOST_PORT"
  echo "ACE-Step DiT model: $ACESTEP_CONFIG_PATH"
  if [ -n "${ACESTEP_API_KEY:-}" ]; then
    echo "ACE-Step API key: configured"
  else
    echo "ACE-Step API key: (disabled — set ACESTEP_API_KEY for authenticated access)"
  fi

  prepare_acestep_dirs
  ensure_acestep_checkout
  ensure_acestep_environment
  setup_huggingface
  clear_caches
  stop_existing_container "$MUSIC_CONTAINER_NAME"

  cd "$ACESTEP_SRC_DIR"
  run_native "$MUSIC_CONTAINER_NAME" "$HOST_PORT" \
    uv run --no-sync python -m acestep.api_server \
      --host "$ACESTEP_HOST" \
      --port "$HOST_PORT"
}

main "$@"
