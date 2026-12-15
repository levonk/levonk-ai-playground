#!/usr/bin/env bash
#
# Learning Model Runner — SmallTide Qwen4 serving + Tsuki continual learning
#
# This is intentionally different from the other model-*.sh runners: it manages
# two cooperating native processes rather than one Docker runtime:
#
#   1. `tsuki serve` — SmallTide's OpenAI-compatible Qwen4 server with Tsuki's
#      in-process dream host enabled. Serving stays on the internal port
#      (default 127.0.0.1:8011).
#   2. `python -m tsuki proxy` — the waking-log proxy and nightly dream timer.
#      This is the endpoint clients should use (default 127.0.0.1:8012).
#
# The proxy records traffic for learning. It has no authentication of its own,
# so both listeners default to loopback. Bind a tailnet-only interface explicitly
# if remote access is required; do not expose these ports on a LAN.
#
# NVIDIA-only: SmallTide serving can run on AMD RDNA 4, but Tsuki's native
# Qwen4 dream/training path currently path-depends on SmallTide's CUDA backend.
# The primary target remains DGX Spark GB10 (aarch64, sm_121, CUDA 12.9+).
#
# Base model choices:
#   LEARNING_BASE=abliterated (default) Nu0p/Qwen4-35B-A3B-Abliterated-NVFP4
#                             — explicit abliterated NVFP4 conversion in the
#                               exact RadixArk layout, with honesty-protected
#                               abliteration, edit-preserving FP4 rounding, and
#                               published held-out refusal/KL measurements.
#   LEARNING_BASE=unbound     raspy135/Qwen4-35B-A3B-Unbound-NVFP4
#                             — uncensored/abliterated-adjacent fallback
#                               published by the SmallTide/Tsuki author whose
#                               code is already being executed here.
#   LEARNING_BASE=stock       RadixArk/Qwen4-35B-A3B-NVFP4 — aligned stock base.
#   LEARNING_MODEL_REPO=org/repo — another exact-layout 11-shard NVFP4 repo.
#
# The current Huihui-Qwen3.8-27B-abliterated endpoint is NOT compatible with
# Tsuki's native trainer: it is the wrong architecture. Exact-layout
# Qwen4-35B-A3B derivatives are required. BF16 derivatives may work after a
# manual download/pack, but this script's automatic downloader only supports
# the 11-shard NVFP4 layout; use LEARNING_SKIP_DOWNLOAD=1 for a manual BF16
# experiment after reading note-tsuki-smalltide-continual-rl.md.
#
# Actions:
#   ./scripts/model-learning.sh start       bootstrap if needed, then start both services
#   ./scripts/model-learning.sh stop        stop proxy and server
#   ./scripts/model-learning.sh restart     stop, bootstrap/check, start
#   ./scripts/model-learning.sh status      process and endpoint status
#   ./scripts/model-learning.sh smoke       send a fixed one-turn chat request to the proxy
#   ./scripts/model-learning.sh dream       run one learning cycle in the foreground
#   ./scripts/model-learning.sh rollback    roll back overlays/current to the previous version
#   ./scripts/model-learning.sh canaries    regenerate base canaries for a substituted base
#   ./scripts/model-learning.sh logs        tail server and proxy logs (use -f to follow)
#   ./scripts/model-learning.sh bootstrap   clone/build/download/configure without starting
#
# Useful environment overrides:
#   HOST_PORT / LEARNING_PROXY_PORT   client-facing proxy port (default 8012)
#   LEARNING_SERVER_PORT              internal SmallTide port (default 8011)
#   LEARNING_PROXY_HOST               proxy bind address (default 127.0.0.1)
#   LEARNING_SERVER_HOST              server bind address (default 127.0.0.1)
#   LEARNING_HOME                     install/cache root (default ~/.cache/tsuki-smalltide)
#   LEARNING_MODEL_REPO               exact Hugging Face repo (overrides LEARNING_BASE)
#   LEARNING_DREAM_AT                 HH:MM or off (default 02:30)
#   LEARNING_IDLE_MINS                idle minutes before nightly dream (default 20)
#   LEARNING_SLEEP_ARGS               extra `tsuki sleep` flags for nightly/manual dreams
#   LEARNING_AUTO_CANARIES=0          skip first-start canary generation for non-stock bases
#   LEARNING_SKIP_DFLASH2=1           omit the optional DFlash2 drafter download
#   LEARNING_UPDATE=1                 checkout the pinned upstream commits again
#

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../libexec/runner-lib.sh
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
source "$REPO_ROOT/libexec/runner-lib.sh"

usage() {
  sed -n '2,63p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

die() {
  echo "[model-learning] error: $*" >&2
  exit 1
}

note() {
  echo "[model-learning] $*"
}

abs_path() {
  python3 -c 'import os, sys; print(os.path.abspath(os.path.expanduser(sys.argv[1])))' "$1"
}

action="${1:-start}"
if [ "$action" = "-h" ] || [ "$action" = "--help" ] || [ "$action" = "help" ]; then
  usage
  exit 0
fi
if [ $# -gt 0 ]; then
  shift
fi

load_env

# Pinned because neither upstream project publishes versioned release tags for
# the source-build path this script uses. Refresh deliberately after review.
SMALLTIDE_REF="${SMALLTIDE_REF:-a5023cf19eadb36c298e7956fa747d851685e1fb}"
TSUKI_REF="${TSUKI_REF:-fa9e282ad0081b01b8f11f4d238dead4b9356079}"
SMALLTIDE_REPO_URL="${SMALLTIDE_REPO_URL:-https://github.com/raspy135/SmallTide.git}"
TSUKI_REPO_URL="${TSUKI_REPO_URL:-https://github.com/raspy135/tsuki.git}"

if [ -z "${LEARNING_MODEL_REPO:-}" ]; then
  case "${LEARNING_BASE:-abliterated}" in
    abliterated)
      LEARNING_MODEL_REPO="Nu0p/Qwen4-35B-A3B-Abliterated-NVFP4"
      # Fallback (previous default): uncomment the line below and comment out
      # the line above, or run with LEARNING_BASE=unbound — see the header.
      # LEARNING_MODEL_REPO="raspy135/Qwen4-35B-A3B-Unbound-NVFP4"
      ;;
    unbound)
      LEARNING_MODEL_REPO="raspy135/Qwen4-35B-A3B-Unbound-NVFP4"
      ;;
    stock)
      LEARNING_MODEL_REPO="RadixArk/Qwen4-35B-A3B-NVFP4"
      ;;
    *)
      die "unknown LEARNING_BASE='${LEARNING_BASE:-}' (use abliterated, unbound, stock, or set LEARNING_MODEL_REPO)"
      ;;
  esac
fi

command -v python3 >/dev/null 2>&1 || die "python3 is required (3.11+ for the Tsuki proxy)"

LEARNING_HOME="$(abs_path "${LEARNING_HOME:-$HOME/.cache/tsuki-smalltide}")"
SMALLTIDE_DIR="$(abs_path "${SMALLTIDE_DIR:-$LEARNING_HOME/smalltide}")"
TSUKI_DIR="$(abs_path "${TSUKI_DIR:-$LEARNING_HOME/tsuki}")"
RUN_DIR="$(abs_path "${LEARNING_RUN_DIR:-$LEARNING_HOME/run}")"
LOG_DIR="$(abs_path "${LEARNING_LOG_DIR:-$LEARNING_HOME/logs}")"

repo_owner="${LEARNING_MODEL_REPO%%/*}"
repo_leaf="${LEARNING_MODEL_REPO##*/}"
if [ "$repo_owner" = "$LEARNING_MODEL_REPO" ] || [ -z "$repo_owner" ] || [ -z "$repo_leaf" ]; then
  die "LEARNING_MODEL_REPO must be org/repo, got '$LEARNING_MODEL_REPO'"
fi
safe_owner="$(printf '%s' "$repo_owner" | tr -c 'A-Za-z0-9._-' '_')"
safe_leaf="$(printf '%s' "$repo_leaf" | tr -c 'A-Za-z0-9._-' '_')"
model_key="${safe_owner}__${safe_leaf}"
LEARNING_MODEL_DIR="$(abs_path "${LEARNING_MODEL_DIR:-$SMALLTIDE_DIR/models/$model_key}")"
LEARNING_SMALLTIDE_ENV="$(abs_path "${LEARNING_SMALLTIDE_ENV:-$SMALLTIDE_DIR/.env.qwen4.learning}")"
TSUKI_ENV_FILE="$(abs_path "${TSUKI_ENV_FILE:-$TSUKI_DIR/tsuki.env}")"
OVERLAY_PATH="$TSUKI_DIR/overlays/current/overlay.safetensors"
CUSTOM_BASE_EVAL="$TSUKI_DIR/data/canaries/$model_key.broad50_base_eval.json"
LEARNING_BASE_MARKER="$TSUKI_DIR/data/model-learning-base"

SERVER_HOST="${LEARNING_SERVER_HOST:-127.0.0.1}"
SERVER_PORT="${LEARNING_SERVER_PORT:-8011}"
PROXY_HOST="${LEARNING_PROXY_HOST:-127.0.0.1}"
PROXY_PORT="${LEARNING_PROXY_PORT:-${HOST_PORT:-8012}}"
server_connect_host="$SERVER_HOST"
proxy_connect_host="$PROXY_HOST"
case "$server_connect_host" in 0.0.0.0|::|"") server_connect_host="127.0.0.1" ;; esac
case "$proxy_connect_host" in 0.0.0.0|::|"") proxy_connect_host="127.0.0.1" ;; esac
SERVER_URL="http://$server_connect_host:$SERVER_PORT"
PROXY_URL="http://$proxy_connect_host:$PROXY_PORT"

LEARNING_DREAM_AT="${LEARNING_DREAM_AT:-02:30}"
LEARNING_IDLE_MINS="${LEARNING_IDLE_MINS:-20}"
LEARNING_DREAM_WINDOW_HOURS="${LEARNING_DREAM_WINDOW_HOURS:-2}"
LEARNING_START_TIMEOUT="${LEARNING_START_TIMEOUT:-900}"
LEARNING_DOWNLOAD_PARALLEL="${LEARNING_DOWNLOAD_PARALLEL:-4}"
LEARNING_CANARY_MAX_TOKENS="${LEARNING_CANARY_MAX_TOKENS:-512}"
LEARNING_CANARY_CONCURRENCY="${LEARNING_CANARY_CONCURRENCY:-4}"
LEARNING_AUTO_CANARIES="${LEARNING_AUTO_CANARIES:-1}"
LEARNING_SKIP_DFLASH2="${LEARNING_SKIP_DFLASH2:-0}"
LEARNING_SLEEP_ARGS="${LEARNING_SLEEP_ARGS:-}"
LEARNING_REDACT="${LEARNING_REDACT:-(sk-[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|xox[baprs]-[A-Za-z0-9-]{10,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)}"

SERVER_PID_FILE="$RUN_DIR/server.pid"
PROXY_PID_FILE="$RUN_DIR/proxy.pid"
SERVER_LOG="$LOG_DIR/server.log"
PROXY_LOG="$LOG_DIR/proxy.log"

pid_from_file() {
  local file="$1" pid=""
  [ -f "$file" ] || return 1
  pid="$(cat "$file" 2>/dev/null || true)"
  [[ "$pid" =~ ^[0-9]+$ ]] || return 1
  printf '%s\n' "$pid"
}

pid_running() {
  local pid=""
  pid="$(pid_from_file "$1")" || return 1
  kill -0 "$pid" 2>/dev/null || return 1
  # PID files can survive reboots and PIDs can be reused. On Linux, require the
  # process environment to carry this install root as a lightweight identity check
  # before status/stop decisions trust the pid file.
  if [ -r "/proc/$pid/environ" ]; then
    tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | grep -qxF "LEARNING_HOME=$LEARNING_HOME" || return 1
  fi
}

set_env_line() {
  local file="$1" key="$2" value="$3" tmp
  mkdir -p "$(dirname "$file")"
  touch "$file"
  tmp="$(mktemp)"
  awk -v k="$key" -v v="$value" '
    !done && $0 ~ "^[[:space:]]*#?[[:space:]]*" k "=" { print k "=" v; done=1; next }
    { print }
    END { if (!done) print k "=" v }
  ' "$file" > "$tmp"
  cat "$tmp" > "$file"
  rm -f "$tmp"
}

require_nvidia_cuda_host() {
  local system
  system="$(detect_system)"
  if [ "$system" != "nvidia" ]; then
    die "Tsuki's native Qwen4 training path requires an NVIDIA CUDA host; detected '$system'. Apple Silicon and AMD RDNA 4 are not supported for dreaming."
  fi
  command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi not found"
  nvidia-smi >/dev/null 2>&1 || die "nvidia-smi cannot communicate with the NVIDIA driver"
}

check_build_prerequisites() {
  require_nvidia_cuda_host
  command -v git >/dev/null 2>&1 || die "git is required"
  command -v curl >/dev/null 2>&1 || die "curl is required"
  command -v cargo >/dev/null 2>&1 || die "Rust cargo is required (install Rust, then re-run bootstrap)"
  command -v rustc >/dev/null 2>&1 || die "rustc is required (install Rust, then re-run bootstrap)"
  if ! command -v nvcc >/dev/null 2>&1 && [ ! -x /usr/local/cuda/bin/nvcc ]; then
    die "CUDA nvcc not found. Install CUDA Toolkit 12.9+ for GB10/sm_121 and ensure nvcc is on PATH or at /usr/local/cuda/bin/nvcc."
  fi
  python3 - <<'PY' || die "Python 3.11+ is required for the Tsuki proxy"
import sys
raise SystemExit(0 if sys.version_info >= (3, 11) else 1)
PY

  if [ -z "${SMALLTIDE_CUDA_ARCH:-}" ]; then
    local cc
    cc="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d ' .' || true)"
    if [ -n "$cc" ]; then
      export SMALLTIDE_CUDA_ARCH="sm_$cc"
      note "CUDA kernel target: SMALLTIDE_CUDA_ARCH=$SMALLTIDE_CUDA_ARCH"
    fi
  fi

  # Tsuki's Cargo.toml hard-codes SmallTide as ../smalltide. Keep the source
  # checkouts in that exact sibling layout instead of failing halfway through a build.
  if [ "$SMALLTIDE_DIR" != "$(dirname "$TSUKI_DIR")/smalltide" ]; then
    die "Tsuki requires SmallTide at ../smalltide relative to the Tsuki checkout; got SMALLTIDE_DIR=$SMALLTIDE_DIR and TSUKI_DIR=$TSUKI_DIR"
  fi
}

ensure_repo() {
  local name="$1" url="$2" dir="$3" ref="$4" fresh=0 marker current
  if [ ! -d "$dir/.git" ]; then
    note "Cloning $name into $dir"
    mkdir -p "$(dirname "$dir")"
    git clone "$url" "$dir"
    fresh=1
  fi

  marker="$dir/.learning-managed-ref"
  current="$(git -C "$dir" rev-parse HEAD 2>/dev/null || true)"
  if [ "$fresh" -eq 1 ] || [ "${LEARNING_UPDATE:-0}" = "1" ] || { [ -f "$marker" ] && [ "$(cat "$marker" 2>/dev/null)" != "$ref" ]; }; then
    note "Checking out pinned $name commit $ref"
    git -C "$dir" fetch origin
    git -C "$dir" checkout --detach "$ref"
    printf '%s\n' "$ref" > "$marker"
  elif [ "$current" != "$ref" ]; then
    note "warning: $name is at $current, not pinned $ref; keeping it as-is."
    note "         Set LEARNING_UPDATE=1 to let this script checkout the pin."
  fi
}

model_is_downloaded() {
  local required_file
  for required_file in     config.json     generation_config.json     hf_quant_config.json     model.safetensors.index.json     preprocessor_config.json     processor_config.json     video_preprocessor_config.json     tokenizer_config.json     tiktoken.model; do
    [ -f "$LEARNING_MODEL_DIR/$required_file" ] || return 1
  done
  [ -f "$LEARNING_MODEL_DIR/tokenizer-compat/tokenizer.json" ] || [ -f "$LEARNING_MODEL_DIR/tokenizer.json" ] || return 1
  local i shard
  for i in {1..11}; do
    printf -v shard 'model-%05d-of-00011.safetensors' "$i"
    [ -f "$LEARNING_MODEL_DIR/$shard" ] || return 1
  done
  # curl -C - leaves partial files in place. Do not trust existence alone: parse
  # each safetensors header and require every tensor's declared byte range to be present.
  python3 - "$LEARNING_MODEL_DIR" >/dev/null 2>&1 <<'PY'
import json
import os
import struct
import sys

root = sys.argv[1]
try:
    for i in range(1, 12):
        path = os.path.join(root, f"model-{i:05d}-of-00011.safetensors")
        with open(path, "rb") as f:
            raw = f.read(8)
            if len(raw) != 8:
                raise SystemExit(1)
            header_len = struct.unpack("<Q", raw)[0]
            header = json.loads(f.read(header_len))
        data_start = 8 + header_len
        required = data_start
        for key, meta in header.items():
            if key == "__metadata__":
                continue
            offsets = meta.get("data_offsets")
            if isinstance(offsets, list) and len(offsets) == 2:
                required = max(required, data_start + int(offsets[1]))
        if os.path.getsize(path) < required:
            raise SystemExit(1)
except Exception:
    raise SystemExit(1)
PY
}

download_model() {
  if [ "${LEARNING_SKIP_DOWNLOAD:-0}" = "1" ]; then
    { [ -f "$LEARNING_MODEL_DIR/config.json" ] && [ -f "$LEARNING_MODEL_DIR/model.safetensors.index.json" ]; } || \
      die "LEARNING_SKIP_DOWNLOAD=1 but $LEARNING_MODEL_DIR is not a model checkpoint directory"
    [ -f "$LEARNING_MODEL_DIR/tokenizer-compat/tokenizer.json" ] || [ -f "$LEARNING_MODEL_DIR/tokenizer.json" ] || \
      die "LEARNING_SKIP_DOWNLOAD=1 but no tokenizer.json or tokenizer-compat/tokenizer.json exists under $LEARNING_MODEL_DIR"
    note "Using manually provisioned model directory: $LEARNING_MODEL_DIR"
    return
  fi

  if model_is_downloaded; then
    note "Model already present: $LEARNING_MODEL_DIR"
  else
    note "Downloading exact-layout NVFP4 checkpoint $LEARNING_MODEL_REPO (~47 GB, resumable)"
    note "Automatic download expects the 11-shard NVFP4 layout. For a manual BF16 experiment, download it yourself and set LEARNING_SKIP_DOWNLOAD=1."
    local args=(--out-dir "$LEARNING_MODEL_DIR" --repo "$LEARNING_MODEL_REPO" --parallel "$LEARNING_DOWNLOAD_PARALLEL")
    if [ "$LEARNING_SKIP_DFLASH2" = "1" ]; then
      args+=(--skip-dflash2)
    fi
    local token dflash_dir
    token="$(hf_token)"
    dflash_dir="$SMALLTIDE_DIR/models/Qwen4-35B-A3B-Dflash2"
    if [ -n "$token" ]; then
      HF_TOKEN="$token" SMALLTIDE_DFLASH2_DIR="$dflash_dir" "$SMALLTIDE_DIR/scripts/download_qwen4.sh" "${args[@]}"
    else
      SMALLTIDE_DFLASH2_DIR="$dflash_dir" "$SMALLTIDE_DIR/scripts/download_qwen4.sh" "${args[@]}"
    fi
  fi
}

validate_model_architecture() {
  python3 - "$LEARNING_MODEL_DIR/config.json" <<'PY'
import json
import sys

path = sys.argv[1]
try:
    cfg = json.load(open(path, encoding="utf-8"))
except Exception as exc:
    print(f"[model-learning] error: could not parse model config {path}: {exc}", file=sys.stderr)
    raise SystemExit(1)
text = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
required = {
    "hidden_size": 2048,
    "num_hidden_layers": 40,
    "num_experts": 256,
    "num_experts_per_tok": 8,
}
problems = []
if cfg.get("model_type") != "qwen4_moe":
    problems.append(f"model_type={cfg.get('model_type')!r} (expected 'qwen4_moe')")
for key, expected in required.items():
    if text.get(key) != expected:
        problems.append(f"text_config.{key}={text.get(key)!r} (expected {expected})")
if problems:
    print(
        "[model-learning] error: this checkpoint is not the exact Qwen4-35B-A3B architecture required by Tsuki native dreaming: " + "; ".join(problems),
        file=sys.stderr,
    )
    raise SystemExit(1)
PY
}

generate_smalltide_profile() {
  if [ ! -f "$LEARNING_SMALLTIDE_ENV" ] || [ "${LEARNING_FORCE_PROFILE:-0}" = "1" ]; then
    note "Generating SmallTide Qwen4 profile: $LEARNING_SMALLTIDE_ENV"
    mkdir -p "$SMALLTIDE_DIR"
    local args=(auto-profile --qwen4 --out "$LEARNING_SMALLTIDE_ENV")
    if [ "${LEARNING_FORCE_PROFILE:-0}" = "1" ]; then
      args+=(--force)
    fi
    if [ "$LEARNING_MODEL_REPO" = "RadixArk/Qwen4-35B-A3B-NVFP4" ]; then
      args+=(--stock)
    fi
    if [ "$LEARNING_SKIP_DFLASH2" = "1" ]; then
      args+=(--skip-dflash2)
    fi
    (cd "$SMALLTIDE_DIR" && ./smalltide.sh "${args[@]}")
  fi
}

sleep_args_with_canary() {
  local sleep_args_text="$LEARNING_SLEEP_ARGS"
  if [ -f "$CUSTOM_BASE_EVAL" ] && [[ "$sleep_args_text" != *"--base-eval"* ]]; then
    if [ -n "$sleep_args_text" ]; then
      sleep_args_text="$sleep_args_text "
    fi
    sleep_args_text="${sleep_args_text}--base-eval \"$CUSTOM_BASE_EVAL\""
  fi
  printf '%s\n' "$sleep_args_text"
}

check_base_state() {
  local recorded=""
  if [ -f "$LEARNING_BASE_MARKER" ]; then
    recorded="$(cat "$LEARNING_BASE_MARKER" 2>/dev/null || true)"
  fi
  if [ -n "$recorded" ] && [ "$recorded" != "$LEARNING_MODEL_REPO" ]; then
    die "Tsuki state in $TSUKI_DIR was initialized for '$recorded', not '$LEARNING_MODEL_REPO'. Overlays, skills, waking-derived replay state, and canaries are base-specific. Use a separate LEARNING_HOME for the other base (recommended; share LEARNING_MODEL_DIR if desired), or manually archive the old Tsuki state before switching."
  fi
  if [ -z "$recorded" ] && [ -f "$OVERLAY_PATH" ]; then
    die "found an existing Tsuki overlay at $OVERLAY_PATH but no base-model marker. Because overlays are base-specific, use a fresh LEARNING_HOME or manually verify/archive that state before switching."
  fi
}

record_base_state() {
  mkdir -p "$TSUKI_DIR/data"
  printf '%s\n' "$LEARNING_MODEL_REPO" > "$LEARNING_BASE_MARKER"
}

configure_smalltide_env() {
  local dflash_dir="$SMALLTIDE_DIR/models/Qwen4-35B-A3B-Dflash2"
  set_env_line "$LEARNING_SMALLTIDE_ENV" SMALLTIDE_ENGINE qwen4
  set_env_line "$LEARNING_SMALLTIDE_ENV" SMALLTIDE_BACKEND cuda
  set_env_line "$LEARNING_SMALLTIDE_ENV" SMALLTIDE_MODEL_DIR "$LEARNING_MODEL_DIR"
  set_env_line "$LEARNING_SMALLTIDE_ENV" SMALLTIDE_HOST "$SERVER_HOST"
  set_env_line "$LEARNING_SMALLTIDE_ENV" SMALLTIDE_PORT "$SERVER_PORT"
  set_env_line "$LEARNING_SMALLTIDE_ENV" SMALLTIDE_OVERLAY "$OVERLAY_PATH"
  if [ "$LEARNING_SKIP_DFLASH2" != "1" ]; then
    set_env_line "$LEARNING_SMALLTIDE_ENV" SMALLTIDE_DFLASH2_DIR "$dflash_dir"
  fi
}

configure_tsuki_env() {
  if [ ! -f "$TSUKI_ENV_FILE" ] && [ -f "$TSUKI_DIR/tsuki.env.example" ]; then
    cp "$TSUKI_DIR/tsuki.env.example" "$TSUKI_ENV_FILE"
  fi
  local sleep_args
  sleep_args="$(sleep_args_with_canary)"
  set_env_line "$TSUKI_ENV_FILE" TSUKI_PROXY_LISTEN "$PROXY_HOST:$PROXY_PORT"
  set_env_line "$TSUKI_ENV_FILE" TSUKI_SERVER "$SERVER_URL"
  set_env_line "$TSUKI_ENV_FILE" TSUKI_LOG_DIR "$TSUKI_DIR/data/waking_logs"
  set_env_line "$TSUKI_ENV_FILE" TSUKI_REDACT "$LEARNING_REDACT"
  set_env_line "$TSUKI_ENV_FILE" TSUKI_DREAM_AT "$LEARNING_DREAM_AT"
  set_env_line "$TSUKI_ENV_FILE" TSUKI_IDLE_MINS "$LEARNING_IDLE_MINS"
  set_env_line "$TSUKI_ENV_FILE" TSUKI_DREAM_WINDOW_HOURS "$LEARNING_DREAM_WINDOW_HOURS"
  set_env_line "$TSUKI_ENV_FILE" TSUKI_MODEL "qwen4-35b-a3b"
  set_env_line "$TSUKI_ENV_FILE" TSUKI_MODEL_DIR "$LEARNING_MODEL_DIR"
  set_env_line "$TSUKI_ENV_FILE" TSUKI_SLEEP_ARGS "$sleep_args"
}

build_smalltide() {
  note "Building SmallTide from source (cargo, incremental)"
  (cd "$SMALLTIDE_DIR" && cargo build --release -p smalltide-cli)
}

build_tsuki() {
  note "Building Tsuki from source (cargo, incremental)"
  (cd "$TSUKI_DIR" && ./install.sh \
    --smalltide-dir "$SMALLTIDE_DIR" \
    --dream-time "$LEARNING_DREAM_AT" \
    --idle-mins "$LEARNING_IDLE_MINS" \
    --no-env-patch)
}

bootstrap() {
  check_build_prerequisites
  mkdir -p "$LEARNING_HOME" "$RUN_DIR" "$LOG_DIR"
  ensure_repo SmallTide "$SMALLTIDE_REPO_URL" "$SMALLTIDE_DIR" "$SMALLTIDE_REF"
  ensure_repo Tsuki "$TSUKI_REPO_URL" "$TSUKI_DIR" "$TSUKI_REF"
  check_base_state
  build_smalltide
  generate_smalltide_profile
  download_model
  validate_model_architecture
  build_tsuki
  mkdir -p "$TSUKI_DIR/overlays/current" "$TSUKI_DIR/data/waking_logs" "$TSUKI_DIR/data/canaries"
  configure_smalltide_env
  configure_tsuki_env
  record_base_state
  note "Bootstrap complete"
  note "  SmallTide: $SMALLTIDE_DIR"
  note "  Tsuki:     $TSUKI_DIR"
  note "  Model:     $LEARNING_MODEL_REPO -> $LEARNING_MODEL_DIR"
}

wait_for_url() {
  local name="$1" url="$2" pidfile="$3" timeout="$4" elapsed=0
  while [ "$elapsed" -lt "$timeout" ]; do
    if curl -fsS --connect-timeout 1 --max-time 2 "$url" >/dev/null 2>&1; then
      return 0
    fi
    if ! pid_running "$pidfile"; then
      echo "[model-learning] error: $name exited before becoming ready" >&2
      return 1
    fi
    sleep 1
    elapsed=$((elapsed + 1))
  done
  echo "[model-learning] error: timed out after ${timeout}s waiting for $name at $url" >&2
  return 1
}

start_server() {
  if pid_running "$SERVER_PID_FILE"; then
    note "Server already running (pid $(cat "$SERVER_PID_FILE"))"
    return 0
  fi
  if curl -fsS --connect-timeout 1 --max-time 2 "$SERVER_URL/v1/models" >/dev/null 2>&1; then
    die "port $SERVER_PORT already answers /v1/models but is not managed by this script; change LEARNING_SERVER_PORT or stop the other service"
  fi

  local dflash_env=()
  if [ "$LEARNING_SKIP_DFLASH2" != "1" ]; then
    dflash_env=("SMALLTIDE_DFLASH2_DIR=$SMALLTIDE_DIR/models/Qwen4-35B-A3B-Dflash2")
  fi
  note "Starting tsuki-hosted SmallTide server on $SERVER_HOST:$SERVER_PORT"
  : >> "$SERVER_LOG"
  nohup env \
    "LEARNING_HOME=$LEARNING_HOME" \
    "SMALLTIDE_ENGINE=qwen4" \
    "SMALLTIDE_BACKEND=cuda" \
    "SMALLTIDE_MODEL_DIR=$LEARNING_MODEL_DIR" \
    "SMALLTIDE_HOST=$SERVER_HOST" \
    "SMALLTIDE_PORT=$SERVER_PORT" \
    "SMALLTIDE_OVERLAY=$OVERLAY_PATH" \
    "${dflash_env[@]}" \
    "$TSUKI_DIR/target/release/tsuki" serve "$LEARNING_SMALLTIDE_ENV" \
    </dev/null >>"$SERVER_LOG" 2>&1 &
  echo $! > "$SERVER_PID_FILE"

  if ! wait_for_url "SmallTide server" "$SERVER_URL/v1/models" "$SERVER_PID_FILE" "$LEARNING_START_TIMEOUT"; then
    tail -n 80 "$SERVER_LOG" >&2 || true
    exit 1
  fi
  SERVER_STARTED_HERE=1
}

start_proxy() {
  if pid_running "$PROXY_PID_FILE"; then
    note "Proxy already running (pid $(cat "$PROXY_PID_FILE"))"
    return 0
  fi
  if curl -fsS --connect-timeout 1 --max-time 2 "$PROXY_URL/tsuki/stats" >/dev/null 2>&1; then
    die "port $PROXY_PORT already answers /tsuki/stats but is not managed by this script; change LEARNING_PROXY_PORT or stop the other service"
  fi

  local sleep_args
  sleep_args="$(sleep_args_with_canary)"
  note "Starting Tsuki waking-log proxy on $PROXY_HOST:$PROXY_PORT"
  : >> "$PROXY_LOG"
  nohup env \
    "LEARNING_HOME=$LEARNING_HOME" \
    "TSUKI_ENV_FILE=$TSUKI_ENV_FILE" \
    "TSUKI_PROXY_LISTEN=$PROXY_HOST:$PROXY_PORT" \
    "TSUKI_SERVER=$SERVER_URL" \
    "TSUKI_LOG_DIR=$TSUKI_DIR/data/waking_logs" \
    "TSUKI_REDACT=$LEARNING_REDACT" \
    "TSUKI_DREAM_AT=$LEARNING_DREAM_AT" \
    "TSUKI_IDLE_MINS=$LEARNING_IDLE_MINS" \
    "TSUKI_DREAM_WINDOW_HOURS=$LEARNING_DREAM_WINDOW_HOURS" \
    "TSUKI_MODEL=qwen4-35b-a3b" \
    "TSUKI_MODEL_DIR=$LEARNING_MODEL_DIR" \
    "TSUKI_SLEEP_ARGS=$sleep_args" \
    "$TSUKI_DIR/tsuki-proxy.sh" \
    </dev/null >>"$PROXY_LOG" 2>&1 &
  echo $! > "$PROXY_PID_FILE"

  if ! wait_for_url "Tsuki proxy" "$PROXY_URL/tsuki/stats" "$PROXY_PID_FILE" 30; then
    tail -n 80 "$PROXY_LOG" >&2 || true
    exit 1
  fi
}

json_string() {
  python3 -c 'import json, sys; print(json.dumps(sys.argv[1]))' "$1"
}

post_overlay_reload() {
  local spec="$1" body response
  if [ "$spec" = "null" ]; then
    body='{"overlay":null}'
  else
    body="{\"overlay\":$(json_string "$spec")}"
  fi
  response="$(curl -fsS --connect-timeout 2 --max-time 130 \
    -H 'Content-Type: application/json' \
    -X POST -d "$body" \
    "$SERVER_URL/v1/overlay/reload")" || return 1
  if ! printf '%s' "$response" | python3 -c 'import json, sys; v=json.load(sys.stdin); raise SystemExit(0 if v.get("ok") is True else 1)' 2>/dev/null; then
    printf '%s\n' "$response" >&2
    return 1
  fi
  printf '%s\n' "$response"
}

generate_canaries() {
  if [ "${1:-}" != "--bootstrapped" ]; then
    bootstrap
  fi
  if ! curl -fsS --connect-timeout 1 --max-time 2 "$SERVER_URL/v1/models" >/dev/null 2>&1; then
    SERVER_STARTED_HERE=0
    start_server
  fi

  note "Generating broad50 base canaries for $LEARNING_MODEL_REPO"
  note "This temporarily clears the active overlay while measurements are collected, then restores it."
  mkdir -p "$TSUKI_DIR/data/canaries" "$RUN_DIR"
  local collect_out="$TSUKI_DIR/data/canaries/$model_key.broad50_collect.jsonl"
  local canary_tasks="$RUN_DIR/$model_key.broad50_prompts.jsonl"
  # broad50_prompts.jsonl carries per-task max_tokens=2048, which would override
  # collect's --max-tokens default. Copy it with the operator-selected cap so the
  # baseline only spends tokens the canary loader will mostly never inspect.
  python3 - "$TSUKI_DIR/canaries/broad50_prompts.jsonl" "$canary_tasks" "$LEARNING_CANARY_MAX_TOKENS" <<'PY'
import json
import sys

src, dst, max_tokens = sys.argv[1], sys.argv[2], int(sys.argv[3])
with open(src, encoding="utf-8") as fin, open(dst, "w", encoding="utf-8") as fout:
    for line in fin:
        row = json.loads(line)
        row["max_tokens"] = max_tokens
        fout.write(json.dumps(row, ensure_ascii=False) + "\n")
PY
  local had_overlay=0 rc=0
  if [ -f "$OVERLAY_PATH" ]; then
    had_overlay=1
  fi

  CANARY_RESTORE_NEEDED=0
  if [ "$had_overlay" -eq 1 ]; then
    post_overlay_reload null >/dev/null || die "could not clear overlay for base canary generation"
    CANARY_RESTORE_NEEDED=1
    trap 'if [ "${CANARY_RESTORE_NEEDED:-0}" = "1" ]; then post_overlay_reload "$OVERLAY_PATH" >/dev/null 2>&1 || true; fi' EXIT
  fi

  (cd "$TSUKI_DIR" && ./target/release/tsuki collect \
    --base-url "$SERVER_URL" \
    --model qwen4-35b-a3b \
    --tasks "$canary_tasks" \
    --out "$collect_out" \
    --group-size 1 \
    --concurrency "$LEARNING_CANARY_CONCURRENCY" \
    --max-tokens "$LEARNING_CANARY_MAX_TOKENS" \
    --temperature 0) || rc=$?

  if [ "$rc" -eq 0 ]; then
    (cd "$TSUKI_DIR" && python3 canaries/make_base_eval.py "$collect_out" "$CUSTOM_BASE_EVAL") || rc=$?
  fi

  if [ "$had_overlay" -eq 1 ]; then
    post_overlay_reload "$OVERLAY_PATH" >/dev/null || {
      echo "[model-learning] error: canaries generated but overlay reload failed; server is still on base weights" >&2
      exit 1
    }
    CANARY_RESTORE_NEEDED=0
    trap - EXIT
  fi
  [ "$rc" -eq 0 ] || die "canary generation failed"

  configure_tsuki_env
  note "Canary baseline written: $CUSTOM_BASE_EVAL"
  if pid_running "$PROXY_PID_FILE"; then
    note "Proxy is already running; restart it to pick up the new --base-eval setting."
  fi
}

maybe_generate_first_canaries() {
  local server_started_here="$1"
  case "$LEARNING_MODEL_REPO" in
    RadixArk/Qwen4-35B-A3B-NVFP4)
      return 0
      ;;
  esac
  [ -f "$CUSTOM_BASE_EVAL" ] && return 0
  if [ "$LEARNING_AUTO_CANARIES" != "1" ]; then
    note "warning: substituted base has no custom broad50 canary baseline. Nightly dreams will use Tsuki's stock baseline until you run '$0 canaries'; that baseline is not correct for this base."
    return 0
  fi
  if [ "$server_started_here" != "1" ]; then
    die "substituted base has no custom broad50 canary baseline, but the server was already running. Run '$0 canaries' at a quiet time, or stop the server and retry start."
  fi
  generate_canaries --bootstrapped
}

start_all() {
  bootstrap
  SERVER_STARTED_HERE=0
  start_server
  maybe_generate_first_canaries "$SERVER_STARTED_HERE"
  configure_tsuki_env
  start_proxy

  cat <<EOF

Learning endpoint ready:
  Client endpoint (use this):  $PROXY_URL/v1
  Internal SmallTide server:   $SERVER_URL/v1
  Model:                       qwen4-35b-a3b ($LEARNING_MODEL_REPO)
  Nightly dream:               $LEARNING_DREAM_AT after ${LEARNING_IDLE_MINS} idle minutes
  Logs:                        $LOG_DIR

Smoke test:
  ./scripts/model-learning.sh smoke

Privacy note: the proxy writes waking logs under $TSUKI_DIR/data/waking_logs.
#nolearn excludes a message from distillation/training, not from those logs.
Review TSUKI_REDACT and retention in $TSUKI_ENV_FILE before sensitive use.
EOF
}

stop_pid_file() {
  local name="$1" file="$2" pid i
  if ! pid_running "$file"; then
    rm -f "$file"
    note "$name is not running"
    return 0
  fi
  pid="$(cat "$file")"
  note "Stopping $name (pid $pid)"
  kill "$pid" 2>/dev/null || true
  for i in {1..15}; do
    if ! kill -0 "$pid" 2>/dev/null; then
      rm -f "$file"
      return 0
    fi
    sleep 1
  done
  note "Force stopping $name (pid $pid)"
  kill -9 "$pid" 2>/dev/null || true
  rm -f "$file"
}

stop_all() {
  stop_pid_file "Tsuki proxy" "$PROXY_PID_FILE"
  stop_pid_file "SmallTide server" "$SERVER_PID_FILE"
}

status_all() {
  echo "model-learning status"
  echo "  model repo:      $LEARNING_MODEL_REPO"
  echo "  model dir:       $LEARNING_MODEL_DIR"
  echo "  server endpoint: $SERVER_URL/v1"
  echo "  proxy endpoint:  $PROXY_URL/v1"
  echo "  overlay:         $OVERLAY_PATH"
  if pid_running "$SERVER_PID_FILE"; then
    echo "  server:          running (pid $(cat "$SERVER_PID_FILE"))"
  else
    echo "  server:          stopped"
  fi
  if pid_running "$PROXY_PID_FILE"; then
    echo "  proxy:           running (pid $(cat "$PROXY_PID_FILE"))"
  else
    echo "  proxy:           stopped"
  fi
  if [ -f "$CUSTOM_BASE_EVAL" ]; then
    echo "  base canaries:   $CUSTOM_BASE_EVAL"
  elif [ "$LEARNING_MODEL_REPO" = "RadixArk/Qwen4-35B-A3B-NVFP4" ]; then
    echo "  base canaries:   upstream bundled stock baseline"
  else
    echo "  base canaries:   missing for this base (run '$0 canaries')"
  fi
  echo
  if curl -fsS --connect-timeout 1 --max-time 3 "$PROXY_URL/tsuki/stats" 2>/dev/null; then
    echo
  else
    echo "  /tsuki/stats is not reachable"
  fi
}

run_dream_now() {
  bootstrap
  if ! curl -fsS --connect-timeout 1 --max-time 2 "$SERVER_URL/v1/models" >/dev/null 2>&1; then
    die "server is not running at $SERVER_URL; run '$0 start' first"
  fi
  local extra=()
  if [ -n "$LEARNING_SLEEP_ARGS" ]; then
    # Intentional shell-style splitting for simple operator-provided flags.
    # For arguments containing spaces, pass them directly after `dream` instead.
    read -r -a extra <<< "$LEARNING_SLEEP_ARGS"
  fi
  local cmd=(./target/release/tsuki sleep
    --opsd
    --auto-promote
    --consolidate-skills
    --base-url "$SERVER_URL"
    --model qwen4-35b-a3b
    --model-dir "$LEARNING_MODEL_DIR"
    --log-dir "$TSUKI_DIR/data/waking_logs")
  if [ -f "$CUSTOM_BASE_EVAL" ] && [[ "$LEARNING_SLEEP_ARGS" != *"--base-eval"* ]]; then
    cmd+=(--base-eval "$CUSTOM_BASE_EVAL")
  fi
  note "Running one Tsuki learning cycle in the foreground"
  (cd "$TSUKI_DIR" && "${cmd[@]}" "${extra[@]}" "$@")
}

rollback_overlay() {
  check_base_state
  [ -x "$TSUKI_DIR/target/release/tsuki" ] || die "Tsuki is not built; run '$0 bootstrap' first"
  (cd "$TSUKI_DIR" && ./target/release/tsuki rollback --base-url "$SERVER_URL" "$@")
}

show_logs() {
  mkdir -p "$LOG_DIR"
  touch "$SERVER_LOG" "$PROXY_LOG"
  if [ "${1:-}" = "-f" ] || [ "${1:-}" = "--follow" ]; then
    tail -n 80 -f "$SERVER_LOG" "$PROXY_LOG"
  else
    tail -n 80 "$SERVER_LOG" "$PROXY_LOG"
  fi
}

smoke_test() {
  curl -fsS --connect-timeout 2 --max-time 120 \
    -H 'Content-Type: application/json' \
    -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Reply with exactly: ok"}],"max_tokens":16,"temperature":0}' \
    "$PROXY_URL/v1/chat/completions"
  echo
}

case "$action" in
  bootstrap|install)
    bootstrap
    ;;
  start|"")
    start_all
    ;;
  stop)
    stop_all
    ;;
  restart)
    stop_all
    start_all
    ;;
  status)
    status_all
    ;;
  dream|dream-now)
    run_dream_now "$@"
    ;;
  rollback)
    rollback_overlay "$@"
    ;;
  canaries)
    generate_canaries
    ;;
  smoke|test)
    smoke_test
    ;;
  logs)
    show_logs "$@"
    ;;
  *)
    usage >&2
    die "unknown action '$action'"
    ;;
esac
