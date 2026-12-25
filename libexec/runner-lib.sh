#!/usr/bin/env bash
#
# LLM Model Runner Library
# Shared functions for deploying LLM models across multiple runtimes
#
# Supports five inference runtimes (per ADR-202608021744 as amended 2026-08-26):
#   - SGLang           — default for in-VRAM dense models on GB10/Blackwell (Docker)
#   - FreeToken        — default for MoE models, in-VRAM and frontier (native Python)
#   - vLLM             — fallback for GPTQ/compressed-tensors/multi-GPU PP (Docker)
#   - MLX (vllm-mlx)   — Apple Silicon Mac serving via Metal/MLX (native Python)
#   - Strata           — llama.cpp-lineage engine tuned for DGX Spark (GB10,
#                        sm_121, aarch64); serves GGUF packs with MoE expert
#                        mmap (native CLI, no Docker)
#   - llamacpp         — pinned llama.cpp fork build for architectures not yet
#                        in any released engine (currently Dory2.0; native
#                        CLI, no Docker, CUDA on NVIDIA / Metal on Apple Silicon)
#
# SGLang 1.0 landscape (announced 2026-11-12, tracker sgl-project/sglang#50045):
#   - SGLang Diffusion is bundled in the same package/CLI (image, video, 3D
#     generation + OpenAI-compatible image/video API + ComfyUI plugin).
#   - Paged Experts (v0.5.23, opt-in) runs MoE larger than VRAM on one GPU —
#     contests FreeToken's frontier-MoE slot; not yet validated on GB10.
#   - 1.0 removes sgl-model-gateway (use sgl-router), removes deprecated
#     flags (--disable-cuda-graph, --enable-dp-attention — unused here),
#     requires --admin-api-key for admin routes, and errors on unsupported
#     configs instead of silently adjusting them.
#
# See ADR-202608021744 for the tiered runtime selection rationale.
# See adr-20260826-freetoken-runtime-amendment.md for the FreeToken amendment.
# See internal-docs/guides/runtime-selection.md for the scenario→runner matrix.
#
# NOTE on Basalt (github.com/jesdga95/basalt): NOT supported here. Basalt is
# a Strata fork optimized for NVIDIA Blackwell but builds Linux/Windows
# x86-64 only (AVX2) and targets sm_120 — the DGX Spark GB10 is aarch64 +
# sm_121, so Basalt cannot run on it. Strata (its upstream) ships a
# linux-aarch64 engine with GB10-tuned defaults and is the correct choice.
#

set -euo pipefail

# =============================================================================
# Runtime Selection — change this to swap the inference engine
# =============================================================================
# Set RUNTIME to one of: "sglang", "freetoken", "vllm", "mlx", "strata", "llamacpp".
# All scripts that source this library and call run_container() will use the
# selected runtime.
#
# Individual scripts can override by exporting RUNTIME before sourcing this
# file, e.g.:
#
#     RUNTIME=vllm source "$REPO_ROOT/libexec/runner-lib.sh"
#
# Per ADR-202608021744 (amended):
#   - SGLang is the default for in-VRAM dense models on GB10
#   - FreeToken is the default for MoE models (both in-VRAM and frontier)
#   - vLLM is the fallback for GPTQ, compressed-tensors, multi-GPU PP, and
#     models SGLang/FreeToken do not yet support
#   - MLX is for Apple Silicon Mac hosts (Mac Studio, MacBook Pro, etc.)
#
# NOTE: Model-specific args passed to run_container() (e.g. --max-model-len,
# --speculative-config) are runtime-specific.  When switching runtimes you
# may need to adjust those args in the individual model-*.sh scripts.
#
# NOTE: SGLang and vLLM run in Docker containers (GPU host).  FreeToken and
# MLX run as native Python processes (no Docker).  The dispatcher handles
# this transparently — callers always use run_container() regardless of
# runtime.
# =============================================================================
# RUNTIME is resolved after detect_system()/detect_runtime() are defined below.
# Scripts can override by setting RUNTIME before sourcing this file.

# Pinned image tags (do NOT use floating "latest" tags in production)
SGLANG_IMAGE="lmsysorg/sglang:v1.0.1"
VLLM_IMAGE="nvcr.io/nvidia/vllm:26.12-py3"

RUNNER_LIB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# FreeToken and MLX are native Python — no Docker image.
# Pin to a specific PyPI version or git tag in the model script or .env.
FREETOKEN_VERSION="${FREETOKEN_VERSION:-}"
MLX_VERSION="${MLX_VERSION:-}"

# Strata is a native CLI (signed engine feed) — no Docker image.
# Install: https://github.com/Niko1221/Strata (one-line installer, no sudo).
STRATA_VERSION="${STRATA_VERSION:-}"

# Default configuration
DEFAULT_LOCAL_CACHE_DIR="/root/.cache"
DEFAULT_CONTAIN_CACHE_DIR="/root/.cache"
DEFAULT_TENSOR_PARALLEL_SIZE=1
DEFAULT_GPU_MEMORY_UTILIZATION=0.90
DEFAULT_MAX_NUM_BATCHED_TOKENS=32768

# KV cache dtype — set to "fp8" to enable FP8 KV cache quantization.
# This halves KV cache memory usage, doubling concurrent session capacity
# with minimal quality impact (~1-2 benchmark points vs BF16).
# See internal-docs/guides/fp8-kv-cache.md for details.
# Supported values: "" (auto/BF16), "fp8", "fp8_e4m3", "fp8_e5m2"
# Note: SGLang support varies by version; vLLM supports fp8 directly.
DEFAULT_KV_CACHE_DTYPE=""

# =============================================================================
# System Detection — auto-detect GPU/hardware type and pick a default runtime
# =============================================================================
# detect_system() prints one of:
#   nvidia          — NVIDIA GPU present (DGX Spark, workstations with CUDA)
#   apple-silicon   — Apple Silicon Mac (M1/M2/M3/M4/M5, unified memory)
#   vulkan          — Vulkan-capable GPU (AMD, Intel) but no NVIDIA
#   cpu             — no GPU detected, CPU-only fallback
#
# detect_runtime() prints the default runtime for the detected system:
#   nvidia        → sglang   (dense default per ADR)
#   apple-silicon → mlx      (MLX via vllm-mlx)
#   vulkan        → vllm     (vLLM with Vulkan backend, or llama.cpp)
#   cpu           → vllm     (CPU fallback — slow but works)
#
# Scripts can override either by exporting RUNTIME or SYSTEM before sourcing.
detect_system() {
  # Allow explicit override
  if [ -n "${SYSTEM:-}" ]; then
    echo "$SYSTEM"
    return
  fi

  # NVIDIA: check for nvidia-smi
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    echo "nvidia"
    return
  fi

  # Apple Silicon: check for macOS + Apple chip
  if [ "$(uname)" = "Darwin" ]; then
    local cpu_brand
    cpu_brand=$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo "")
    if echo "$cpu_brand" | grep -qi "Apple"; then
      echo "apple-silicon"
      return
    fi
  fi

  # Vulkan: check for vulkaninfo
  if command -v vulkaninfo >/dev/null 2>&1; then
    echo "vulkan"
    return
  fi

  # Fallback: CPU-only
  echo "cpu"
}

detect_runtime() {
  local system="${1:-$(detect_system)}"
  case "$system" in
    nvidia)        echo "sglang" ;;
    apple-silicon) echo "mlx" ;;
    vulkan)        echo "vllm" ;;
    cpu)           echo "vllm" ;;
    *)             echo "vllm" ;;
  esac
}

# Resolve RUNTIME lazily — do NOT bake in the auto-detected default at source
# time. Model scripts set their own per-system default in configure_model()
# (which runs AFTER this file is sourced) via RUNTIME="${RUNTIME:-<default>}".
# If RUNTIME were resolved here, the auto-detected value would always win over
# the script's default, and e.g. model-general.sh's intended vLLM would
# silently run SGLang instead. resolve_runtime() fills in the auto-detected
# value only when neither the user nor the script set one; the dispatch
# functions call it before consulting $RUNTIME.
resolve_runtime() {
  if [ -z "${RUNTIME:-}" ]; then
    RUNTIME="$(detect_runtime)"
  fi
}

# =============================================================================
# Per-system model configuration helper
# =============================================================================
# configure_for_system() sets ACCT, MODEL, HOST_PORT, and RUNTIME based on
# the detected system. Each model script defines a configure_model() function
# with a case statement per system, then calls this helper.
#
# Pattern (in model-*.sh):
#
#   configure_model() {
#     case "$(detect_system)" in
#       nvidia)
#         ACCT="cyankiwi"
#         MODEL="Qwen3-Next-80B-A3B-Instruct-AWQ-4bit"
#         HOST_PORT=8000
#         RUNTIME="sglang"
#         ;;
#       apple-silicon)
#         ACCT="mlx-community"
#         MODEL="Qwen3-Next-80B-A3B-Instruct-4bit"
#         HOST_PORT=8000
#         RUNTIME="mlx"
#         ;;
#       *)
#         echo "Unsupported system for this model" >&2
#         exit 1
#         ;;
#     esac
#   }
#
# The script's main() calls configure_model() before run_container().
# =============================================================================

# Load environment variables from .env if it exists. Looks in the repo root
# (this file's parent directory) first so scripts/ entrypoints work from any
# working directory, then falls back to the caller's cwd.
load_env() {
  local lib_dir env_file
  lib_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  env_file="$lib_dir/../.env"
  if [ -f "$env_file" ]; then
    # shellcheck source=/dev/null
    source "$env_file"
  elif [ -f .env ]; then
    # shellcheck source=/dev/null
    source .env
  fi
}

# Check prerequisites
check_prerequisites() {
  resolve_runtime
  if [ -n "${ACCT:-}" ] && [ -n "${MODEL:-}" ]; then
    preflight_tool_calling "$ACCT" "$MODEL"
  fi
  local missing=()

  # Docker-based runtimes (sglang, vllm) need docker + sudo
  if [ "$RUNTIME" = "sglang" ] || [ "$RUNTIME" = "vllm" ]; then
    command -v docker >/dev/null 2>&1 || missing+=("docker")
    command -v sudo >/dev/null 2>&1 || missing+=("sudo")

    if [ ${#missing[@]} -gt 0 ]; then
      echo "Error: Missing required commands for RUNTIME=$RUNTIME: ${missing[*]}"
      exit 1
    fi

    # Check if Docker is running
    if ! docker info >/dev/null 2>&1; then
      echo "Error: Docker is not running. Please start Docker and try again."
      exit 1
    fi
  fi

  # FreeToken needs the `ft` CLI
  if [ "$RUNTIME" = "freetoken" ]; then
    if ! command -v ft >/dev/null 2>&1; then
      echo "Error: FreeToken 'ft' CLI not found."
      echo "Install with: uv pip install \"freetoken[accel]\""
      exit 1
    fi
  fi

  # MLX needs the `vllm-mlx` CLI (Apple Silicon only)
  if [ "$RUNTIME" = "mlx" ]; then
    if ! command -v vllm-mlx >/dev/null 2>&1; then
      echo "Error: vllm-mlx CLI not found."
      echo "Install with: pip install vllm-mlx"
      echo "Requires Apple Silicon Mac (M1+) with macOS 14+."
      exit 1
    fi
  fi

  # llamacpp needs build tools to compile the pinned fork once, plus the
  # `hf` CLI to download GGUF checkpoints. nvcc is required on NVIDIA hosts
  # for the CUDA backend (already a repo prerequisite for model-learning.sh).
  if [ "$RUNTIME" = "llamacpp" ]; then
    local missing_lc=()
    command -v git >/dev/null 2>&1 || missing_lc+=("git")
    command -v cmake >/dev/null 2>&1 || missing_lc+=("cmake")
    command -v hf >/dev/null 2>&1 || missing_lc+=("hf (uv tool install huggingface-hub)")
    if [ "$(detect_system)" = "nvidia" ] && ! command -v nvcc >/dev/null 2>&1; then
      missing_lc+=("nvcc (CUDA Toolkit)")
    fi
    if [ ${#missing_lc[@]} -gt 0 ]; then
      echo "Error: Missing required commands for RUNTIME=llamacpp: ${missing_lc[*]}"
      exit 1
    fi
  fi

  # Strata needs the `strata` CLI (installed via the project's installer)
  if [ "$RUNTIME" = "strata" ]; then
    if ! command -v strata >/dev/null 2>&1; then
      echo "Error: Strata CLI not found."
      echo "Install with:"
      echo "  curl -fsSL https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh"
      exit 1
    fi
  fi
}

# Resolve the Hugging Face token. huggingface_hub accepts both HF_TOKEN and
# HUGGING_FACE_HUB_TOKEN, while newer tooling often uses HF_TOKEN; accept all
# common spellings locally and normalize them into containers.
hf_token() {
  printf '%s' "${HF_TOKEN:-${HUGGING_FACE_HUB_TOKEN:-${HF_HUB_TOKEN:-}}}"
}

# HF_ENV_ARGS is populated by build_hf_env_args() for docker run commands.
# Bash cannot return arrays directly, so this small helper uses a library-local
# global rather than duplicating token fallback logic in every runtime.
HF_ENV_ARGS=()
build_hf_env_args() {
  HF_ENV_ARGS=()
  local token
  token="$(hf_token)"
  if [ -n "$token" ]; then
    HF_ENV_ARGS+=(
      -e "HF_TOKEN=$token"
      -e "HUGGING_FACE_HUB_TOKEN=$token"
      -e "HF_HUB_TOKEN=$token"
    )
  fi
}

# Authorize with Hugging Face if token is provided
setup_huggingface() {
  local token
  token="$(hf_token)"
  if [ -n "$token" ]; then
    if command -v hf >/dev/null 2>&1; then
      echo "Logging into Hugging Face..."
      hf auth login --token "$token"
    else
      echo "Warning: huggingface-cli (hf) not found. Skipping HF login."
    fi
  else
    echo "Warning: no Hugging Face token set (HUGGING_FACE_HUB_TOKEN, HF_TOKEN, or HF_HUB_TOKEN). Model download may be rate-limited or fail if private."
  fi
}

# Clear system caches to prevent OOM (requires sudo on Linux)
clear_caches() {
  # macOS doesn't have /proc/sys/vm/drop_caches; use purge if available
  if [ "$(uname)" = "Darwin" ]; then
    if command -v purge >/dev/null 2>&1; then
      echo "Purging disk cache (macOS)..."
      purge 2>/dev/null || echo "Warning: purge failed (needs sudo). Continuing..."
    fi
    return
  fi

  # Linux: drop_caches
  if [ "$EUID" -eq 0 ] || sudo -n true 2>/dev/null; then
    echo "Clearing system caches to prevent OOM..."
    sudo sync && echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null
  else
    echo "Warning: Cannot clear caches without sudo privileges. Continuing..."
  fi
}

# Stop existing container or process if running
stop_existing_container() {
  resolve_runtime
  local container_name="$1"

  if [ "$RUNTIME" = "sglang" ] || [ "$RUNTIME" = "vllm" ]; then
    # Docker-based: stop by container name
    if docker ps -q -f name="$container_name" | grep -q .; then
      echo "Stopping existing container: $container_name"
      docker stop "$container_name" >/dev/null 2>&1 || true
    fi
  elif [ "$RUNTIME" = "strata" ]; then
    # Strata manages its own server lifecycle; --restart in run_strata also
    # replaces whatever is serving, but stop explicitly for a clean log line.
    if command -v strata >/dev/null 2>&1 && strata launch --status 2>/dev/null | grep -qi "serving"; then
      echo "Stopping existing Strata server"
      strata launch --stop >/dev/null 2>&1 || true
    fi
  else
    # Native Python (freetoken, mlx): kill by process name match
    # Look for processes matching the model name on any port
    local pids
    pids=$(pgrep -f "$container_name" 2>/dev/null || true)
    if [ -n "$pids" ]; then
      echo "Stopping existing process: $container_name (pids: $pids)"
      echo "$pids" | xargs kill 2>/dev/null || true
      sleep 2
      # Force kill if still running
      pids=$(pgrep -f "$container_name" 2>/dev/null || true)
      if [ -n "$pids" ]; then
        echo "Force killing: $pids"
        echo "$pids" | xargs kill -9 2>/dev/null || true
      fi
    fi
  fi
}

runtime_args_contain() {
  local needle="$1"
  shift
  local arg
  for arg in "$@"; do
    if [ "$arg" = "$needle" ] || [[ "$arg" == "$needle="* ]]; then
      return 0
    fi
  done
  return 1
}

# =============================================================================
# Prefix caching and speculative decoding profiles
# =============================================================================
# These helpers translate model capabilities into the correct flags for each
# engine. Keep the model-specific decision in the model-*.sh launcher; keep
# the engine-specific syntax here.
#
# PREFIX_CACHING (default: auto)
#   Keep it enabled for multi-turn agents, shared system prompts, repeated repo
#   or document prefixes, and batch jobs with common prompt prefixes. Disable
#   it (PREFIX_CACHING=0) for randomized single-turn benchmarks, prefill/decode
#   disaggregation paths that do not support cache reuse, or scheduler/cache
#   debugging. The default `auto` preserves engine/model-specific support:
#   SGLang RadixAttention is on unless disabled, and the pinned vLLM 0.35
#   generation enables APC by default for ordinary attention and hybrid
#   Mamba/GDN models. PREFIX_CACHING=1 only makes the supported vLLM default
#   explicit.
#
# SPECULATIVE_PROFILE (default: empty/off)
#   Enable native speculative decoding only when the exact target checkpoint
#   contains a compatible MTP/NEXTN draft head, the workload is latency-
#   sensitive at low-to-moderate concurrency, and there is enough KV/state
#   memory for draft verification. Do not enable it merely because the base
#   architecture supports MTP: finetunes and quants can drop mtp.* tensors,
#   and some quantized MoE MTP loaders are still broken. At high concurrency,
#   benchmark before enabling — draft verification consumes batch capacity
#   and can reduce aggregate throughput even while lowering single-stream
#   latency.
#
#   Supported profiles:
#     qwen3-next-mtp          embedded Qwen3-Next MTP head
#     qwen3-5-mtp             embedded Qwen3.5/Qwen3.8-family MTP head
#     qwen3-coder-next-dflash external DFlash draft for Qwen3-Coder-Next
#                             (opt-in; not a native in-checkpoint head)
#     qwen3-6-dflash         external DFlash draft for Qwen3.6 dense targets
#                             (opt-in; not a native in-checkpoint head)
#
#   Tunables: SPECULATIVE_NUM_STEPS, SPECULATIVE_EAGLE_TOPK,
#   SPECULATIVE_NUM_DRAFT_TOKENS (SGLang), SPECULATIVE_NUM_TOKENS (vLLM),
#   and SPECULATIVE_DRAFT_MODEL for DFlash draft-checkpoint overrides.
#
# Bash cannot return arrays directly, so the builders populate these globals
# immediately before each engine launcher assembles its command.
PREFIX_CACHING_ARGS=()
SPECULATIVE_ARGS=()

build_prefix_caching_args() {
  local runtime="$1"
  shift
  PREFIX_CACHING_ARGS=()

  local setting
  setting="$(printf '%s' "${PREFIX_CACHING:-auto}" | tr '[:upper:]' '[:lower:]')"
  case "$setting" in
    auto) return 0 ;;
    1|true|yes|on)
      case "$runtime" in
        vllm)
          if ! runtime_args_contain "--enable-prefix-caching" "$@" &&
             ! runtime_args_contain "--disable-prefix-caching" "$@" &&
             ! runtime_args_contain "--no-enable-prefix-caching" "$@"; then
            PREFIX_CACHING_ARGS+=(--enable-prefix-caching)
          fi
          ;;
        sglang)
          # RadixAttention prefix caching is enabled unless explicitly disabled.
          ;;
      esac
      ;;
    0|false|no|off)
      case "$runtime" in
        vllm)
          if ! runtime_args_contain "--disable-prefix-caching" "$@" &&
             ! runtime_args_contain "--no-enable-prefix-caching" "$@"; then
            # vLLM uses BooleanOptionalAction, whose negative spelling is
            # --no-enable-prefix-caching.
            PREFIX_CACHING_ARGS+=(--no-enable-prefix-caching)
          fi
          ;;
        sglang)
          if ! runtime_args_contain "--disable-radix-cache" "$@"; then
            PREFIX_CACHING_ARGS+=(--disable-radix-cache)
          fi
          ;;
      esac
      ;;
    *)
      echo "Error: PREFIX_CACHING must be 1, 0, or auto; got '${PREFIX_CACHING}'." >&2
      exit 1
      ;;
  esac
}

build_speculative_args() {
  local runtime="$1"
  local target_model_path="$2"
  shift 2
  SPECULATIVE_ARGS=()

  local profile
  profile="$(printf '%s' "${SPECULATIVE_PROFILE:-}" | tr '[:upper:]' '[:lower:]')"
  case "$profile" in
    ""|none|off|false|0)
      return 0
      ;;
  esac

  # Explicit runtime arguments win over the profile translation. This keeps
  # one-off benchmarks possible without editing the model script.
  case "$runtime" in
    sglang)
      if runtime_args_contain "--speculative-algorithm" "$@" ||
         runtime_args_contain "--speculative-algo" "$@"; then
        return 0
      fi
      ;;
    vllm)
      if runtime_args_contain "--speculative-config" "$@"; then
        return 0
      fi
      ;;
  esac

  local num_steps="${SPECULATIVE_NUM_STEPS:-3}"
  local eagle_topk="${SPECULATIVE_EAGLE_TOPK:-1}"
  local num_draft_tokens="${SPECULATIVE_NUM_DRAFT_TOKENS:-4}"
  local num_tokens="${SPECULATIVE_NUM_TOKENS:-2}"

  case "$profile" in
    qwen3-next-mtp)
      case "$runtime" in
        sglang)
          SPECULATIVE_ARGS+=(
            --speculative-algorithm NEXTN
            --speculative-draft-model-path "$target_model_path"
            --speculative-num-steps "$num_steps"
            --speculative-eagle-topk "$eagle_topk"
            --speculative-num-draft-tokens "$num_draft_tokens"
          )
          ;;
        vllm)
          SPECULATIVE_ARGS+=(
            --speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$num_tokens}"
          )
          ;;
        *)
          echo "Warning: SPECULATIVE_PROFILE=qwen3-next-mtp has no $runtime translation; continuing without speculative decoding." >&2
          ;;
      esac
      ;;
    qwen3-5-mtp)
      case "$runtime" in
        sglang)
          SPECULATIVE_ARGS+=(
            --speculative-algorithm EAGLE
            --speculative-draft-model-path "$target_model_path"
            --speculative-num-steps "$num_steps"
            --speculative-eagle-topk "$eagle_topk"
            --speculative-num-draft-tokens "$num_draft_tokens"
          )
          ;;
        vllm)
          SPECULATIVE_ARGS+=(
            --speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$num_tokens}"
          )
          ;;
        *)
          echo "Warning: SPECULATIVE_PROFILE=qwen3-5-mtp has no $runtime translation; continuing without speculative decoding." >&2
          ;;
      esac
      ;;
    qwen3-coder-next-dflash|qwen3-6-dflash)
      local default_draft_model
      if [ "$profile" = qwen3-6-dflash ]; then
        default_draft_model="z-lab/Qwen3.6-27B-DFlash"
      else
        default_draft_model="z-lab/Qwen3-Coder-Next-DFlash"
      fi
      local draft_model="${SPECULATIVE_DRAFT_MODEL:-$default_draft_model}"
      case "$runtime" in
        sglang)
          SPECULATIVE_ARGS+=(
            --speculative-algorithm DFLASH
            --speculative-draft-model-path "$draft_model"
            --speculative-num-draft-tokens "${SPECULATIVE_NUM_DRAFT_TOKENS:-16}"
          )
          ;;
        vllm)
          local vllm_num_tokens="${SPECULATIVE_NUM_TOKENS:-15}"
          SPECULATIVE_ARGS+=(
            --speculative-config "{\"method\":\"dflash\",\"model\":\"$draft_model\",\"num_speculative_tokens\":$vllm_num_tokens}"
          )
          if [ -n "${KV_CACHE_DTYPE:-$DEFAULT_KV_CACHE_DTYPE}" ]; then
            echo "Warning: vLLM DFlash requires BF16/auto KV cache; KV_CACHE_DTYPE quantization may prevent startup." >&2
          fi
          ;;
        *)
          echo "Warning: SPECULATIVE_PROFILE=$profile has no $runtime translation; continuing without speculative decoding." >&2
          ;;
      esac
      ;;
    *)
      echo "Error: unknown SPECULATIVE_PROFILE='$SPECULATIVE_PROFILE'." >&2
      echo "Supported profiles: qwen3-next-mtp, qwen3-5-mtp, qwen3-coder-next-dflash, qwen3-6-dflash, off." >&2
      exit 1
      ;;
  esac
}

preflight_tool_calling() {
  local account="$1"
  local model="$2"
  local mode="${TOOL_CALLING_SCAN:-warn}"
  local scan_repo="${TOOL_CALLING_SCAN_REPO:-$account/$model}"
  local scan_key="${RUNTIME:-unknown}:$scan_repo"

  if [ "${TOOL_CALLING_PREFLIGHT_DONE:-}" = "$scan_key" ]; then
    return 0
  fi

  case "$mode" in
    off|false|0)
      return 0
      ;;
    warn|require)
      ;;
    *)
      echo "Warning: unknown TOOL_CALLING_SCAN='$mode'; using 'warn'." >&2
      mode="warn"
      ;;
  esac

  TOOL_CALLING_PREFLIGHT_DONE="$scan_key"
  if ! command -v python3 >/dev/null 2>&1; then
    if [ "$mode" = "require" ]; then
      echo "Error: TOOL_CALLING_SCAN=require but python3 is unavailable." >&2
      exit 1
    fi
    echo "Warning: python3 unavailable; skipping tool-calling preflight scan." >&2
    return 0
  fi

  local scanner="$RUNNER_LIB_DIR/tool-calling-scan.py"
  if [ ! -f "$scanner" ]; then
    if [ "$mode" = "require" ]; then
      echo "Error: tool-calling scanner missing: $scanner" >&2
      exit 1
    fi
    echo "Warning: tool-calling scanner missing; skipping preflight scan." >&2
    return 0
  fi

  local scan_output
  if ! scan_output="$(python3 "$scanner" --timeout "${TOOL_SCAN_TIMEOUT:-5}" --shell "$scan_repo" 2>/dev/null)"; then
    if [ "$mode" = "require" ]; then
      echo "Error: tool-calling preflight scan failed for $scan_repo." >&2
      exit 1
    fi
    echo "Warning: tool-calling preflight scan failed for $scan_repo; continuing without parser autoconfiguration." >&2
    return 0
  fi

  local scan_status="unknown"
  local scan_format="unknown"
  local scan_error=""
  local scan_model_type=""
  local parser_vllm=""
  local parser_sglang=""
  local parser_mlx=""
  local key value
  while IFS='=' read -r key value; do
    case "$key" in
      TOOL_SCAN_STATUS) scan_status="$value" ;;
      TOOL_SCAN_FORMAT) scan_format="$value" ;;
      TOOL_SCAN_ERROR) scan_error="$value" ;;
      TOOL_SCAN_MODEL_TYPE) scan_model_type="$value" ;;
      TOOL_CALL_PARSER_VLLM) parser_vllm="$value" ;;
      TOOL_CALL_PARSER_SGLANG) parser_sglang="$value" ;;
      TOOL_CALL_PARSER_MLX) parser_mlx="$value" ;;
    esac
  done <<< "$scan_output"

  if [ "$scan_status" != "yes" ]; then
    local detail="no tool-aware chat-template evidence"
    [ -n "$scan_error" ] && detail="$scan_error"
    if [ "$mode" = "require" ]; then
      echo "Error: TOOL_CALLING_SCAN=require: $scan_repo does not prove tool-calling support ($detail)." >&2
      exit 1
    fi
    echo "Warning: tool-calling preflight for $scan_repo: $detail; launching without parser autoconfiguration." >&2
    return 0
  fi

  local selected_parser=""
  case "$RUNTIME" in
    sglang) selected_parser="$parser_sglang" ;;
    vllm)   selected_parser="$parser_vllm" ;;
    mlx)    selected_parser="$parser_mlx" ;;
  esac

  echo "Tool-calling preflight: $scan_repo supports tools (format: $scan_format, model type: ${scan_model_type:-unknown})."
  case "$RUNTIME" in
    freetoken|strata|llamacpp)
      echo "Tool-calling preflight: $RUNTIME handles tool-call parsing from the model/template."
      return 0
      ;;
  esac
  case "${TOOL_CALLING_AUTOCONFIGURE:-1}" in
    0|off|false|no)
      return 0
      ;;
  esac

  if [ -z "${TOOL_CALL_PARSER:-}" ] && [ -n "$selected_parser" ]; then
    TOOL_CALL_PARSER="$selected_parser"
    echo "Tool-calling preflight: enabling $RUNTIME parser '$TOOL_CALL_PARSER'."
  elif [ -z "$selected_parser" ]; then
    echo "Warning: no known $RUNTIME parser for wire format '$scan_format'; the endpoint may not expose structured tool_calls." >&2
  fi
}

# =============================================================================
# Dispatcher — routes to the selected runtime
# =============================================================================
# Usage: run_container <account> <model> <host_port> [additional_args...]
#
# Routes to the appropriate runtime launcher based on $RUNTIME:
#   sglang    → run_sglang_container() (Docker)
#   vllm      → run_vllm_container()   (Docker)
#   freetoken → run_freetoken()        (native Python, no Docker)
#   mlx       → run_mlx()              (native Python, no Docker, Apple Silicon)
#   strata    → run_strata()           (native CLI, no Docker, DGX Spark tuned)
#   llamacpp  → run_llamacpp()         (native CLI, pinned fork build, no Docker)
#
# For TTS/STT and other non-LLM services, model scripts call run_custom_container()
# or run_native() directly instead of using this dispatcher.
run_container() {
  resolve_runtime
  preflight_tool_calling "$1" "$2"
  case "$RUNTIME" in
    sglang)
      run_sglang_container "$@"
      ;;
    vllm)
      run_vllm_container "$@"
      ;;
    freetoken)
      run_freetoken "$@"
      ;;
    mlx)
      run_mlx "$@"
      ;;
    strata)
      run_strata "$@"
      ;;
    llamacpp)
      run_llamacpp "$@"
      ;;
    *)
      echo "Error: Unknown RUNTIME '$RUNTIME'. Use 'sglang', 'freetoken', 'vllm', 'mlx', 'strata', or 'llamacpp'." >&2
      exit 1
      ;;
  esac
}

# =============================================================================
# SGLang container runner
# =============================================================================
# Usage: run_sglang_container <account> <model> <host_port> [additional_args...]
run_sglang_container() {
  local account="$1"
  local model="$2"
  local host_port="$3"
  shift 3
  local additional_args=("$@")

  local local_cache_dir="${LOCAL_CACHE_DIR:-$DEFAULT_LOCAL_CACHE_DIR}"
  local container_cache_dir="${CONTAINER_CACHE_DIR:-$DEFAULT_CONTAIN_CACHE_DIR}"
  local tensor_parallel_size="${TENSOR_PARALLEL_SIZE:-$DEFAULT_TENSOR_PARALLEL_SIZE}"
  local gpu_memory_utilization="${GPU_MEMORY_UTILIZATION:-$DEFAULT_GPU_MEMORY_UTILIZATION}"
  local otlp_endpoint="${OTLP_TRACES_ENDPOINT:-}"
  local kv_cache_dtype="${KV_CACHE_DTYPE:-$DEFAULT_KV_CACHE_DTYPE}"

  build_prefix_caching_args sglang "${additional_args[@]}"
  build_speculative_args sglang "$account/$model" "${additional_args[@]}"

  echo "Starting SGLang container for model: $account/$model"
  echo "Host Port: $host_port"
  echo "Tensor Parallel Size: $tensor_parallel_size"
  echo "Mem Fraction Static: $gpu_memory_utilization"
  echo "Prefix Caching: ${PREFIX_CACHING:-auto} (RadixAttention default-on)"
  if [ "${#SPECULATIVE_ARGS[@]}" -gt 0 ]; then
    echo "Speculative Decoding: ${SPECULATIVE_PROFILE}"
  else
    echo "Speculative Decoding: (disabled)"
  fi
  if [ -n "$kv_cache_dtype" ]; then
    echo "KV Cache Dtype: $kv_cache_dtype"
  else
    echo "KV Cache Dtype: (auto/BF16)"
  fi
  echo "Image: $SGLANG_IMAGE"
  if [ -n "$otlp_endpoint" ]; then
    echo "OTLP Traces Endpoint: $otlp_endpoint"
  else
    echo "OTLP Traces Endpoint: (disabled)"
  fi

  nvidia-smi

  local -a otel_args=()
  local -a otel_env=()
  if [ -n "$otlp_endpoint" ]; then
    otel_args+=(--otlp-traces-endpoint "$otlp_endpoint")
    otel_env+=(-e "OTEL_EXPORTER_OTLP_ENDPOINT=${otlp_endpoint}")
  fi

  # FP8 KV cache: SGLang support varies by version. If KV_CACHE_DTYPE is set,
  # pass --kv-cache-dtype. If the SGLang version doesn't support it, the flag
  # will be rejected and the container will fail to start — remove the env
  # var or upgrade SGLang.
  local -a kv_args=()
  if [ -n "$kv_cache_dtype" ]; then
    kv_args+=(--kv-cache-dtype "$kv_cache_dtype")
  fi

  local -a tool_args=()
  if [ -n "${TOOL_CALL_PARSER:-}" ] && ! runtime_args_contain "--tool-call-parser" "${additional_args[@]}"; then
    tool_args+=(--tool-call-parser "$TOOL_CALL_PARSER")
  fi

  build_hf_env_args
  local nvidia_smi_shim="$RUNNER_LIB_DIR/nvidia-smi-unified-memory-shim.sh"

  docker run --rm --gpus all -p "$host_port:8000" \
    --ipc=host \
    --shm-size 32g \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    -v "$local_cache_dir/huggingface:$container_cache_dir/huggingface" \
    -v "$local_cache_dir/sglang:$container_cache_dir/sglang" \
    -v "$nvidia_smi_shim:/opt/sglang/bin/nvidia-smi:ro" \
    "${HF_ENV_ARGS[@]}" \
    "${otel_env[@]}" \
    --name "$model" \
    "$SGLANG_IMAGE" \
    sglang serve --model-type llm \
    --host 0.0.0.0 \
    --port 8000 \
    --trust-remote-code \
    --tp "$tensor_parallel_size" \
    --mem-fraction-static "$gpu_memory_utilization" \
    "${otel_args[@]}" \
    "${kv_args[@]}" \
    "${tool_args[@]}" \
    "${PREFIX_CACHING_ARGS[@]}" \
    "${SPECULATIVE_ARGS[@]}" \
    "${additional_args[@]}" \
    --model-path "$account/$model"
}

# =============================================================================
# vLLM container runner (fallback runtime)
# =============================================================================
# Usage: run_vllm_container <account> <model> <host_port> [additional_args...]
run_vllm_container() {
  local account="$1"
  local model="$2"
  local host_port="$3"
  shift 3
  local additional_args=("$@")

  local local_cache_dir="${LOCAL_CACHE_DIR:-$DEFAULT_LOCAL_CACHE_DIR}"
  local container_cache_dir="${CONTAINER_CACHE_DIR:-$DEFAULT_CONTAIN_CACHE_DIR}"
  local tensor_parallel_size="${TENSOR_PARALLEL_SIZE:-$DEFAULT_TENSOR_PARALLEL_SIZE}"
  local gpu_memory_utilization="${GPU_MEMORY_UTILIZATION:-$DEFAULT_GPU_MEMORY_UTILIZATION}"
  local max_num_batched_tokens="${MAX_NUM_BATCHED_TOKENS:-$DEFAULT_MAX_NUM_BATCHED_TOKENS}"
  local flashinfer_moe="${VLLM_USE_FLASHINFER_MOE_FP16:-0}"
  local memory_profiler_cuda="${VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS:-0}"
  local otlp_endpoint="${OTLP_TRACES_ENDPOINT:-}"
  local kv_cache_dtype="${KV_CACHE_DTYPE:-$DEFAULT_KV_CACHE_DTYPE}"

  build_prefix_caching_args vllm "${additional_args[@]}"
  build_speculative_args vllm "$account/$model" "${additional_args[@]}"

  echo "Starting vLLM container for model: $account/$model"
  echo "Host Port: $host_port"
  echo "Tensor Parallel Size: $tensor_parallel_size"
  echo "GPU Memory Utilization: $gpu_memory_utilization"
  echo "Prefix Caching: ${PREFIX_CACHING:-auto} (engine/model default)"
  if [ "${#SPECULATIVE_ARGS[@]}" -gt 0 ]; then
    echo "Speculative Decoding: ${SPECULATIVE_PROFILE}"
  else
    echo "Speculative Decoding: (disabled)"
  fi
  echo "FlashInfer MoE FP16: $flashinfer_moe"
  echo "Memory Profiler CUDA Graphs: $memory_profiler_cuda"
  if [ -n "$kv_cache_dtype" ]; then
    echo "KV Cache Dtype: $kv_cache_dtype"
  else
    echo "KV Cache Dtype: (auto/BF16)"
  fi
  echo "Image: $VLLM_IMAGE"
  if [ -n "$otlp_endpoint" ]; then
    echo "OTLP Traces Endpoint: $otlp_endpoint"
  else
    echo "OTLP Traces Endpoint: (disabled)"
  fi

  nvidia-smi

  local -a otel_args=()
  local -a otel_env=()
  if [ -n "$otlp_endpoint" ]; then
    otel_args+=(--otlp-traces-endpoint "$otlp_endpoint")
    otel_env+=(-e "OTEL_EXPORTER_OTLP_ENDPOINT=${otlp_endpoint}")
  fi

  # FP8 KV cache: vLLM supports --kv-cache-dtype fp8 (and fp8_e4m3, fp8_e5m2).
  # This halves KV cache memory, doubling concurrent session capacity.
  # See internal-docs/guides/fp8-kv-cache.md for details.
  local -a kv_args=()
  if [ -n "$kv_cache_dtype" ]; then
    kv_args+=(--kv-cache-dtype "$kv_cache_dtype")
  fi

  local -a tool_args=()
  if { [ -n "${TOOL_CALL_PARSER:-}" ] || runtime_args_contain "--tool-call-parser" "${additional_args[@]}"; } &&
     ! runtime_args_contain "--enable-auto-tool-choice" "${additional_args[@]}"; then
    tool_args+=(--enable-auto-tool-choice)
  fi
  if [ -n "${TOOL_CALL_PARSER:-}" ] && ! runtime_args_contain "--tool-call-parser" "${additional_args[@]}"; then
    tool_args+=(--tool-call-parser "$TOOL_CALL_PARSER")
  fi

  build_hf_env_args

  docker run --rm --gpus all -p "$host_port:8000" \
    --ipc=host \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    -v "$local_cache_dir/huggingface:$container_cache_dir/huggingface" \
    -v "$local_cache_dir/torch:$container_cache_dir/torch" \
    -v "$local_cache_dir/torch_extensions:$container_cache_dir/torch_extensions" \
    -v "$local_cache_dir/vllm:$container_cache_dir/vllm" \
    -v "$local_cache_dir/flashinfer:$container_cache_dir/flashinfer" \
    "${HF_ENV_ARGS[@]}" \
    -e "VLLM_USE_FLASHINFER_MOE_FP16=${flashinfer_moe}" \
    -e "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=${memory_profiler_cuda}" \
    "${otel_env[@]}" \
    --name "$model" \
    "$VLLM_IMAGE" \
    python3 -m vllm.entrypoints.openai.api_server \
    --port 8000 \
    --trust-remote-code \
    --tensor-parallel-size "$tensor_parallel_size" \
    --gpu-memory-utilization "$gpu_memory_utilization" \
    --max-num-batched-tokens "$max_num_batched_tokens" \
    "${otel_args[@]}" \
    "${kv_args[@]}" \
    "${tool_args[@]}" \
    "${PREFIX_CACHING_ARGS[@]}" \
    "${SPECULATIVE_ARGS[@]}" \
    "${additional_args[@]}" \
    --model "$account/$model"
}

# =============================================================================
# FreeToken runner (native Python, no Docker — MoE default per ADR amendment)
# =============================================================================
# Usage: run_freetoken <account> <model> <host_port> [additional_args...]
#
# FreeToken is the default runtime for MoE models (both in-VRAM and frontier)
# per ADR-202608021744 as amended 2026-08-26. It runs as a native Python
# process — no Docker container. The `ft` CLI must be installed:
#
#   uv pip install "freetoken[accel]"
#
# FreeToken supports MXFP4, NVFP4, FP8, BF16, and GGUF (Gemma-4 only).
# It does NOT support GPTQ — use RUNTIME=vllm for GPTQ models.
#
# FreeToken's default port is 1919; we override with --port to stay within
# the repo's 8000+ port convention.
#
# Environment variables:
#   FREETOKEN_MOE_BACKEND  — auto|fused|offload|cpu|hybrid (default: auto)
#   FREETOKEN_BENCH_BW     — if "1", run `ft bench bw` before serving
#
run_freetoken() {
  local account="$1"
  local model="$2"
  local host_port="$3"
  shift 3
  local additional_args=("$@")

  local moe_backend="${FREETOKEN_MOE_BACKEND:-auto}"
  local run_bench="${FREETOKEN_BENCH_BW:-0}"

  echo "Starting FreeToken server for model: $account/$model"
  echo "Host Port: $host_port"
  echo "MoE Backend: $moe_backend"
  if [ -n "$FREETOKEN_VERSION" ]; then
    echo "FreeToken Version: $FREETOKEN_VERSION"
  else
    echo "FreeToken Version: (unpinned — set FREETOKEN_VERSION for reproducibility)"
  fi

  # Optional: calibrate bandwidth profile (run once per machine)
  if [ "$run_bench" = "1" ]; then
    echo "Running ft bench bw to calibrate bandwidth profile..."
    ft bench bw
  fi

  # FreeToken accepts HF repo ids or local paths via --model
  # It auto-detects dtype, attention/MoE backends, cache sizes, and
  # tool-call/reasoning parsers from the checkpoint.
  ft serve \
    --model "$account/$model" \
    --port "$host_port" \
    --moe-backend "$moe_backend" \
    "${additional_args[@]}"
}

# =============================================================================
# Strata runner (native CLI, no Docker — DGX Spark / consumer-GPU tuned engine)
# =============================================================================
# Usage: run_strata <account> <model> <host_port> [additional_args...]
#
# Strata (github.com/Niko1221/Strata) is a llama.cpp-lineage engine with a
# first-class DGX Spark port: linux-aarch64 engine, sm_121 perf defaults,
# --mmap-experts for the 128 GB unified memory pool, and measured ~46 tok/s
# decode on Qwen3.8-Flash-Next (see docs/DGX_SPARK_LINUX.md upstream).
# It serves OpenAI- and Anthropic-compatible APIs.
#
# Install (no sudo; lands in ~/.local/share/strata, `strata` on PATH):
#   curl -fsSL https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh
#
# Two model modes:
#   Catalog pack — set STRATA_FAMILY + STRATA_PACK for a tuned catalog entry
#     (e.g. STRATA_FAMILY=nvfp4 STRATA_PACK=nvfp4, or family qwen pack iq3_s).
#     `strata launch` downloads the pack itself.
#   HF GGUF repo — leave STRATA_FAMILY unset; $ACCT/$MODEL is treated as a
#     Hugging Face repo, `hf download` fetches STRATA_GGUF_PATTERN-matching
#     files into $STRATA_DATA_DIR/models/<model>/, and the folder is passed
#     via --model-path. Use this for abliterated/community GGUF quants.
#
# NOTE: `strata launch` with --no-tui starts the server as a managed
# background process and returns — this function returns while the model
# keeps serving (unlike the Docker runners, which stay foregrounded).
#
# Environment variables:
#   STRATA_FAMILY        — catalog model family (e.g. qwen, nvfp4); unset = HF repo mode
#   STRATA_PACK          — catalog pack name (default: $MODEL)
#   STRATA_GGUF_PATTERN  — hf download --include pattern for HF repo mode
#                          (default: "*", i.e. all files — set it!)
#   STRATA_DATA_DIR      — Strata data/model dir (default: $LOCAL_CACHE_DIR/strata)
#   STRATA_CONTEXT       — context size (default: 64k)
#   STRATA_ACCESS        — local|lan|cloudflare|tailscale (default: lan, to
#                          match the Docker runners' 0.0.0.0 binding)
#   STRATA_API_KEY       — if set, clients must send this key; unset = --no-api-key
#
run_strata() {
  local account="$1"
  local model="$2"
  local host_port="$3"
  shift 3
  local additional_args=("$@")

  local local_cache_dir="${LOCAL_CACHE_DIR:-$DEFAULT_LOCAL_CACHE_DIR}"
  local data_dir="${STRATA_DATA_DIR:-$local_cache_dir/strata}"
  local context="${STRATA_CONTEXT:-64k}"
  local access="${STRATA_ACCESS:-lan}"

  local -a launch_args=(
    --context "$context"
    --access "$access"
    --port "$host_port"
    --data-dir "$data_dir"
    --no-tui
    --yes
    --restart
  )

  # Repo convention is unauthenticated LAN endpoints; match it by default.
  if [ -n "${STRATA_API_KEY:-}" ]; then
    launch_args+=(--api-key "$STRATA_API_KEY")
  else
    launch_args+=(--no-api-key)
  fi

  if [ -n "${STRATA_FAMILY:-}" ]; then
    launch_args+=(--family "$STRATA_FAMILY" --model "${STRATA_PACK:-$model}")
    echo "Starting Strata server (catalog pack): $STRATA_FAMILY/${STRATA_PACK:-$model}"
  else
    # HF repo mode: download GGUF files and serve the folder via --model-path
    local model_dir="$data_dir/models/$model"
    echo "Starting Strata server (HF GGUF): $account/$model"
    if ! command -v hf >/dev/null 2>&1; then
      echo "Error: 'hf' CLI required to download $account/$model." >&2
      echo "Install with: uv tool install huggingface-hub" >&2
      exit 1
    fi
    if ! compgen -G "$model_dir/*.gguf" >/dev/null 2>&1 && [ -z "$(find "$model_dir" -name '*.gguf' -print -quit 2>/dev/null)" ]; then
      echo "Downloading $account/$model (pattern: ${STRATA_GGUF_PATTERN:-*}) -> $model_dir"
      mkdir -p "$model_dir"
      hf download "$account/$model" \
        --include "${STRATA_GGUF_PATTERN:-*}" \
        --local-dir "$model_dir"
    else
      echo "Using cached model files in $model_dir"
    fi
    # --model-path wants "a folder of shards or one .gguf" — hf download may
    # nest the shards in a subdir (e.g. swift-IQ3_S/), so point at the dir
    # that actually contains the .gguf files.
    local model_path
    model_path="$(dirname "$(find "$model_dir" -name '*.gguf' -print -quit)")"
    if [ -z "$model_path" ] || [ ! -d "$model_path" ]; then
      echo "Error: no .gguf files found under $model_dir after download." >&2
      exit 1
    fi
    launch_args+=(--model-path "$model_path")
  fi

  echo "Host Port: $host_port"
  echo "Context: $context"
  echo "Access: $access"
  echo "Data Dir: $data_dir"
  if [ -n "$STRATA_VERSION" ]; then
    echo "Strata Version: $STRATA_VERSION"
  else
    echo "Strata Version: (unpinned — set STRATA_VERSION for reproducibility)"
  fi

  mkdir -p "$data_dir"
  strata launch "${launch_args[@]}" "${additional_args[@]}"
}

# =============================================================================
# MLX runner (native Python, no Docker — Apple Silicon Mac serving)
# =============================================================================
# Usage: run_mlx <account> <model> <host_port> [additional_args...]
#
# MLX is the runtime for Apple Silicon Mac hosts (Mac Studio, MacBook Pro,
# Mac Mini with M1+ chips). It uses Apple's MLX framework via vllm-mlx,
# which provides vLLM-style serving with:
#   - Continuous batching
#   - Paged KV cache
#   - Prefix caching
#   - SSD-tiered cache
#   - OpenAI + Anthropic API compatibility
#   - Multimodal model support
#
# Install:
#   pip install vllm-mlx
#
# Requires Apple Silicon (M1+) with macOS 14+. Unified memory is used
# directly — no conversion step. Models from mlx-community on HuggingFace
# are pre-converted to MLX format; other safetensors checkpoints are
# auto-converted on first load.
#
# Environment variables:
#   MLX_CONTINUOUS_BATCHING — if "1", enable continuous batching (default: 1)
#   MLX_MAX_KV_SIZE         — max KV cache size in tokens (optional)
#
run_mlx() {
  local account="$1"
  local model="$2"
  local host_port="$3"
  shift 3
  local additional_args=("$@")

  local continuous_batching="${MLX_CONTINUOUS_BATCHING:-1}"

  echo "Starting vllm-mlx server for model: $account/$model"
  echo "Host Port: $host_port"
  echo "Continuous Batching: $continuous_batching"
  if [ -n "$MLX_VERSION" ]; then
    echo "vllm-mlx Version: $MLX_VERSION"
  else
    echo "vllm-mlx Version: (unpinned — set MLX_VERSION for reproducibility)"
  fi

  # vllm-mlx serves on the specified port with OpenAI + Anthropic APIs
  # The --continuous-batching flag enables vLLM-style batched serving
  local -a mlx_args=()
  if [ "$continuous_batching" = "1" ]; then
    mlx_args+=(--continuous-batching)
  fi

  local -a tool_args=()
  if { [ -n "${TOOL_CALL_PARSER:-}" ] || runtime_args_contain "--tool-call-parser" "${additional_args[@]}"; } &&
     ! runtime_args_contain "--enable-auto-tool-choice" "${additional_args[@]}"; then
    tool_args+=(--enable-auto-tool-choice)
  fi
  if [ -n "${TOOL_CALL_PARSER:-}" ] && ! runtime_args_contain "--tool-call-parser" "${additional_args[@]}"; then
    tool_args+=(--tool-call-parser "$TOOL_CALL_PARSER")
  fi

  vllm-mlx serve \
    --port "$host_port" \
    "${mlx_args[@]}" \
    "${tool_args[@]}" \
    "${additional_args[@]}" \
    "$account/$model"
}

# =============================================================================
# Custom container runner (for non-LLM services: TTS, STT, etc.)
# =============================================================================
# Usage: run_custom_container <image> <container_name> <host_port> <cmd...>
#
# Runs a Docker container with GPU passthrough, cache volumes, and port
# mapping — but with a caller-specified image and command. Used by
# model-tts.sh and model-stt.sh for purpose-built Docker images that
# don't fit the LLM runtime dispatch (SGLang/vLLM/FreeToken/MLX).
#
# The function provides the common Docker boilerplate:
#   --gpus all              GPU passthrough (NVIDIA)
#   --ipc=host              Shared memory for efficient GPU communication
#   --shm-size 8g           Shared memory for model loading
#   HF cache volumes        HuggingFace model cache mounted from host
#   HF token env vars       HUGGING_FACE_HUB_TOKEN passed through
#
# The caller specifies:
#   $1 — Docker image (e.g. "hwdsl2/kokoro-server:cuda")
#   $2 — Container name (used for stop_existing_container)
#   $3 — Host port (mapped to container's internal port via $CUSTOM_CONTAINER_PORT)
#   $@ — Remaining args are the container's command (optional; most images
#        have a default ENTRYPOINT/CMD)
#
# Environment variables:
#   CUSTOM_CONTAINER_PORT      — internal container port (default: 8880 for TTS,
#                                9000 for STT; set in the model script)
#   CUSTOM_IMAGE               — override the image from the model script
#   CUSTOM_CONTAINER_ENV_VARS  — space-separated allowlist of environment
#                                variable names to pass into the container
#   CUSTOM_CONTAINER_EXTRA_VOLUMES — optional Bash array of extra Docker volume
#                                specs (arrays cannot be passed through .env;
#                                this hook is for model scripts)
#   CUSTOM_CONTAINER_SKIP_HF_CACHE — set to 1/true to omit the standard HF
#                                cache bind mount when a service does not use it
#   LOCAL_CACHE_DIR            — host cache directory (same as LLM runners)
#   CONTAINER_CACHE_DIR        — container cache directory (same as LLM runners)
#
# On Apple Silicon, this function falls back to running without --gpus
# (Docker on Mac doesn't support GPU passthrough; TTS/STT models are small
# enough to run on CPU or via a native Python process instead).
#
run_custom_container() {
  local image="$1"
  local container_name="$2"
  local host_port="$3"
  shift 3
  local cmd=("$@")

  local local_cache_dir="${LOCAL_CACHE_DIR:-$DEFAULT_LOCAL_CACHE_DIR}"
  local container_cache_dir="${CONTAINER_CACHE_DIR:-$DEFAULT_CONTAIN_CACHE_DIR}"
  local internal_port="${CUSTOM_CONTAINER_PORT:-8880}"

  # Allow image override via env var (useful for testing alternative images)
  image="${CUSTOM_IMAGE:-$image}"

  echo "Starting custom container: $container_name"
  echo "Image: $image"
  echo "Host Port: $host_port -> $internal_port"

  local -a gpu_args=()
  if [ "$(detect_system)" = "nvidia" ]; then
    gpu_args+=(--gpus all)
    nvidia-smi
  else
    echo "Note: No NVIDIA GPU detected. Running without GPU acceleration."
    echo "TTS/STT models are small enough for CPU inference on most hardware."
  fi

  build_hf_env_args

  # Pass only explicitly allowlisted service configuration into the container.
  # Iterating over the whole host environment would leak unrelated secrets.
  local -a custom_env_args=()
  local env_name
  # shellcheck disable=SC2086 # Intentional word splitting: this is a simple space-separated allowlist.
  for env_name in ${CUSTOM_CONTAINER_ENV_VARS:-}; do
    case "$env_name" in
      ''|*[!A-Za-z0-9_]*|[0-9]*)
        echo "Warning: ignoring invalid CUSTOM_CONTAINER_ENV_VARS entry '$env_name'." >&2
        continue
        ;;
    esac
    if [ -n "${!env_name:-}" ]; then
      custom_env_args+=(-e "$env_name=${!env_name}")
    fi
  done

  # Model scripts can declare CUSTOM_CONTAINER_EXTRA_VOLUMES as an indexed
  # Bash array for service-specific cache/model mounts. Keep this separate
  # from CUSTOM_CONTAINER_ENV_VARS because arrays cannot be represented in
  # .env, and naive string splitting would break host paths containing spaces.
  local -a extra_volume_args=()
  if declare -p CUSTOM_CONTAINER_EXTRA_VOLUMES 2>/dev/null | grep -q '^declare -a'; then
    local volume_spec
    for volume_spec in "${CUSTOM_CONTAINER_EXTRA_VOLUMES[@]}"; do
      if [ -n "$volume_spec" ]; then
        extra_volume_args+=(-v "$volume_spec")
      fi
    done
  fi

  local -a hf_cache_volume_args=()
  case "${CUSTOM_CONTAINER_SKIP_HF_CACHE:-}" in
    1|true|TRUE|True|yes|YES|Yes|on|ON|On) ;;
    *) hf_cache_volume_args=(-v "$local_cache_dir/huggingface:$container_cache_dir/huggingface") ;;
  esac

  # Build the docker run command with common boilerplate.
  # The HF cache volume lets containers that use HF libraries reuse downloaded
  # models instead of re-downloading on every start. Services with their own
  # artifact flow (such as NeMo GGUFs) can opt out through
  # CUSTOM_CONTAINER_SKIP_HF_CACHE.
  # The --shm-size is smaller than LLM runners (8g vs 32g) because
  # TTS/STT models are much smaller and don't need as much shared memory.
  docker run --rm \
    "${gpu_args[@]}" \
    -p "$host_port:$internal_port" \
    --ipc=host \
    --shm-size 8g \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    "${hf_cache_volume_args[@]}" \
    "${extra_volume_args[@]}" \
    "${HF_ENV_ARGS[@]}" \
    "${custom_env_args[@]}" \
    --name "$container_name" \
    "$image" \
    "${cmd[@]}"
}

# =============================================================================
# =============================================================================
# llamacpp runner (native CLI, pinned fork build — pre-release architectures)
# =============================================================================
# Usage: run_llamacpp <account> <model> <host_port> [additional_args...]
#
# Some models (currently NVIDIA-Nemotron-Labs-Dory2.0-4B, a looped hybrid
# Gated DeltaProduct architecture) are not yet supported by ANY released
# inference engine:
#   - vLLM:    support under review in vllm-project/vllm#69214 (open)
#   - llama.cpp: support in ggml-org/llama.cpp#32766 (draft)
#   - Strata:  unsupported_architecture (strata#11173, open)
# NVIDIA's official interim path is a pinned fork build of llama.cpp
# (shan18/llama.cpp, branch nemotron-academia), validated by NVIDIA on
# DGX Spark GB10. This runner automates that path: clone once, build once
# (CUDA on NVIDIA, Metal on Apple Silicon), download the GGUF, and serve.
#
# The fork source is pinned to an exact revision
# (LLAMACPP_DORY_REV, default c7a2009584dce855eb7dece379010e89f1ceb521,
# the revision NVIDIA's model card pins). When upstream llama.cpp merges
# PR #32766, this runtime should be re-evaluated against Strata or a
# released llama.cpp — see internal-docs/guides/runtime-selection.md.
#
# Environment variables:
#   LLAMACPP_DORY_REPO   — fork clone URL (default: shan18/llama.cpp)
#   LLAMACPP_DORY_REV    — pinned git revision (default: NVIDIA model-card pin)
#   LLAMACPP_DORY_DIR    — build checkout dir (default: $LOCAL_CACHE_DIR/llama.cpp-dory)
#   LLAMACPP_CUDA_ARCHS  — CMAKE_CUDA_ARCHITECTURES (default: unset = native
#                          detection; GB10 is sm_121, GB300 is 103)
#   LLAMACPP_GGUF_PATTERN — hf download --include pattern (default: *.gguf)
#   LLAMACPP_CTX         — context size (default: 32768)
#   LLAMACPP_ALIAS       — OpenAI model id exposed by the server (default: dory)
#   DORY2_LOOPS          — recurrent loop count 1-4 (default: 2, NVIDIA's
#                          recommended accuracy/compute balance)
#   DORY2_KV_CACHE_MODE  — per_loop|last_loop (default: per_loop)
#
run_llamacpp() {
  local account="$1"
  local model="$2"
  local host_port="$3"
  shift 3
  local additional_args=("$@")

  local system
  system="$(detect_system)"
  local local_cache_dir="${LOCAL_CACHE_DIR:-$DEFAULT_LOCAL_CACHE_DIR}"
  local repo="${LLAMACPP_DORY_REPO:-https://github.com/shan18/llama.cpp.git}"
  local rev="${LLAMACPP_DORY_REV:-c7a2009584dce855eb7dece379010e89f1ceb521}"
  local build_root="${LLAMACPP_DORY_DIR:-$local_cache_dir/llama.cpp-dory}"
  local loops="${DORY2_LOOPS:-2}"
  local kv_mode="${DORY2_KV_CACHE_MODE:-per_loop}"
  local ctx="${LLAMACPP_CTX:-32768}"
  local alias="${LLAMACPP_ALIAS:-dory}"

  # --- Clone or update the pinned fork checkout ---
  if [ ! -d "$build_root/.git" ]; then
    echo "Cloning llama.cpp Dory2.0 fork -> $build_root"
    mkdir -p "$(dirname "$build_root")"
    git clone --branch nemotron-academia "$repo" "$build_root"
  fi
  local current_rev
  current_rev="$(git -C "$build_root" rev-parse HEAD 2>/dev/null || echo "")"
  if [ "$current_rev" != "$rev" ]; then
    echo "Pinning llama.cpp fork to $rev"
    git -C "$build_root" fetch origin
    git -C "$build_root" checkout --detach "$rev"
  fi

  # --- Build llama-server once per system ---
  local build_dir cmake_extra=()
  case "$system" in
    nvidia)
      build_dir="$build_root/build-cuda"
      cmake_extra=(-DGGML_CUDA=ON -DGGML_CUDA_GRAPHS=ON -DGGML_NATIVE=OFF)
      if [ -n "${LLAMACPP_CUDA_ARCHS:-}" ]; then
        cmake_extra+=(-DCMAKE_CUDA_ARCHITECTURES="$LLAMACPP_CUDA_ARCHS")
      fi
      ;;
    apple-silicon)
      build_dir="$build_root/build"
      cmake_extra=(
        -DCMAKE_OSX_ARCHITECTURES=arm64
        -DCMAKE_OSX_SYSROOT="$(xcrun --show-sdk-path 2>/dev/null || echo "")"
        -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON
        -DGGML_BLAS=ON -DGGML_BLAS_VENDOR=Apple
      )
      if command -v brew >/dev/null 2>&1 && brew --prefix openssl@3 >/dev/null 2>&1; then
        cmake_extra+=(-DLLAMA_OPENSSL=ON -DOPENSSL_ROOT_DIR="$(brew --prefix openssl@3)")
      fi
      ;;
    *)
      echo "Error: RUNTIME=llamacpp supports nvidia and apple-silicon only (got '$system')." >&2
      exit 1
      ;;
  esac

  local server_bin="$build_dir/bin/llama-server"
  if [ ! -x "$server_bin" ]; then
    echo "Building llama-server ($system backend) — one-time build, this takes a few minutes..."
    HF_UI_VERSION=b12110 cmake -S "$build_root" -B "$build_dir" \
      -DCMAKE_BUILD_TYPE=Release \
      -DLLAMA_BUILD_SERVER=ON \
      -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF \
      -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=ON \
      "${cmake_extra[@]}"
    cmake --build "$build_dir" --target llama-server --parallel
  fi

  if [ "$system" = "nvidia" ]; then
    export LD_LIBRARY_PATH="$build_dir/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi

  # --- Download the GGUF checkpoint ---
  local model_dir="$local_cache_dir/llamacpp-models/$model"
  local gguf
  gguf="$(find "$model_dir" -name '*.gguf' -print -quit 2>/dev/null || true)"
  if [ -z "$gguf" ]; then
    echo "Downloading $account/$model -> $model_dir"
    mkdir -p "$model_dir"
    hf download "$account/$model" \
      --include "${LLAMACPP_GGUF_PATTERN:-*.gguf}" \
      --local-dir "$model_dir"
    gguf="$(find "$model_dir" -name '*.gguf' -print -quit 2>/dev/null || true)"
    if [ -z "$gguf" ]; then
      echo "Error: no .gguf files found under $model_dir after download." >&2
      exit 1
    fi
  else
    echo "Using cached GGUF: $gguf"
  fi

  echo "Starting llama.cpp server for model: $account/$model"
  echo "Host Port: $host_port"
  echo "Loop Count: $loops (DORY2_LOOPS; 1-4, per-request override via the API is not supported by llama.cpp)"
  echo "KV Cache Mode: $kv_mode"
  echo "Context: $ctx"
  echo "Fork Revision: $rev"

  # Server flags per NVIDIA's model card. Host binding is 0.0.0.0 to match
  # the repo's unauthenticated LAN endpoint convention (the card's 127.0.0.1
  # examples are single-machine minimal configs).
  exec "$server_bin" \
    -m "$gguf" \
    --alias "$alias" \
    --host 0.0.0.0 --port "$host_port" \
    -ngl 999 \
    --ctx-size "$ctx" --parallel 1 \
    --batch-size 512 --ubatch-size 512 \
    --cache-type-k f16 --cache-type-v f16 \
    --flash-attn on \
    --no-context-shift \
    --jinja --reasoning on \
    --temp 1.0 --top-p 0.95 --top-k 0 --min-p 0 --repeat-penalty 1 \
    --override-kv "dory2.num_loops=int:$loops,dory2.recurrent_kv_cache_mode=str:$kv_mode" \
    "${additional_args[@]}"
}

# Native process runner (for TTS/STT on Apple Silicon or CPU-only systems)
# =============================================================================
# Usage: run_native <container_name> <host_port> <cmd...>
#
# Runs a native Python process (no Docker) for TTS/STT on systems where
# Docker GPU passthrough isn't available (Apple Silicon, CPU-only hosts).
# The caller provides the command to run; this function handles process
# lifecycle (stop existing, start, wait).
#
# On Apple Silicon, TTS/STT models run via:
#   - MPS (Metal Performance Shaders) for GPU acceleration, or
#   - CPU (models are small enough for real-time CPU inference)
#
# The caller is responsible for installing the Python package and
# providing the correct command. This function just manages the process.
#
run_native() {
  local container_name="$1"
  local host_port="$2"
  shift 2
  local cmd=("$@")

  echo "Starting native process: $container_name"
  echo "Port: $host_port"

  # Run the command directly. The stop_existing_container() function
  # (called by the model script before this) handles killing any
  # previous instance.
  exec "${cmd[@]}"
}
