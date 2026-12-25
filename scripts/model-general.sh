#!/usr/bin/env bash
#
# General/Thinking Model Runner
# Auto-detects system and selects the appropriate model + runtime.
#
# NVIDIA (DGX Spark GB10):  Qwen3-Next-80B-A3B-Thinking-AWQ-4bit  (vLLM, speculative decoding)
# Apple Silicon (Mac Studio): mlx-community Qwen3-Next-80B-A3B-Thinking 4bit  (MLX)
#

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../libexec/runner-lib.sh
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
source "$REPO_ROOT/libexec/runner-lib.sh"

# Per-system model configuration
configure_model() {
  local system
  system="$(detect_system)"
  echo "Detected system: $system"

  case "$system" in
    nvidia)
      ACCT="${ACCT:-cyankiwi}"
      MODEL="${MODEL:-Qwen3-Next-80B-A3B-Thinking-AWQ-4bit}"
      HOST_PORT="${HOST_PORT:-8003}"
      RUNTIME="${RUNTIME:-vllm}"
      MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
      # This exact AWQ checkpoint retains quantized mtp.* tensors. The profile
      # is translated by runner-lib into vLLM or SGLang syntax; disable with
      # SPECULATIVE_PROFILE=off for high-concurrency throughput benchmarks.
      if [ "$ACCT/$MODEL" = "cyankiwi/Qwen3-Next-80B-A3B-Thinking-AWQ-4bit" ]; then
        SPECULATIVE_PROFILE="${SPECULATIVE_PROFILE:-qwen3-next-mtp}"
      fi
      ;;
    apple-silicon)
      ACCT="${ACCT:-mlx-community}"
      MODEL="${MODEL:-Qwen3-Next-80B-A3B-Thinking-4bit}"
      HOST_PORT="${HOST_PORT:-8003}"
      RUNTIME="${RUNTIME:-mlx}"
      MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
      ;;
    vulkan)
      ACCT="${ACCT:-Qwen}"
      MODEL="${MODEL:-Qwen3-Next-80B-A3B-Thinking-GGUF}"
      HOST_PORT="${HOST_PORT:-8003}"
      RUNTIME="${RUNTIME:-vllm}"
      ;;
    *)
      echo "Error: Unsupported system '$system' for general/thinking model." >&2
      echo "Set SYSTEM=nvidia|apple-silicon|vulkan or ACCT/MODEL/RUNTIME manually." >&2
      exit 1
      ;;
  esac
}

main() {
  load_env
  configure_model
  check_prerequisites
  setup_huggingface
  clear_caches
  stop_existing_container "$MODEL"

  local system
  system="$(detect_system)"

  case "$system" in
    nvidia)
      # SPECULATIVE_PROFILE supplies MTP flags. Context length uses each
      # engine's spelling when the runtime is overridden.
      case "$RUNTIME" in
        vllm)
          run_container "$ACCT" "$MODEL" "$HOST_PORT" \
            --max-model-len "$MAX_MODEL_LEN"
          ;;
        sglang)
          run_container "$ACCT" "$MODEL" "$HOST_PORT" \
            --context-length "$MAX_MODEL_LEN"
          ;;
        *)
          run_container "$ACCT" "$MODEL" "$HOST_PORT"
          ;;
      esac
      ;;
    apple-silicon)
      # MLX: pass max-model-len as extra arg; no speculative-config equivalent
      run_container "$ACCT" "$MODEL" "$HOST_PORT" \
        --max-kv-size "$MAX_MODEL_LEN"
      ;;
    *)
      # Vulkan / CPU fallback: no speculative decoding
      run_container "$ACCT" "$MODEL" "$HOST_PORT"
      ;;
  esac
}

main "$@"
