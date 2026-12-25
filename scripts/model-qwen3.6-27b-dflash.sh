#!/usr/bin/env bash
#
# Experimental Qwen3.6-27B + DFlash speculative-decoding runner.
#
# NVIDIA (DGX Spark GB10): Qwen/Qwen3.6-27B target (SGLang)
#   - Uses z-lab/Qwen3.6-27B-DFlash as the external draft model.
#   - DFlash is not an embedded MTP head: the target checkpoint is
#     Qwen/Qwen3.6-27B and the drafter is a separate checkpoint.
#   - Keep this enabled only for latency-sensitive low-concurrency use.
#     Set SPECULATIVE_PROFILE=off for baseline measurements or high-concurrency
#     throughput work.
#   - The upgraded vLLM image also supports method=dflash. SGLang remains the
#     default because its Qwen hybrid-model recipes are currently better tuned
#     for GB10; RUNTIME=vllm is the comparison/fallback path.
#

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../libexec/runner-lib.sh
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
source "$REPO_ROOT/libexec/runner-lib.sh"

configure_model() {
  local system
  system="$(detect_system)"
  echo "Detected system: $system"

  case "$system" in
    nvidia)
      ACCT="${ACCT:-Qwen}"
      MODEL="${MODEL:-Qwen3.6-27B}"
      HOST_PORT="${HOST_PORT:-8014}"
      RUNTIME="${RUNTIME:-sglang}"
      GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.75}"
      if { [ "$RUNTIME" = sglang ] || [ "$RUNTIME" = vllm ]; } &&
         [ "$ACCT/$MODEL" = "Qwen/Qwen3.6-27B" ]; then
        SPECULATIVE_PROFILE="${SPECULATIVE_PROFILE:-qwen3-6-dflash}"
      fi
      ;;
    *)
      echo "Error: Qwen3.6-27B DFlash is currently supported only on NVIDIA hosts." >&2
      echo "Set SYSTEM=nvidia or ACCT/MODEL/RUNTIME manually for experiments." >&2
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

  # Leave attention-backend selection to the engines' GB10/SM100 model
  # overrides. For SGLang, do not force ReplaySSM here: it conflicts with the
  # extra_buffer radix-cache strategy used for prefix reuse on hybrid
  # linear-attention models.
  run_container "$ACCT" "$MODEL" "$HOST_PORT"
}

main "$@"
