#!/usr/bin/env bash
#
# Dory2.0 Runner — Elastic-Compute Looped Companion Model
#
# NVIDIA-Nemotron-Labs-Dory2.0-4B is a 4B looped language model whose
# accuracy scales with inference compute: a shared recurrent block runs 1-4
# times per token (set DORY2_LOOPS), so one checkpoint serves multiple
# compute budgets. At two loops (the default) NVIDIA reports better accuracy
# AND lower cost per solved task than one loop on most benchmarks; at four
# loops it competes with models several times its size (AIME25 94.6,
# SWE-bench Verified 65.5).
#
# Why run it alongside the primary models:
#   - ~8.5 GB (BF16 GGUF) — co-locates on GB10 128GB with any primary model,
#     like model-lite.sh but with far stronger reasoning at 2-4 loops
#   - 44% fewer output tokens at four loops than at one — good for agentic
#     loops where token efficiency matters
#   - Hybrid Gated DeltaProduct layers: fixed-size state per head, so KV
#     memory does not grow with context length for 23 of 29 mixing layers
#
# IMPORTANT runtime caveat: as of December 2026, NO released inference
# engine supports the Dory2 architecture (vllm-project/vllm#69214 open,
# ggml-org/llama.cpp#32766 draft, Strata unsupported). This script therefore
# uses RUNTIME=llamacpp, which builds NVIDIA's pinned llama.cpp fork
# (shan18/llama.cpp nemotron-academia @ c7a20095) — the exact path NVIDIA
# validates on DGX Spark in the model card. Re-evaluate against upstream
# once the PRs merge.
#
# Useful env overrides:
#   DORY2_LOOPS=1|2|3|4      loop count (default 2; 4 = max accuracy)
#   LLAMACPP_CTX=131072      larger context (validated up to 256K)
#
# Auto-detects system and selects the appropriate backend:
#
# NVIDIA (DGX Spark GB10):  CUDA build of the pinned llama.cpp fork
# Apple Silicon (Mac):      Metal build of the pinned llama.cpp fork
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
    nvidia|apple-silicon)
      # Same GGUF checkpoint on both platforms — the fork build differs
      # (CUDA vs Metal), handled inside run_llamacpp().
      ACCT="${ACCT:-nvidia}"
      MODEL="${MODEL:-NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF}"
      HOST_PORT="${HOST_PORT:-8015}"
      RUNTIME="${RUNTIME:-llamacpp}"
      ;;
    *)
      echo "Error: Unsupported system '$system' for Dory2.0." >&2
      echo "The pinned llama.cpp fork build supports nvidia (CUDA) and apple-silicon (Metal)." >&2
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

  run_container "$ACCT" "$MODEL" "$HOST_PORT"
}

main "$@"
