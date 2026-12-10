#!/usr/bin/env bash
#
# STT Model Runner — NVIDIA NeMo-Speech.cpp streaming speech-to-text
#
# Experimental companion to model-stt.sh. Runs NVIDIA's native C++ speech
# server with cache-aware streaming ASR and optional speaker diarization.
#
# Why NeMo-Speech.cpp:
#   - Nemotron Speech Streaming EN 0.6B is designed for low-latency,
#     cache-aware streaming transcription (unlike buffered Whisper chunks)
#   - Realtime WebSocket endpoint for live PCM16 microphone audio
#   - OpenAI-compatible multipart POST /v1/audio/transcriptions for WAV files
#   - Nemotron 3 Diarization supports up to 8 speakers and can attach
#     speaker labels to transcribed words
#   - Official NVIDIA multi-arch container supports linux/amd64 + linux/arm64,
#     including DGX Spark/GB10-class NVIDIA systems
#
# Important differences from model-stt.sh (Whisper):
#   - The default ASR model is English-only. Set NEMO_STT_ASR_MODEL=nemotron-3.5
#     for the multilingual streaming model, or parakeet-tdt for multilingual
#     offline transcription (parakeet-tdt rejects realtime streaming requests).
#   - The OpenAI-compatible transcription subset expects WAV uploads. It does
#     not accept arbitrary MP3/M4A uploads on that route; transcode first or
#     use the realtime PCM16 WebSocket endpoint.
#   - The realtime endpoint uses NeMo-Speech.cpp's own WebSocket event
#     protocol, not the OpenAI Realtime API.
#   - This is not the Parakeet Unified EN transcribe.cpp path. NeMo-Speech.cpp
#     does not currently list that model as supported; nemotron-en is the
#     officially deployable cache-aware English streaming model.
#   - This runner loads the diarization model by default, but speaker labels
#     are computed only when a request sets diarization/speaker_diarization.
#
# Port: 8010 (Whisper remains on 8006)
# API:  POST /v1/audio/transcriptions           (OpenAI-compatible WAV subset)
#       POST /v1/audio/diarizations             (NeMo extension)
#       WS   /v1/audio/transcriptions/realtime  (live PCM16, NeMo protocol)
#       GET  /ready                             (readiness/capabilities)
#
# Usage:
#   ./scripts/model-stt-nemo.sh                  # start on port 8010
#   HOST_PORT=9010 ./scripts/model-stt-nemo.sh   # custom port
#
# Optional configuration:
#   NEMO_STT_IMAGE              — container image (default pinned 26.10)
#   NEMO_STT_ASR_MODEL          — indexed alias/repo below, or a host GGUF path
#                                 (default: nemotron-en)
#   NEMO_STT_DIAR_MODEL         — diarization model (default: nemotron-3-diarization)
#   NEMO_STT_ENABLE_DIARIZATION — true/false; loads diarizer (default: true)
#   NEMO_STT_ENDPOINTING        — true/false; realtime end-of-utterance (default: true)
#   NEMO_STT_GPU                — GPU index; default 0 on NVIDIA, -1 elsewhere
#   NEMO_STT_THREADS            — HTTP worker count (default: 4)
#   NEMO_STT_ACCESS_LOG         — true/false; log completed HTTP requests (default: false)
#   NEMO_STT_MODEL_HOST_DIR     — host model cache (default: LOCAL_CACHE_DIR/nemo-speech/models)
#   NEMO_SPEECH_HTTP_API_KEY    — optional bearer token required on API routes
#
# Supported indexed ASR aliases/repos: nemotron-en, nemotron-3.5,
# parakeet-tdt, parakeet-ctc. Supported diarization aliases/repos:
# nemotron-3-diarization, nemotron-diar, sortformer, sortformer-diar.
# Downloads use pinned Hugging Face revisions and SHA-256 verification, then
# are bind-mounted read-only into the otherwise model-free NGC container.
#
# Examples:
#   curl http://localhost:8010/ready
#
#   curl -X POST http://localhost:8010/v1/audio/transcriptions \
#     -F file=@audio.wav \
#     -F response_format=verbose_json \
#     -F diarization=true
#
#   curl -X POST http://localhost:8010/v1/audio/diarizations \
#     -F file=@meeting.wav
#
# See:
#   - https://github.com/NVIDIA/NeMo-Speech.cpp
#   - https://catalog.ngc.nvidia.com/orgs/nvidia/-/containers/nemo-speech.cpp/26.10
#   - https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b
#   - https://huggingface.co/nvidia/Nemotron-3-Diarization
#

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../libexec/runner-lib.sh
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
source "$REPO_ROOT/libexec/runner-lib.sh"

# Pin the public NVIDIA NGC image. The tag is multi-architecture
# (linux/amd64 + linux/arm64) and has been used upstream on DGX Spark.
NEMO_STT_IMAGE_DEFAULT="nvcr.io/nvidia/nemo-speech.cpp:26.10"
NEMO_STT_INTERNAL_PORT=8080
NEMO_STT_CONTAINER_MODEL_DIR="/models"

nemo_stt_is_enabled() {
  case "${1:-}" in
    1|true|TRUE|True|yes|YES|Yes|on|ON|On) return 0 ;;
    *) return 1 ;;
  esac
}

# Print "repo|revision|filename|sha256" for the NeMo-Speech.cpp indexed
# models used by this runner. Values mirror models/index.json in the upstream
# release; pinning both revision and hash keeps the deployment reproducible.
nemo_stt_model_spec() {
  case "$1" in
    nemotron-en|nvidia/nemotron-speech-streaming-en-0.6b)
      printf '%s|%s|%s|%s\n' \
        'nvidia/nemotron-speech-streaming-en-0.6b' \
        'ebe59e5a817142986528bbbee5dba8db7b38ed50' \
        'nemotron-speech-streaming-en-0.6b.q8_0.gguf' \
        'd9a01898d2a611c8764e23a1c2f45e70bbd5a425dc4de93692ac951dd603812d'
      ;;
    nemotron-3.5|nemotron-asr|nvidia/nemotron-3.5-asr-streaming-0.6b)
      printf '%s|%s|%s|%s\n' \
        'nvidia/nemotron-3.5-asr-streaming-0.6b' \
        '1c8deaecc64b91f034d73e08dd8b64625eb3395d' \
        'nemotron-3.5-asr-streaming-0.6b.q8_0.gguf' \
        'a5c435f294eea8f88ce68dd27b8c3bfea7f777cb2fbba04fcd30eaa555f429ae'
      ;;
    parakeet-tdt|nvidia/parakeet-tdt-0.6b-v3)
      printf '%s|%s|%s|%s\n' \
        'nvidia/parakeet-tdt-0.6b-v3' \
        '541d1f99c6b0c3cd0b11a95167540bb8edefd82b' \
        'parakeet-tdt-0.6b-v3.q8_0.gguf' \
        'e3880d0aaaaf2c308ea2c35016b2b895c423eb3fda924c1b463d1c19b7f4d32e'
      ;;
    parakeet-ctc|nvidia/parakeet-ctc-1.1b)
      printf '%s|%s|%s|%s\n' \
        'nvidia/parakeet-ctc-1.1b' \
        '20e63a0fed6aedba145b74b826dbd41df0941730' \
        'parakeet-ctc-1.1b.q8_0.gguf' \
        '6584fc0fdacf1c220401ea4c3a1d5b44454b655c141cb8672178072c203d92b8'
      ;;
    nemotron-3-diarization|nemotron-diar|nvidia/Nemotron-3-Diarization)
      printf '%s|%s|%s|%s\n' \
        'nvidia/Nemotron-3-Diarization' \
        'f667ed73aee57d40cc39428eb768b4fd87a0a29e' \
        'Nemotron-3-Diarization.q8_0.gguf' \
        '08456d9e22cd9a323c0364d98375f3746d6e68507ebb705cd46438c534c7a3a1'
      ;;
    sortformer|sortformer-diar|nvidia/diar_streaming_sortformer_4spk-v2)
      printf '%s|%s|%s|%s\n' \
        'nvidia/diar_streaming_sortformer_4spk-v2' \
        '5240a64075176943f677d30fa2171c780229f341' \
        'diar_streaming_sortformer_4spk-v2.q8_0.gguf' \
        '0679cfeb1ce356d0dea9470b31274f4bfc7eb927497d82005483770666da998a'
      ;;
    *)
      return 1
      ;;
  esac
}

nemo_stt_sha256_file() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  else
    echo "Error: neither sha256sum nor shasum is available for model verification." >&2
    exit 1
  fi
}

# Download one pinned public GGUF artifact to the host cache and verify it.
# The NGC runtime image is intentionally model-free and scratch-like; relying
# on in-container indexed downloads would depend on tools the image does not
# provide. Host-side download also lets the container mount models read-only.
nemo_stt_download_model() {
  local repo="$1"
  local revision="$2"
  local filename="$3"
  local expected_sha="$4"
  local dest="$NEMO_STT_MODEL_HOST_DIR/$filename"
  local tmp="$dest.tmp"
  local url="https://huggingface.co/$repo/resolve/$revision/$filename"
  local actual_sha
  local -a curl_args=()

  if [ -f "$dest" ]; then
    actual_sha="$(nemo_stt_sha256_file "$dest")"
    if [ "$actual_sha" = "$expected_sha" ]; then
      echo "Using cached NeMo model: $dest"
      return 0
    fi
    echo "Warning: cached model hash mismatch for $dest; downloading again." >&2
  fi

  command -v curl >/dev/null 2>&1 || {
    echo "Error: curl is required to download NeMo speech models." >&2
    exit 1
  }

  # These indexed NVIDIA artifacts are public. Do not put an HF bearer token
  # in curl's argv, where it would be visible in the process list.
  curl_args=(-fL --retry 3 --retry-delay 2 --connect-timeout 20)

  echo "Downloading NeMo model: $repo/$filename"
  if ! curl "${curl_args[@]}" -C - -o "$tmp" "$url"; then
    echo "Warning: resumable download failed; retrying from scratch." >&2
    rm -f "$tmp"
    if ! curl "${curl_args[@]}" -o "$tmp" "$url"; then
      echo "Error: failed to download $url" >&2
      exit 1
    fi
  fi

  actual_sha="$(nemo_stt_sha256_file "$tmp")"
  if [ "$actual_sha" != "$expected_sha" ]; then
    echo "Warning: downloaded model hash mismatch; retrying from scratch." >&2
    rm -f "$tmp"
    if ! curl "${curl_args[@]}" -o "$tmp" "$url"; then
      echo "Error: failed to download $url" >&2
      exit 1
    fi
    actual_sha="$(nemo_stt_sha256_file "$tmp")"
  fi

  if [ "$actual_sha" != "$expected_sha" ]; then
    rm -f "$tmp"
    echo "Error: SHA-256 verification failed for $filename." >&2
    echo "Expected: $expected_sha" >&2
    echo "Actual:   $actual_sha" >&2
    exit 1
  fi

  mv -f "$tmp" "$dest"
}

# Resolve an indexed model or existing host GGUF file to the path visible in
# the container. The resolved path is returned in NEMO_STT_RESOLVED_MODEL.
nemo_stt_resolve_model() {
  local logical_model="$1"
  local role="$2"
  local spec repo revision filename expected_sha basename mount_name

  NEMO_STT_RESOLVED_MODEL=""

  if [ -f "$logical_model" ]; then
    basename="${logical_model##*/}"
    # Docker bind mounts require absolute host paths; a relative GGUF path is
    # convenient for operators but would otherwise be parsed as a named volume.
    logical_model="$(cd "$(dirname "$logical_model")" && pwd)/$basename"
    mount_name="custom-$role-$basename"
    CUSTOM_CONTAINER_EXTRA_VOLUMES+=("$logical_model:$NEMO_STT_CONTAINER_MODEL_DIR/$mount_name:ro")
    NEMO_STT_RESOLVED_MODEL="$NEMO_STT_CONTAINER_MODEL_DIR/$mount_name"
    return 0
  fi

  if ! spec="$(nemo_stt_model_spec "$logical_model")"; then
    echo "Error: unsupported NeMo $role model '$logical_model'." >&2
    echo "Use one of the documented indexed aliases/repos, or pass an existing host GGUF file path." >&2
    exit 1
  fi

  IFS='|' read -r repo revision filename expected_sha <<< "$spec"
  nemo_stt_download_model "$repo" "$revision" "$filename" "$expected_sha"
  NEMO_STT_RESOLVED_MODEL="$NEMO_STT_CONTAINER_MODEL_DIR/$filename"
}

configure_stt_nemo() {
  local system
  system="$(detect_system)"
  echo "Detected system: $system"

  NEMO_STT_IMAGE="${NEMO_STT_IMAGE:-$NEMO_STT_IMAGE_DEFAULT}"
  NEMO_STT_CONTAINER_NAME="${NEMO_STT_CONTAINER_NAME:-nemo-stt}"
  HOST_PORT="${HOST_PORT:-8010}"
  CUSTOM_CONTAINER_PORT="$NEMO_STT_INTERNAL_PORT"
  USE_DOCKER=1

  case "$system" in
    nvidia)
      NEMO_STT_GPU="${NEMO_STT_GPU:-0}"
      ;;
    apple-silicon|vulkan|cpu)
      # The NGC image is CUDA-oriented, but the small speech models can fall
      # back to CPU for evaluation when the runtime supports it. Production
      # realtime use is intended for the NVIDIA target.
      NEMO_STT_GPU="${NEMO_STT_GPU:--1}"
      echo "Warning: NeMo STT is experimental on non-NVIDIA systems; using CPU device -1." >&2
      ;;
    *)
      echo "Error: Unsupported system '$system' for NeMo STT." >&2
      echo "Set SYSTEM=nvidia|apple-silicon|vulkan|cpu or NEMO_STT_IMAGE manually." >&2
      exit 1
      ;;
  esac

  NEMO_STT_ASR_MODEL="${NEMO_STT_ASR_MODEL:-nemotron-en}"
  NEMO_STT_DIAR_MODEL="${NEMO_STT_DIAR_MODEL:-nemotron-3-diarization}"
  NEMO_STT_ENABLE_DIARIZATION="${NEMO_STT_ENABLE_DIARIZATION:-true}"
  NEMO_STT_ENDPOINTING="${NEMO_STT_ENDPOINTING:-true}"
  NEMO_STT_THREADS="${NEMO_STT_THREADS:-4}"
  NEMO_STT_ACCESS_LOG="${NEMO_STT_ACCESS_LOG:-false}"
  NEMO_STT_MODEL_HOST_DIR="${NEMO_STT_MODEL_HOST_DIR:-${LOCAL_CACHE_DIR:-$DEFAULT_LOCAL_CACHE_DIR}/nemo-speech/models}"

  # NeMo uses pinned GGUF artifacts from NEMO_STT_MODEL_HOST_DIR rather than
  # the Python/Hugging Face cache layout, so omit the standard HF bind mount.
  CUSTOM_CONTAINER_SKIP_HF_CACHE="${CUSTOM_CONTAINER_SKIP_HF_CACHE:-true}"

  # Forward only explicit service settings. NEMO_SPEECH_HTTP_API_KEY is the
  # upstream server's preferred way to configure authentication without
  # putting the secret in command-line arguments. Append it even when the
  # shared .env already uses CUSTOM_CONTAINER_ENV_VARS for another service.
  CUSTOM_CONTAINER_ENV_VARS="${CUSTOM_CONTAINER_ENV_VARS:-}"
  case " $CUSTOM_CONTAINER_ENV_VARS " in
    *" NEMO_SPEECH_HTTP_API_KEY "*) ;;
    *) CUSTOM_CONTAINER_ENV_VARS="$CUSTOM_CONTAINER_ENV_VARS NEMO_SPEECH_HTTP_API_KEY" ;;
  esac
}

prepare_nemo_models() {
  mkdir -p "$NEMO_STT_MODEL_HOST_DIR" 2>/dev/null || {
    echo "Error: cannot create NeMo model cache: $NEMO_STT_MODEL_HOST_DIR" >&2
    echo "Set LOCAL_CACHE_DIR or NEMO_STT_MODEL_HOST_DIR to a writable directory." >&2
    exit 1
  }
  NEMO_STT_MODEL_HOST_DIR="$(cd "$NEMO_STT_MODEL_HOST_DIR" && pwd)"
  if [ ! -w "$NEMO_STT_MODEL_HOST_DIR" ]; then
    echo "Error: NeMo model cache is not writable: $NEMO_STT_MODEL_HOST_DIR" >&2
    echo "Set LOCAL_CACHE_DIR or NEMO_STT_MODEL_HOST_DIR to a writable directory." >&2
    exit 1
  fi
  CUSTOM_CONTAINER_EXTRA_VOLUMES=("$NEMO_STT_MODEL_HOST_DIR:$NEMO_STT_CONTAINER_MODEL_DIR:ro")

  nemo_stt_resolve_model "$NEMO_STT_ASR_MODEL" asr
  NEMO_STT_ASR_CONTAINER_MODEL="$NEMO_STT_RESOLVED_MODEL"

  NEMO_STT_DIAR_CONTAINER_MODEL=""
  if nemo_stt_is_enabled "$NEMO_STT_ENABLE_DIARIZATION"; then
    nemo_stt_resolve_model "$NEMO_STT_DIAR_MODEL" diar
    NEMO_STT_DIAR_CONTAINER_MODEL="$NEMO_STT_RESOLVED_MODEL"
  fi
}

main() {
  load_env
  configure_stt_nemo

  if [ "$USE_DOCKER" = "1" ]; then
    command -v docker >/dev/null 2>&1 || {
      echo "Error: docker not found. Install Docker or use a native NeMo-Speech.cpp install." >&2
      exit 1
    }
    if ! docker info >/dev/null 2>&1; then
      echo "Error: Docker is not running. Please start Docker and try again." >&2
      exit 1
    fi
  fi

  # Resolve and download models before stopping the old container, minimizing
  # downtime when this script is used as a restart mechanism.
  prepare_nemo_models

  # Clear caches (helps when co-locating with LLM models).
  clear_caches

  # Stop any existing NeMo STT container/process.
  stop_existing_container "$NEMO_STT_CONTAINER_NAME"

  local -a serve_cmd=(
    serve
    --host 0.0.0.0
    --port "$NEMO_STT_INTERNAL_PORT"
    --threads "$NEMO_STT_THREADS"
    --asr-model "$NEMO_STT_ASR_CONTAINER_MODEL"
    --gpu "$NEMO_STT_GPU"
  )

  if [ -n "$NEMO_STT_DIAR_CONTAINER_MODEL" ]; then
    serve_cmd+=(--diar-model "$NEMO_STT_DIAR_CONTAINER_MODEL")
  fi

  if nemo_stt_is_enabled "$NEMO_STT_ENDPOINTING"; then
    serve_cmd+=(--endpointing)
  fi

  if nemo_stt_is_enabled "$NEMO_STT_ACCESS_LOG"; then
    serve_cmd+=(--access-log)
  fi

  echo "NeMo ASR model: $NEMO_STT_ASR_MODEL -> $NEMO_STT_ASR_CONTAINER_MODEL"
  if [ -n "$NEMO_STT_DIAR_CONTAINER_MODEL" ]; then
    echo "NeMo diarization model: $NEMO_STT_DIAR_MODEL -> $NEMO_STT_DIAR_CONTAINER_MODEL"
  else
    echo "NeMo diarization model: disabled"
  fi
  echo "NeMo model cache (host): $NEMO_STT_MODEL_HOST_DIR"

  run_custom_container "$NEMO_STT_IMAGE" "$NEMO_STT_CONTAINER_NAME" "$HOST_PORT" "${serve_cmd[@]}"
}

main "$@"
