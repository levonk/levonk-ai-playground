# vLLM Model Runner Scripts

Primarily tracks top performers from https://github.com/AlexsJones/llmfit for Nvidia GB10 128GB, CUDA w/ vLLM

> **AI agents**: see [`AGENTS.md`](AGENTS.md) for binding project context, conventions, and boundaries before editing this repo.

## Architecture

This project uses a **shared library pattern** for DRY (Don't Repeat Yourself) code organization:

- **`scripts/`** — user-facing entrypoints: one `model-*.sh` runner per model, plus the `test-query*.sh` smoke-test tools
- **`libexec/`** — internals, never called directly: `runner-lib.sh` (shared library every runner sources), `tool-calling-scan.py` (metadata-only tool-calling preflight), and `system-one-server.py` (the scorer service)
- **`tests/`** — smoke tests for endpoints the generic test-query tools can't exercise (e.g. `test-system-one.sh` for the scorer and `test-music.sh` for ACE-Step)

### Why Shell Library Instead of Ansible?

For this use case (local development playground, single-machine Docker deployment), a shell library is the appropriate choice:

**Shell Library Advantages:**
- Simple and lightweight - no additional dependencies
- Direct control over Docker commands
- Easy to debug and modify
- Fast execution with minimal overhead
- Perfect for local development workflows

**Ansible Would Be Overkill Because:**
- Designed for multi-server infrastructure orchestration
- Adds complexity for single-machine local development
- Requires Python and Ansible installation
- Overhead of inventory management and playbooks
- Better suited for production deployments across multiple hosts

## Models

Each model runs on a unique host port to allow simultaneous deployment:

| Script (in `scripts/`) | Model | Account | Host Port | VRAM | Special Config |
|--------|-------|---------|-----------|------|----------------|
| `model-chat.sh` | Qwen3-Next-80B-A3B-Instruct-AWQ-4bit | cyankiwi | 8000 | ~45 GB | SGLang, native MTP speculative decoding |
| `model-code.sh` | Qwen3-Coder-Next-AWQ-4bit | cyankiwi | 8001 | ~45 GB | SGLang; external DFlash speculative decoding is opt-in |
| `model-reason.sh` | Qwen3.5-35B-A3B-Claude-4.6-Opus-Reasoning-Distilled-GPTQ-int4 | codgician | 8002 | ~20 GB | GPTQ (vLLM fallback) |
| `model-general.sh` | Qwen3-Next-80B-A3B-Thinking-AWQ-4bit | cyankiwi | 8003 | ~45 GB | `--max-model-len 262144`, native MTP speculative decoding |
| `model-lite.sh` | Qwen3-4B-Instruct-AWQ-4bit | Qwen | 8004 | ~2.5 GB | Lightweight companion for simple tasks |
| `model-tts.sh` | Kokoro-82M | hwdsl2 | 8005 | ~0.3 GB | OpenAI-compatible `/v1/audio/speech` |
| `model-stt.sh` | Whisper large-v3-turbo | hwdsl2 | 8006 | ~1.5 GB | OpenAI-compatible `/v1/audio/transcriptions` |
| `model-flash.sh` | Qwen3.8-Flash-Next (NVFP4 pack) | nvidia | 8007 | ~68 GB | Strata runtime — GB10-tuned, ~46 tok/s |
| `model-abliterated.sh` | Huihui-Qwen3.8-27B-abliterated (bf16) | huihui-ai | 8008 | ~54 GB | Uncensored endpoint (SGLang), native MTP speculative decoding |
| `model-system-one.sh` | system-one-qwen3.5-4b-scorer-v2b (LoRA on Qwen3.5-4B-Base) | pngwn | 8009 | ~9 GB bf16 | Native Python scorer (torch+PEFT), `POST /score` — not a chat endpoint |
| `model-stt-nemo.sh` | Nemotron Speech Streaming EN 0.6B + Nemotron 3 Diarization | nvidia | 8010 | ~1–2 GB | Experimental realtime STT + speaker diarization |
| `model-learning.sh` | Qwen4-35B-A3B-Abliterated-NVFP4 + Tsuki overlays | Nu0p | 8012 | ~22–45+ GB | Experimental abliterated continual-learning endpoint (SmallTide+Tsuki; native, NVIDIA-only; internal SmallTide on 8011) |
| `model-music.sh` | ACE-Step 1.5 XL turbo + auto-selected 5Hz LM | ACE-Step | 8013 | ~20–23 GB | Native uv REST API; async `/release_task` + `/query_result` |
| `model-qwen3.6-27b-dflash.sh` | Qwen3.6-27B + Qwen3.6-27B-DFlash draft | Qwen + z-lab | 8014 | ~58 GB + KV | Experimental external DFlash speculative decoding (SGLang default; vLLM comparison path) |
| `model-dory2.sh` | NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF (BF16) | nvidia | 8015 | ~8.5 GB | Looped elastic-compute 4B (1-4 loops, `DORY2_LOOPS`); pinned llama.cpp fork build — no released engine supports Dory2 yet |

VRAM figures are approximate on the NVIDIA GB10 128GB; most LLM entries assume
AWQ-4bit / GPTQ-int4 quantization unless the row says otherwise. See [`internal-docs/platforms/`](internal-docs/platforms/INDEX.md)
for platform-specific sizing and [`internal-docs/guides/model-colocation-budget.md`](internal-docs/guides/model-colocation-budget.md)
for which models can run simultaneously.

## Usage

### Basic Usage

Run a specific model:

```bash
./scripts/model-chat.sh        # 80B chat model (port 8000)
./scripts/model-code.sh        # 80B code model (port 8001)
./scripts/model-reason.sh      # 35B reasoning model (port 8002)
./scripts/model-general.sh     # 80B thinking model (port 8003)
./scripts/model-lite.sh        # 4B lightweight model (port 8004)
./scripts/model-tts.sh         # Kokoro TTS (port 8005)
./scripts/model-stt.sh         # Whisper STT (port 8006)
./scripts/model-flash.sh       # Qwen3.8-Flash-Next via Strata (port 8007)
./scripts/model-abliterated.sh # Abliterated Qwen3.8-27B via SGLang (port 8008)
./scripts/model-system-one.sh  # System One decision scorer (port 8009)
./scripts/model-stt-nemo.sh   # Experimental NeMo realtime STT + diarization (port 8010)
./scripts/model-learning.sh start # Continual-learning Qwen4 endpoint (client port 8012)
./scripts/model-music.sh      # ACE-Step music generation API (port 8013)
./scripts/model-qwen3.6-27b-dflash.sh # Experimental Qwen3.6 DFlash endpoint (port 8014)
./scripts/model-dory2.sh     # Dory2.0 looped 4B, elastic compute (port 8015)
```

### Custom Configuration

Override configuration via environment variables:

```bash
# Change port
HOST_PORT=9000 ./scripts/model-chat.sh

# Change model
MODEL=custom-model-name ./scripts/model-chat.sh

# Change account
ACCT=my-account ./scripts/model-chat.sh

# GPU memory utilization
GPU_MEMORY_UTILIZATION=0.95 ./scripts/model-chat.sh

# Tensor parallel size (for multi-GPU)
TENSOR_PARALLEL_SIZE=2 ./scripts/model-chat.sh
```

### Tool-Calling Preflight

Chat-model runners built on the shared runner library scan Hugging Face
metadata before downloading weights or starting the runtime. The scan inspects
the model chat template (including HF-extracted GGUF metadata where available)
for tool-call support, warns when support is missing or unknown, and selects
the matching tool-call parser for SGLang, vLLM, and vllm-mlx when the wire
format is recognized.

Audit the current model choices without launching anything:

```bash
./scripts/check-tool-calling.sh          # table for scripts/model-*.sh defaults
./scripts/check-tool-calling.sh --json   # machine-readable output
./scripts/check-tool-calling.sh Qwen/Qwen3-Coder-Next-FP8
```

Use `HUGGING_FACE_HUB_TOKEN` (or `HF_TOKEN`) for gated/private repos; the
scanner reads the repo-root `.env` as well as the process environment. The
scan is metadata-only and does not download model weights. The audit covers
all conventional `scripts/model-*.sh` chat-model defaults, including legacy direct-Docker
scripts that predate the shared runner library. `model-learning.sh` is a
special SmallTide/Tsuki deployment and is audited separately because it does
not use the shared runtime launch path.

### Running Multiple Models Simultaneously

Since each model uses a unique port, you can run them simultaneously:

```bash
# Terminal 1 — chat model (~45 GB VRAM)
./scripts/model-chat.sh

# Terminal 2 — code model (~45 GB VRAM)
./scripts/model-code.sh

# Terminal 3 — reasoning model (~20 GB VRAM)
./scripts/model-reason.sh

# Terminal 4 — lite model (~2.5 GB VRAM, runs alongside anything)
./scripts/model-lite.sh

# Terminal 5 — TTS (~0.3 GB VRAM)
./scripts/model-tts.sh

# Terminal 6 — STT (~1.5 GB VRAM)
./scripts/model-stt.sh

# Terminal 7 — System One scorer (~9 GB bf16, single-pass option scoring)
./scripts/model-system-one.sh

# Terminal 8 — experimental NeMo streaming STT + diarization (~1–2 GB)
./scripts/model-stt-nemo.sh

# Terminal 9 — ACE-Step music API (lazy-loading; ~20–23 GB once models are resident)
./scripts/model-music.sh
```

See [`internal-docs/guides/model-colocation-budget.md`](internal-docs/guides/model-colocation-budget.md)
for which combinations fit within your VRAM budget.

### NeMo streaming STT and diarization (experimental)

`scripts/model-stt-nemo.sh` is a companion to the Whisper STT runner, not a
replacement for it. It uses NVIDIA NeMo-Speech.cpp with the officially
supported streaming models — not Parakeet Unified EN, which currently requires
the separate `transcribe.cpp` runtime rather than this NVIDIA server:

- **Nemotron Speech Streaming EN 0.6B** (`nemotron-en`) for cache-aware,
  low-latency English streaming transcription
- **Nemotron 3 Diarization** (`nemotron-3-diarization`) for up to eight
  speakers and word-level speaker labels when requested

It exposes port **8010**:

- `POST /v1/audio/transcriptions` — OpenAI-compatible multipart subset for
  **WAV** input
- `POST /v1/audio/diarizations` — standalone speaker segments
- `WS /v1/audio/transcriptions/realtime` — live PCM16 streaming using
  NeMo-Speech.cpp's own event protocol (not the OpenAI Realtime API)
- `GET /ready` — readiness and loaded capabilities

Example file transcription with speaker labels:

```bash
curl -X POST http://localhost:8010/v1/audio/transcriptions \
  -F file=@audio.wav \
  -F response_format=verbose_json \
  -F diarization=true
```

The default ASR model is English-only. Set `NEMO_STT_ASR_MODEL=nemotron-3.5`
for multilingual cache-aware streaming, or `parakeet-tdt` for multilingual
offline transcription (the latter rejects realtime streaming requests). Unlike
Whisper's broader upload handling, the NeMo OpenAI-compatible transcription
route expects WAV; transcode MP3/M4A first. The runner downloads pinned GGUF
artifacts on the host, verifies their SHA-256 hashes, and bind-mounts them
read-only into the model-free NGC container.

For authenticated deployments, set `NEMO_SPEECH_HTTP_API_KEY` in `.env`; API
routes then require `Authorization: Bearer <key>` while health/readiness routes
remain unauthenticated. Keep Whisper on port 8006 when you need broad upload
format handling, translation, or the existing multilingual Whisper behavior.

## Continual-learning Qwen4 endpoint (experimental)

`scripts/model-learning.sh` is a special two-process native runner for
SmallTide + Tsuki, not a conventional Docker/`runner-lib.sh` model script:

- `tsuki serve` listens on the internal SmallTide port **8011** and can host
  overnight dreams on the same live engine instead of loading a second model
  copy.
- The Tsuki waking-log proxy listens on client port **8012** (`HOST_PORT` or
  `LEARNING_PROXY_PORT` overrides it). Clients should use
  `http://127.0.0.1:8012/v1` only when that traffic is allowed to be logged
  and learned from.

The default base is `Nu0p/Qwen4-35B-A3B-Abliterated-NVFP4`: an explicitly
abliterated Qwen4 derivative in the exact RadixArk 11-shard NVFP4 layout, with
honesty-protected abliteration, edit-preserving FP4 re-rounding, and published
held-out refusal/KL measurements. Nu0p is an abliteration specialist whose
Qwen4 GGUF conversions see wide use, and the checkpoint is built on the same
RadixArk quantization recipe as Tsuki's stock baseline. That said, this is not
a safety guarantee: abliterated derivatives intentionally reduce refusals, so
keep the endpoint controlled and do not expose it to untrusted users. The
current `Huihui-Qwen3.8-27B-abliterated` checkpoint cannot be reused here
because Tsuki's native trainer is architecture-specific to
Qwen4-35B-A3B/Inkling-2-Mini. Alternatives:

```bash
LEARNING_BASE=unbound ./scripts/model-learning.sh start  # fallback: raspy135 Unbound NVFP4 (previous default)
LEARNING_BASE=stock ./scripts/model-learning.sh start    # aligned RadixArk Qwen4
LEARNING_MODEL_REPO=org/repo ./scripts/model-learning.sh start
```

The Unbound fallback line is also commented out directly in
`scripts/model-learning.sh` next to the default repo assignment.

Tsuki's overlays, skills, replay state, and canary baseline are specific to the
exact base checkpoint. The runner records the initialized base and refuses to
reuse the same learning state after switching bases. Use a separate
`LEARNING_HOME` per base when comparing them; `LEARNING_MODEL_DIR` may still
point at a shared downloaded checkpoint to avoid duplicating the ~47 GB weights.

First start clones pinned SmallTide/Tsuki source checkouts side-by-side under
`~/.cache/tsuki-smalltide`, builds them with Rust + CUDA `nvcc`, downloads
about 47 GB of NVFP4 weights, generates a base-canary set for non-stock
bases, and starts both services. Tsuki dreaming is NVIDIA CUDA-only even
though SmallTide serving also has an AMD RDNA 4/HIP backend; Apple Silicon is
unsupported. Useful actions:

```bash
./scripts/model-learning.sh start
./scripts/model-learning.sh smoke
./scripts/model-learning.sh status
./scripts/model-learning.sh dream       # foreground learning cycle
./scripts/model-learning.sh rollback
./scripts/model-learning.sh logs -f
./scripts/model-learning.sh stop
```

The proxy has no authentication of its own and intentionally writes waking
logs. The runner therefore binds both services to loopback by default. Keep
it loopback or tailnet-only. `#nolearn` excludes a message from later
distillation/training, but it does **not** keep that message out of the raw
waking logs. `TSUKI_REDACT` is applied before log writes, but the default regex
is only a token/private-key backstop, not a complete secret-management policy.
Review redaction and retention before sending sensitive content. See
[`note-tsuki-smalltide-continual-rl.md`](note-tsuki-smalltide-continual-rl.md)
for the full category/base-model analysis.

### ACE-Step music generation

`scripts/model-music.sh` serves [ACE-Step 1.5](https://github.com/ACE-Music/ACE-Step-1.5)
as a native uv-managed Python API on port **8013**. Music generation needs its
own service: it is neither text chat nor OpenAI-style TTS/STT, and ACE-Step's
API is asynchronous (`POST /release_task` → `POST /query_result` → `GET
/v1/audio`). ACE-Step's upstream default API port is 8001, which already
belongs to `model-code.sh` in this repository, so the runner uses 8013.

The runner clones a pinned upstream commit under `$ACESTEP_HOME/src`, syncs the
locked uv environment on first start, and shares checkpoints under
`$ACESTEP_HOME/checkpoints` (default: `$LOCAL_CACHE_DIR/acestep-1.5`, or
`~/.cache/acestep-1.5` when `LOCAL_CACHE_DIR` is unset). It uses the Linux
aarch64 CUDA PyTorch build on GB10 and MLX-capable macOS dependencies on Apple
Silicon. The default DiT model is `acestep-v15-xl-turbo` on NVIDIA and
`acestep-v15-turbo` elsewhere; the 5Hz LM planner and backend are auto-selected
from the detected GPU tier.
Models lazy-load on the first generation request by default (`ACESTEP_NO_INIT=true`),
so the idle API does not hold GPU memory before music is needed.

```bash
./scripts/model-music.sh
./tests/test-music.sh -h localhost -p 8013

curl -X POST http://localhost:8013/release_task \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"upbeat instrumental synthwave","audio_duration":10,"batch_size":1}'
curl -X POST http://localhost:8013/query_result \
  -H 'Content-Type: application/json' \
  -d '{"task_id_list":["<task_id>"]}'
```

The API is unauthenticated unless `ACESTEP_API_KEY` is set. Because ACE-Step
also exposes model-management and training routes, prefer setting that key in
`.env` whenever the service is bound beyond loopback. When auth is enabled,
pass the same token as `Authorization: Bearer <key>` (or to
`tests/test-music.sh` through `ACESTEP_API_KEY`/`-k`).

## Test Scripts

Two helper scripts in `scripts/` send a quick prompt to a running model server
and print the response, useful for smoke-testing a deployment after
`model-*.sh` brings it up. Endpoint-specific tests that can't use the chat
API live in `tests/` — currently `tests/test-system-one.sh` for the scorer
(`GET /health` + `POST /score` on port 8009) and `tests/test-music.sh` for
ACE-Step (`GET /health` + `GET /v1/models` on port 8013).

### `test-query.sh` — local Docker discovery

Auto-discovers running Docker containers whose image name contains `llm` and
POSTs an OpenAI-style `/v1/chat/completions` request to each, reporting HTTP
status and the returned content (or reasoning, or raw body). When no
containers are found and no `-p` is given, it falls back to host `ai` port
`8002` (overridable via `FALLBACK_HOST` / `FALLBACK_PORT`).

```bash
./scripts/test-query.sh                       # ping every running LLM container
./scripts/test-query.sh 'hello world'         # custom prompt, all containers
./scripts/test-query.sh -p 8002 -m qwen3 'hi' # single port, explicit model
```

| Option            | Default                                                              |
|-------------------|----------------------------------------------------------------------|
| `PROMPT`          | `ping`                                                               |
| `-p, --port PORT` | auto-discover from Docker                                            |
| `--HOST HOST`     | `ai` (host for manual/fallback target; overrides `FALLBACK_HOST`)    |
| `-m, --model`     | auto-detect from `/v1/models`, fall back to container name           |
| `FALLBACK_HOST`   | `ai` (used only when discovery finds nothing, no `-p`, no `--HOST`)  |
| `FALLBACK_PORT`   | `8002` (used only when discovery finds nothing and no `-p` given)    |
| `CONNECT_TIMEOUT` | `5` (curl `--connect-timeout`, seconds)                              |
| `MAX_TIME`        | `120` (curl `--max-time`, seconds)                                   |
| `MAX_TOKENS`      | `2048` (`max_tokens` in the request payload)                         |

### `test-query-local.sh` — remote host

Targets a single OpenAI-compatible endpoint on a remote machine (no Docker
discovery). Defaults to host `ai` port `8002`, so it runs with no arguments.

```bash
./scripts/test-query-local.sh                         # ping ai:8002
./scripts/test-query-local.sh 'hello world'           # custom prompt, ai:8002
./scripts/test-query-local.sh -p 8002 'hello world'   # explicit port
./scripts/test-query-local.sh -h 10.0.0.5 -p 8001 -m qwen3 hi
```

| Option            | Default                                                              |
|-------------------|----------------------------------------------------------------------|
| `PROMPT`          | `ping`                                                               |
| `-p, --port PORT` | `8002`                                                               |
| `-h, --host HOST` | `$REMOTE_HOST` or `ai`                                               |
| `--HOST HOST`     | same as `--host` (overrides the `ai` default)                        |
| `-m, --model`     | auto-detect from `/v1/models`, fall back to `default`                |
| `CONNECT_TIMEOUT` | `5` (curl `--connect-timeout`, seconds)                              |
| `MAX_TIME`        | `120` (curl `--max-time`, seconds)                                   |
| `MAX_TOKENS`      | `2048` (`max_tokens` in the request payload)                         |

Both scripts use `jq` when available and fall back to `sed`-based escaping
(`test-query.sh` only). On failure they print the curl exit code mapped to a
human message (connection refused, DNS failure, timeout, empty reply, etc.),
the underlying `curl` stderr, and — for non-200 HTTP responses — any server
error message from the JSON body plus the first 500 bytes. See the script
headers for full usage.

## Environment Variables

All scripts support these environment variables:

- `ACCT` - Hugging Face account name
- `MODEL` - Model name
- `HOST_PORT` - Host port to expose (container always uses 8000 internally)
- `LOCAL_CACHE_DIR` - Local cache directory (default: `/root/.cache`)
- `CONTAINER_CACHE_DIR` - Container cache directory (default: `/root/.cache`)
- `TENSOR_PARALLEL_SIZE` - Number of GPUs for tensor parallelism (default: 1)
- `GPU_MEMORY_UTILIZATION` - GPU memory utilization ratio (default: 0.90)
- `MAX_NUM_BATCHED_TOKENS` - Maximum batched tokens (default: 32768)
- `PREFIX_CACHING` - Prefix-cache control: `auto` (default; use engine/model support), `1` (force-enable where supported), or `0` (explicitly disable). SGLang RadixAttention is normally on; vLLM 0.35 enables APC by default for ordinary attention and hybrid Mamba/GDN models. See [`internal-docs/guides/speculative-prefix-caching.md`](internal-docs/guides/speculative-prefix-caching.md).
- `SPECULATIVE_PROFILE` - Named speculative-decoding capability (`qwen3-next-mtp`, `qwen3-5-mtp`, `qwen3-coder-next-dflash`, `qwen3-6-dflash`, or `off`). Model scripts enable this only for exact checkpoints known to retain compatible draft weights.
- `SPECULATIVE_NUM_STEPS`, `SPECULATIVE_EAGLE_TOPK`, `SPECULATIVE_NUM_DRAFT_TOKENS`, `SPECULATIVE_NUM_TOKENS`, `SPECULATIVE_DRAFT_MODEL` - Advanced speculative-decoding tunables; see the guide above before changing them.
- `KV_CACHE_DTYPE` - KV cache quantization dtype (default: empty/BF16). Set to `fp8` to enable FP8 KV cache, which halves KV cache memory and doubles concurrent session capacity with minimal quality impact. See [`internal-docs/guides/fp8-kv-cache.md`](internal-docs/guides/fp8-kv-cache.md).
- `HUGGING_FACE_HUB_TOKEN` - HF token for private models and higher Hub rate limits (loaded from `.env`); `HF_TOKEN` or `HF_HUB_TOKEN` are also accepted and normalized into Docker containers
- `OTLP_TRACES_ENDPOINT` - OTLP endpoint for OpenTelemetry tracing (e.g. `http://openlit:4318`). When set, vLLM gets `--otlp-traces-endpoint` and accepts incoming `traceparent` headers for distributed tracing with LiteLLM. Empty/unset = tracing disabled.
- `TOOL_CALLING_SCAN` - Tool-calling preflight mode: `warn` (default), `require` (fail before launch unless support is proven), or `off`.
- `TOOL_CALLING_AUTOCONFIGURE` - Set to `0`/`off`/`false`/`no` to scan without injecting runtime parser flags.
- `TOOL_CALL_PARSER` - Explicit parser override for SGLang, vLLM, and vllm-mlx. When unset, the preflight selects one from the detected wire format.
- `TOOL_CALLING_SCAN_REPO` - Scan a different Hugging Face repo than `$ACCT/$MODEL` (useful when a quant repo omits the upstream chat template).
- `TOOL_SCAN_TIMEOUT` - Metadata request timeout in seconds (default: 5 during launch preflight, 15 for the standalone scanner).

### Strata Environment Variables (`RUNTIME=strata`)

Strata is a native CLI engine (no Docker) with a tuned DGX Spark build — see
[`internal-docs/guides/runtime-selection.md`](internal-docs/guides/runtime-selection.md).
`strata launch` starts the server as a managed background process and returns.

- `STRATA_FAMILY` - Catalog model family (e.g. `nvfp4`, `qwen`). Unset = HF repo mode.
- `STRATA_PACK` - Catalog pack name (default: `$MODEL`); e.g. `nvfp4`, `iq3_s`.
- `STRATA_GGUF_PATTERN` - `hf download --include` pattern in HF repo mode (e.g. `swift-IQ3_S/*`).
- `STRATA_DATA_DIR` - Strata data/model dir (default: `$LOCAL_CACHE_DIR/strata`).
- `STRATA_CONTEXT` - Context size (default: `64k`).
- `STRATA_ACCESS` - `local|lan|cloudflare|tailscale` (default: `lan`).
- `STRATA_API_KEY` - Optional API key clients must send (default: `--no-api-key`).
- `STRATA_VERSION` - Optional version pin for reproducibility.

### Learning Endpoint Environment Variables (`model-learning.sh`)

- `LEARNING_BASE` - `abliterated` (default), `unbound` (fallback), or `stock`
- `LEARNING_MODEL_REPO` - exact Hugging Face repo override (must be an exact-layout 11-shard NVFP4 Qwen4 derivative for automatic download)
- `HOST_PORT` / `LEARNING_PROXY_PORT` - client-facing proxy port (default: `8012`)
- `LEARNING_SERVER_PORT` - internal SmallTide port (default: `8011`)
- `LEARNING_PROXY_HOST` / `LEARNING_SERVER_HOST` - bind addresses (default: `127.0.0.1`; keep loopback or tailnet-only)
- `LEARNING_HOME` - install/cache root (default: `~/.cache/tsuki-smalltide`)
- `LEARNING_DREAM_AT` - nightly dream start time `HH:MM` or `off` (default: `02:30`)
- `LEARNING_IDLE_MINS` - idle minutes before dreaming (default: `20`)
- `LEARNING_SLEEP_ARGS` - extra simple `tsuki sleep` flags
- `LEARNING_REDACT` - Python regex redacted before waking-log writes (default covers common token/private-key shapes only)
- `LEARNING_AUTO_CANARIES` - set `0` to skip first-start base-canary generation for non-stock bases (advanced: Tsuki then falls back to its incorrect-for-this-base stock references until `canaries` is run)
- `LEARNING_SKIP_DFLASH2` - set `1` to omit the optional DFlash2 drafter download
- `LEARNING_SKIP_DOWNLOAD` - set `1` when using a manually provisioned checkpoint directory (required for BF16 experiments)
- `SMALLTIDE_REF` / `TSUKI_REF` - source commit pins; `LEARNING_UPDATE=1` re-applies the pins

### TTS/STT Environment Variables

- `TTS_IMAGE` - Override the Kokoro TTS Docker image (default: `hwdsl2/kokoro-server:cuda` on NVIDIA, `hwdsl2/kokoro-server` on CPU)
- `STT_IMAGE` - Override the Whisper STT Docker image (default: `hwdsl2/whisper-server:cuda` on NVIDIA, `hwdsl2/whisper-server` on CPU)
- `TTS_CONTAINER_NAME` - Container name for TTS (default: `kokoro-tts`)
- `STT_CONTAINER_NAME` - Container name for STT (default: `whisper-stt`)
- `CUSTOM_CONTAINER_PORT` - Internal container port (auto-set by TTS/STT scripts)
- `CUSTOM_CONTAINER_ENV_VARS` - Space-separated allowlist of additional environment variable names to pass into a custom container (auto-set by the TTS/STT scripts)
- `CUSTOM_CONTAINER_SKIP_HF_CACHE` - Set to `true` to omit the standard Hugging Face cache bind mount for services with their own artifact flow
- `CUSTOM_IMAGE` - Override any custom container image (generic override)
- `KOKORO_LOCAL_ONLY` - Set to `1` for Kokoro air-gapped mode (pre-cached model only)
- `WHISPER_MODEL` - Whisper model name (default: `large-v3-turbo`; alternatives: `base`, `small`, `medium`, `large-v3`)
- `WHISPER_DEVICE` - Compute device: `cpu`, `cuda`, or `auto` (default: `auto`)
- `WHISPER_LOCAL_ONLY` - Set to `1` for Whisper air-gapped mode (pre-cached model only)
- `WHISPER_LANGUAGE` - Language code (runner default: `en`; set `auto` for automatic detection, or another code such as `ja` or `zh`)
- `WHISPER_DIARIZATION` - Set to `true` to enable optional speaker diarization (default: off)
- `WHISPER_DIARIZE_NUM_SPEAKERS` - Expected speaker count, or `-1` for automatic speaker-count detection
- `WHISPER_DIARIZE_EMBEDDING_MODEL` - Speaker embedding model (runner default: English-oriented `wespeaker_en_voxceleb_resnet34_LM.onnx`)
- `NEMO_STT_IMAGE` - NeMo-Speech.cpp Docker image (default: pinned `nvcr.io/nvidia/nemo-speech.cpp:26.10`)
- `NEMO_STT_CONTAINER_NAME` - Container name for NeMo STT (default: `nemo-stt`)
- `NEMO_STT_ASR_MODEL` - NeMo ASR model/indexed name (default: `nemotron-en`; alternatives include `nemotron-3.5` and `parakeet-tdt`)
- `NEMO_STT_DIAR_MODEL` - NeMo diarization model/indexed name (default: `nemotron-3-diarization`)
- `NEMO_STT_ENABLE_DIARIZATION` - Set to `false` to avoid loading the diarizer (default: `true`; speaker labels are still request-dependent)
- `NEMO_STT_ENDPOINTING` - Enable realtime end-of-utterance detection (default: `true`)
- `NEMO_STT_GPU` - GPU index (default: `0` on NVIDIA, `-1` CPU elsewhere)
- `NEMO_STT_MODEL_HOST_DIR` - Host cache for pinned NeMo GGUF artifacts (default: `$LOCAL_CACHE_DIR/nemo-speech/models`)
- `NEMO_STT_THREADS` - NeMo HTTP worker count (default: `4`)
- `NEMO_STT_ACCESS_LOG` - Set to `true` to log completed NeMo HTTP requests
- `NEMO_SPEECH_HTTP_API_KEY` - Optional bearer token required on NeMo API routes

### Music Generation Environment Variables (`model-music.sh`)

- `ACESTEP_HOME` - install/cache root (default: `$LOCAL_CACHE_DIR/acestep-1.5`, or `~/.cache/acestep-1.5` when `LOCAL_CACHE_DIR` is unset)
- `ACESTEP_SRC_DIR` - pinned upstream checkout (default: `$ACESTEP_HOME/src`)
- `ACESTEP_CHECKPOINTS_DIR` - shared model checkpoint cache (default: `$ACESTEP_HOME/checkpoints`)
- `ACESTEP_CONFIG_PATH` - DiT model (default: `acestep-v15-xl-turbo` on NVIDIA, `acestep-v15-turbo` elsewhere)
- `ACESTEP_CONFIG_PATH2` / `ACESTEP_CONFIG_PATH3` - optional extra DiT slots exposed through `/v1/models`
- `ACESTEP_INIT_LLM` - `auto` (default), `true`, or `false`; `false` selects DiT-only lower-VRAM operation
- `ACESTEP_LM_MODEL_PATH` - optional `acestep-5Hz-lm-0.6B`, `acestep-5Hz-lm-1.7B`, or `acestep-5Hz-lm-4B` override
- `ACESTEP_LM_BACKEND` - optional `vllm`, `pt`, or `mlx` override (normally auto-selected)
- `ACESTEP_NO_INIT` - `true` (default) lazy-loads models on first request; set `false` for eager startup loading
- `ACESTEP_API_KEY` - optional bearer/API token; strongly recommended when binding beyond loopback
- `ACESTEP_DOWNLOAD_SOURCE` - `auto` (default), `huggingface`, or `modelscope`
- `ACESTEP_REF` - upstream source commit pin; `ACESTEP_UPDATE=1` re-fetches it
- `ACESTEP_PYTHON_VERSION` - uv-managed Python version (default: `3.11`)

### System One Scorer

`model-system-one.sh` deploys `pngwn/system-one-qwen3.5-4b-scorer-v2b`, a
"System One"-style decision scorer. Two things about it are easy to get
wrong:

- **It is not a smaller model.** The artifact on HF is a LoRA adapter
  (~122 MB, ~30M trained weights) that must be loaded on top of the full
  `Qwen/Qwen3.5-4B-Base` checkpoint. Serving it still requires the entire
  4B backbone (~9 GB in bf16).
- **Its speed comes from the access pattern, not the size.** Each option of
  a question gets a scalar score in a *single forward pass* (~128 ms per
  5-option query) — there is no autoregressive generation. The output is a
  calibrated probability distribution over exactly the options you supply,
  which makes it useful for routing/triage decisions where an LLM call
  would be slower and uncalibrated.

This deployment has **two files**, unlike the LLM scripts:

- `scripts/model-system-one.sh` — the runner script (repo convention: one
  `model-*.sh` per model). Detects the system, checks Python deps, and
  launches the server on port 8009.
- `libexec/system-one-server.py` — the actual HTTP service (`POST /score`), a small
  stdlib server it launches via `run_native`. It exists because the scorer's
  classification head lives in the adapter's `modules_to_save`, which
  SGLang/vLLM/FreeToken/MLX do not load — those runtimes would serve the
  base model as a text generator, not a scorer. A native
  torch+transformers+peft process is the only way to serve the real
  scoring semantics without building a custom image.

`POST /score` accepts `{"state", "question", "options": [...]}` and returns
per-option raw scores plus temperature-calibrated probabilities. Requires
`pip install torch transformers peft` on the host. The adapter is
CC-BY-NC-4.0 (non-commercial use only).

- `S1_BASE_MODEL` - Base checkpoint (default: `Qwen/Qwen3.5-4B-Base`)
- `S1_ADAPTER` - PEFT adapter repo (default: `pngwn/system-one-qwen3.5-4b-scorer-v2b`)
- `S1_MAX_LEN` - Max sequence length (default: `384`, matches training; state is truncated first, never the question/option)
- `S1_TEMPERATURE` - Calibration temperature (default: `2.35`, fitted on val; request `"temperature": 0` for raw scores)
- `S1_BATCH_SIZE` - Options per forward pass (default: `8`)
- `S1_MAX_OPTIONS` - Max options per request (default: `64`)
- `S1_DEVICE` - `cuda`, `mps`, `cpu`, or `auto` (default: `auto`)
- `S1_DTYPE` - `bf16`, `fp16`, `fp32` (default: bf16 on GPU/MPS, fp32 on CPU)
- `S1_CONTAINER_NAME` - Process match name for stop logic (default: `system-one-server.py`)

## Adding a New Model

Create a new script in `scripts/` following this pattern (see `scripts/model-chat.sh`
for a full example, or `scripts/model-lite.sh` for a simpler one):

```bash
#!/usr/bin/env bash
#
# Your Model Runner
# Auto-detects system and selects the appropriate model + runtime.
#
# NVIDIA (DGX Spark GB10):  Your-Model-AWQ-4bit  (SGLang)
# Apple Silicon (Mac):      mlx-community Your-Model-4bit  (MLX)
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
      ACCT="${ACCT:-your-account}"
      MODEL="${MODEL:-your-model-name}"
      HOST_PORT="${HOST_PORT:-8007}"  # Use a unique port
      RUNTIME="${RUNTIME:-sglang}"
      ;;
    apple-silicon)
      ACCT="${ACCT:-mlx-community}"
      MODEL="${MODEL:-your-model-name-4bit}"
      HOST_PORT="${HOST_PORT:-8007}"
      RUNTIME="${RUNTIME:-mlx}"
      ;;
    *)
      echo "Error: Unsupported system '$system'." >&2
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
```

For TTS/STT or other non-LLM services, use `run_custom_container()` instead
of `run_container()` — see `scripts/model-tts.sh` and `scripts/model-stt.sh` for
examples. For services that can't run in any container runtime at all, either
ship a small server in `libexec/` and launch it via `run_native()` (the System
One scorer pattern), or use a pinned upstream source checkout with its own
locked environment when the service is a substantial external project (the
`model-music.sh` ACE-Step pattern).

## Shared Library Functions

`libexec/runner-lib.sh` provides:

- `load_env()` - Load `.env` file if present
- `check_prerequisites()` - Verify Docker/sudo (Docker runtimes) or CLI (native runtimes)
- `setup_huggingface()` - Authenticate with Hugging Face
- `clear_caches()` - Clear system caches (requires sudo on Linux, `purge` on macOS)
- `stop_existing_container()` - Stop running container or process if exists
- `detect_system()` - Auto-detect hardware type (nvidia, apple-silicon, vulkan, cpu)
- `detect_runtime()` - Auto-select runtime based on detected system
- `run_container()` - Dispatch to the selected runtime (sglang, vllm, freetoken, mlx, strata)
- `run_sglang_container()` - Run SGLang in Docker (dense models on GB10)
- `run_vllm_container()` - Run vLLM in Docker (GPTQ, compressed-tensors, multi-GPU PP)
- `run_freetoken()` - Run FreeToken as native Python (MoE models)
- `run_mlx()` - Run vllm-mlx as native Python (Apple Silicon)
- `run_strata()` - Run Strata as native CLI (GB10-tuned GGUF packs; catalog or HF repo mode)
- `run_custom_container()` - Run a custom Docker image (TTS, STT, other services)
- `run_native()` - Run a native Python process (TTS/STT on Apple Silicon/CPU)

## Documentation

### Platform Reference

Platform-specific deployment guides with VRAM budgets, runtime
recommendations, and co-location rules:

- [`internal-docs/platforms/INDEX.md`](internal-docs/platforms/INDEX.md) — overview
- [`internal-docs/platforms/nvidia-gb10-128gb.md`](internal-docs/platforms/nvidia-gb10-128gb.md) — GB10 (primary target)
- [`internal-docs/platforms/apple-silicon.md`](internal-docs/platforms/apple-silicon.md) — Apple Silicon Macs
- [`internal-docs/platforms/nvidia-multi-gpu-pcie.md`](internal-docs/platforms/nvidia-multi-gpu-pcie.md) — Multi-GPU PCIe (TP=1 strategy)
- [`internal-docs/platforms/nvidia-hgx-nvlink.md`](internal-docs/platforms/nvidia-hgx-nvlink.md) — HGX/NVLink (frontier models)

### General Guides

Topic guides that apply across all platforms:

- [`internal-docs/guides/INDEX.md`](internal-docs/guides/INDEX.md) — overview
- [`internal-docs/guides/kv-cache-capacity-planning.md`](internal-docs/guides/kv-cache-capacity-planning.md) — KV cache sizing formulas and tables
- [`internal-docs/guides/fp8-kv-cache.md`](internal-docs/guides/fp8-kv-cache.md) — FP8 KV cache (doubles concurrent capacity)
- [`internal-docs/guides/model-colocation-budget.md`](internal-docs/guides/model-colocation-budget.md) — Which models can run simultaneously
- [`internal-docs/guides/tensor-parallelism-guide.md`](internal-docs/guides/tensor-parallelism-guide.md) — TP=1 vs TP>1 decision framework
- [`internal-docs/guides/model-identifier-guide.md`](internal-docs/guides/model-identifier-guide.md) — How to read model names
- [`internal-docs/guides/quantization-guide.md`](internal-docs/guides/quantization-guide.md) — AWQ, GPTQ, OptiQ, FP8, BF16 trade-offs
- [`internal-docs/guides/lightweight-companion-models.md`](internal-docs/guides/lightweight-companion-models.md) — Why and how to use a lite model
- [`internal-docs/guides/ssd-wear-mitigation.md`](internal-docs/guides/ssd-wear-mitigation.md) — Protecting Mac SSDs with external storage
- [`internal-docs/guides/networking-guide.md`](internal-docs/guides/networking-guide.md) — Tailscale/tailnet for multi-device access
- [`internal-docs/guides/runtime-selection.md`](internal-docs/guides/runtime-selection.md) — Scenario → runner matrix (when to use SGLang/vLLM/FreeToken/Strata/MLX; why Basalt is out for GB10; experimental SmallTide/Tsuki continual-learning and ACE-Step music paths)
- [`internal-docs/guides/speculative-prefix-caching.md`](internal-docs/guides/speculative-prefix-caching.md) — Per-engine speculative decoding and prefix-cache defaults, constraints, and tuning guidance

### FP8 KV Cache

Enable FP8 KV cache to double concurrent session capacity with minimal
quality impact (~1-2 benchmark points vs BF16):

```bash
# Enable for any LLM model script:
KV_CACHE_DTYPE=fp8 ./scripts/model-chat.sh

# Or add to .env for all scripts:
echo 'KV_CACHE_DTYPE=fp8' >> .env
```

See [`internal-docs/guides/fp8-kv-cache.md`](internal-docs/guides/fp8-kv-cache.md) for details.

### SSD Wear Mitigation (Apple Silicon)

Apple Silicon Macs have soldered, non-replaceable SSDs. Move model storage
to an external NVMe SSD to reduce write wear:

```bash
# In .env:
LOCAL_CACHE_DIR=/Volumes/ExternalSSD/huggingface
```

See [`internal-docs/guides/ssd-wear-mitigation.md`](internal-docs/guides/ssd-wear-mitigation.md) for the full strategy.
