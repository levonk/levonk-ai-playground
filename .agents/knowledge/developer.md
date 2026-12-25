---
date:
  created: "2026-08-01"
  knowledge-basis: "2026-08-01"
  last-used: "2026-08-01"
---

# Developer Guide: levonk-ai-playground

This guide is for developers editing the scripts. For user-facing project
overview and deploy instructions, see the root
[`AGENTS.md`](../../AGENTS.md).

## JIT Index

- Out of Scope: [`internal-docs/oos/`](../../internal-docs/oos/) — what this repo explicitly does NOT do (check before adding features)
- Improvements: [`internal-docs/improvements/INDEX.md`](../../internal-docs/improvements/INDEX.md) — potential improvements to consider (check before proposing changes)
- Anti-Patterns: [`internal-docs/anti-patterns/INDEX.md`](../../internal-docs/anti-patterns/INDEX.md) — things explicitly NOT to do (check before implementing changes)

## Setup (Development Environment)

This repo has no build, test, or lint pipeline — it is a collection of
deployment shell scripts. "Setup" means getting the runtime prerequisites on
the GPU host.

**Prerequisites:**
- NVIDIA GB10 128GB with CUDA and NVIDIA Container Toolkit
- Docker (`docker info` must succeed)
- `sudo` (cache clearing writes to `/proc/sys/vm/drop_caches`)
- `jq` (optional — test-query scripts fall back to `sed`)
- A Hugging Face token in `.env` as `HUGGING_FACE_HUB_TOKEN` (required for private/gated models)

**devbox:** A `devbox.json` is present and declares `git`, `just`,
`python315`, `huggingface-hub`, `ray`, `llmfit`, rtk bundles, `smartfo`, and
`docker`. Enter the environment with `devbox shell`. Note: `devbox.json`
references `just` targets (`bootstrap-internal`, `doctor-internal`, etc.) but
**no `justfile` exists in this repo** — those targets are inherited from the
rtk bundles. Do not assume `just build` / `just test` work here; verify before
relying on them.

## Commands

There are no build/test/lint commands. The commands that exist are the scripts
themselves.

**Deploy a model:**
```bash
./scripts/model-chat.sh       # Qwen3-Next-80B-A3B-Instruct-AWQ-4bit  -> host port 8000
./scripts/model-code.sh       # Qwen3-Coder-Next-AWQ-4bit             -> host port 8001
./scripts/model-reason.sh     # Qwen3.5-35B reasoning-distilled        -> host port 8002
./scripts/model-general.sh    # Qwen3-Next-80B-A3B-Thinking-AWQ-4bit  -> host port 8003
```

**Smoke-test a running server:**
```bash
./scripts/test-query.sh                       # auto-discovers running LLM Docker containers
./scripts/test-query.sh 'hello world'         # custom prompt, all containers
./scripts/test-query.sh -p 8002 -m qwen3 'hi' # single port, explicit model
./scripts/test-query-local.sh                 # targets remote host `ai` port 8002
```

**Override a model script via env vars** (see `libexec/runner-lib.sh` defaults):```bash
HOST_PORT=9000 ./scripts/model-chat.sh
MODEL=custom-model ACCT=my-account ./scripts/model-chat.sh
GPU_MEMORY_UTILIZATION=0.95 TENSOR_PARALLEL_SIZE=2 ./scripts/model-chat.sh
OTLP_TRACES_ENDPOINT=http://openlit:4318 ./scripts/model-chat.sh   # enable OTLP tracing
```

## Tech Stack / Environment

- **Bash** — all scripts use `set -euo pipefail`
- **Docker** — `docker run --rm --gpus all` against `nvcr.io/nvidia/vllm:26.04-py3` and other pinned service images (including `nvcr.io/nvidia/nemo-speech.cpp:26.10` for experimental streaming STT)
- **vLLM** — OpenAI-compatible server (`vllm.entrypoints.openai.api_server`)
- **Hugging Face Hub** — `hf auth login --token` for gated/private models
- **devbox (Nix)** — reproducible environment declared in `devbox.json`
- **OpenTelemetry (optional)** — `OTLP_TRACES_ENDPOINT` enables `--otlp-traces-endpoint` in vLLM and LiteLLM distributed tracing

## Workflow

1. Branch from `main`: `feature/{name}`, `fix/{name}`, or `chore/{name}`
2. Edit the script(s); follow the shared-library pattern (see Patterns)
3. Smoke-test on the GPU box: run the affected `model-*.sh`, then `./scripts/test-query.sh`
4. Commit with a conventional message (`feat(model):`, `fix(lib):`, `chore(model):`)
5. Rebase on `main` if diverged
6. Open a PR

There is no CI and no automated test suite. Verification is manual: run the
model script and confirm the vLLM server responds via `test-query.sh`. For
shell-only changes, at minimum run `bash -n` and `shellcheck -x` on edited
scripts when shellcheck is available. `model-learning.sh` also supports
`status`, `smoke`, `logs`, `rollback`, and foreground `dream` actions on the
GB10; its first start is expensive because it downloads ~47 GB and builds two
Rust source trees.

## Key Directories

- `scripts/` — user-facing entrypoints: all `model-*.sh` runners, the `test-query*.sh` tools, and `check-tool-calling.sh`
- `libexec/` — internals never called directly: `runner-lib.sh` (shared library), `tool-calling-scan.py` (metadata-only tool-calling scanner), and `system-one-server.py` (scorer service)
- `tests/` — endpoint-specific smoke tests (e.g. `test-system-one.sh` for the non-chat scorer, `test-music.sh` for the ACE-Step music API)
- `.agents/workflow/` — workflow pointers (e.g., the git-repository-management skill trigger)
- `.agents/knowledge/` — this developer guide
- `.devbox/` — devbox-generated artifacts (gitignored, do not commit)
- `internal-docs/` — out-of-scope, improvements, anti-patterns docs

## Key Files

**Scripts:**
- `libexec/runner-lib.sh` — shared library; modern `scripts/model-*.sh` runners source this. Provides `load_env`, `check_prerequisites`, `setup_huggingface`, `clear_caches`, `stop_existing_container`, `run_container`, and the tool-calling preflight hook
- `libexec/tool-calling-scan.py` / `scripts/check-tool-calling.sh` — metadata-only HF scan for chat-template tool support and runtime parser selection
- `scripts/model-*.sh` — one runner per model. Sets `ACCT`, `MODEL`, `HOST_PORT`, optional runtime flags, then calls `run_container`
- `scripts/model-learning.sh` — documented exception: a self-contained two-process SmallTide+Tsuki lifecycle runner (native `tsuki serve` plus Python waking-log proxy on ports 8011/8012). It sources the library only for shared env/system helpers; it does not call `run_container` and is NVIDIA-only because Tsuki training is CUDA-only
- `scripts/test-query.sh` — auto-discovers Docker LLM containers and POSTs an OpenAI-style chat completion to each
- `scripts/test-query-local.sh` — targets a single remote OpenAI-compatible endpoint (no Docker discovery)
- `tests/test-system-one.sh` — smoke-tests the System One scorer's `/score` endpoint
- `tests/test-music.sh` — smoke-tests the ACE-Step music API's `/health` and `/v1/models` endpoints

**Config:**
- `devbox.json` — Nix/devbox environment declaration
- `.env` — gitignored; holds `HUGGING_FACE_HUB_TOKEN` and optional `OTLP_TRACES_ENDPOINT`
- `.gitignore` — ignores `.env`, `*.log`, `*.bak`, `*.swp`, `.devbox/`

**Docs:**
- `README.md` — architecture rationale, model table, env-var reference, "add a new model" template
- `AGENTS.md` — agent guidance (primary)
- `CLAUDE.md` / `AGENT.md` — referrals to `AGENTS.md`

## Patterns

**Shared library pattern (DRY):**
- ✅ DO put shared Docker/vLLM logic in `libexec/runner-lib.sh`
- ✅ DO source the library at the top of every conventional `model-*.sh`: `source "$REPO_ROOT/libexec/runner-lib.sh"`
- ✅ DO keep each conventional `model-*.sh` thin: set `ACCT`/`MODEL`/`HOST_PORT` and model-specific flags, then call `run_container`
- ✅ DO treat `model-learning.sh` as a deliberate exception because SmallTide+Tsuki is a two-process native service with install/build/dream lifecycle actions, not a single inference container
- ✅ DO treat `model-music.sh` as a native pinned-source service: ACE-Step needs its own uv environment and task-based music API rather than the OpenAI-compatible LLM container dispatch
- ✅ DO use a unique `HOST_PORT` per model so models run simultaneously
- ✅ DO use `set -euo pipefail` in every script
- ❌ DON'T duplicate Docker run flags across model scripts — extend the library instead
- ✅ DO keep checkpoint-capability decisions (`SPECULATIVE_PROFILE`) in `model-*.sh` and engine-specific speculative/prefix-cache syntax in `runner-lib.sh`; see `internal-docs/guides/speculative-prefix-caching.md`
- ❌ DON'T hardcode a host port that another `model-*.sh` already uses

**Adding a new model** (template from README):
```bash
#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../libexec/runner-lib.sh
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
source "$REPO_ROOT/libexec/runner-lib.sh"ACCT="${ACCT:-your-account}"
MODEL="${MODEL:-your-model-name}"
HOST_PORT="${HOST_PORT:-8004}"  # pick a free port
main() {
  load_env; check_prerequisites; setup_huggingface
  clear_caches; stop_existing_container "$MODEL"
  run_container "$ACCT" "$MODEL" "$HOST_PORT" --your-flag value
}
main "$@"
```

**Env-var overrides:** All tunable values (`HOST_PORT`, `MODEL`, `ACCT`,
`GPU_MEMORY_UTILIZATION`, `TENSOR_PARALLEL_SIZE`, `MAX_NUM_BATCHED_TOKENS`,
`LOCAL_CACHE_DIR`, `CONTAINER_CACHE_DIR`, `OTLP_TRACES_ENDPOINT`) read from
env with defaults in `libexec/runner-lib.sh`. Keep this pattern for new knobs.
## Boundaries

### Always
- Source `libexec/runner-lib.sh` from every `model-*.sh`- Use `set -euo pipefail` in every script
- Pick a unique `HOST_PORT` for any new model script
- Keep the shared library the single source of Docker/vLLM run logic
- Smoke-test with `test-query.sh` after changing a runner or the library

### Ask First
- Changing the pinned vLLM image (`nvcr.io/nvidia/vllm:26.04-py3`) — affects every model
- Changing default `GPU_MEMORY_UTILIZATION` or `TENSOR_PARALLEL_SIZE` in the library — affects every model
- Adding a host port below 8000 or above 9999 (outside the current 8000–8003 convention)
- Switching the base model for an existing script (see Anti-Patterns — the Intel AutoRound revert)

### Never
- Commit `.env` or any `HUGGING_FACE_HUB_TOKEN` value
- Hardcode a HF token in a script
- Run `docker run` without `--rm` (the library always uses `--rm`; leaving containers around breaks `stop_existing_container` assumptions)
- Assume flags tuned for GB10 generalize to other GPUs without re-tuning
- Bypass `libexec/runner-lib.sh` and inline Docker run logic in a model script
## Known Gotchas

- **No justfile**: `devbox.json` declares `just` and references `just *-internal` targets, but there is no `justfile` in this repo. The targets come from rtk bundles. Verify they resolve before relying on `just build`/`just test`.
- **`clear_caches` needs sudo**: it writes `3` to `/proc/sys/vm/drop_caches`. On hosts without passwordless sudo it warns and continues — not a hard failure.
- **`hf` vs `huggingface-cli`**: `setup_huggingface` calls `hf auth login`. If only `huggingface-cli` is installed, HF login is skipped with a warning.
- **Container name = model name**: `run_container` names the container `$MODEL`. `stop_existing_container "$MODEL"` relies on this. If you override `MODEL` via env, the stop logic still works because both use the same `$MODEL`.
- **OTLP is opt-in**: `OTLP_TRACES_ENDPOINT` empty/unset = tracing disabled. Only set it when an OTLP collector (e.g., OpenLit) is reachable.
- **Speculative decoding is checkpoint-specific**: model scripts set named `SPECULATIVE_PROFILE` values only for exact checkpoints whose weight index retains compatible draft tensors. Do not copy a profile to another checkpoint merely because the base architecture supports MTP; quantized MoE drafters and external DFlash drafts have separate compatibility constraints. Engine syntax belongs in `runner-lib.sh`.
- **README model table can drift from scripts**: the README lists `model-reasoning.sh` but the actual file is `model-reason.sh`. Trust the scripts, not the table, when they disagree.

## Definition of Done

A change to a runner or the library is done when:

- [ ] The affected `model-*.sh` runs on the GPU box without manual intervention
- [ ] `./scripts/test-query.sh` returns HTTP 200 from the deployed container
- [ ] No new host port collides with an existing `model-*.sh`
- [ ] Shared logic was extended in `libexec/runner-lib.sh`, not duplicated in the runner- [ ] `.env` and any token values are absent from the diff
- [ ] The README model table and env-var list still match the scripts (or are updated)
- [ ] The closest `AGENTS.md` chain was re-read and any stale text removed
