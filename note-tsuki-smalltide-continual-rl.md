---
title: "Tsuki + SmallTide: Continual-RL Qwen4 Serving — Category Replacement and Base-Model Substitution Analysis"
date:
  created: 2026-12-15
  knowledge-basis: 2026-12-15
  last-used: 2026-12-15
tags:
  - research
  - inference-engine
  - smalltide
  - tsuki
  - continual-learning
  - qwen4
  - abliterated
  - adr-update-candidate
aliases:
  - Tsuki note
  - SmallTide note
  - Qwen4 continual learning note
related:
  - "[[adr-202608021744-sglang-glom-runtime-mapping]]"
  - "[[note-project-maya-frontier-moe-serving]]"
  - "[[note-sglang-1-landscape]]"
  - "[[internal-docs/guides/runtime-selection]]"
source:
  - "https://github.com/raspy135/tsuki"
  - "https://github.com/raspy135/tsuki/blob/main/docs/DESIGN.md"
  - "https://github.com/raspy135/smalltide"
  - "https://github.com/raspy135/SmallTide/releases/tag/v0.9.6"
  - "https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4"
  - "https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound"
  - "https://huggingface.co/raspy135/Qwen4-35B-A3B-Unbound-NVFP4"
  - "https://huggingface.co/Nu0p/Qwen4-35B-A3B-Abliterated-NVFP4"
  - "https://huggingface.co/w3joe/Qwen4-35B-A3B-abliterated-NVFP4"
  - "https://huggingface.co/yeh-cycraft/Qwen4-35B-A3B-abliterated-NVFP4"
  - "https://huggingface.co/satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated"
  - "https://huggingface.co/orcarouter/Qwen4-35B-A3B-abliterated"
  - "https://huggingface.co/mrfakename/Qwen4-35B-A3B-abliterated"
  - "https://huggingface.co/lavendercomputing/Qwen4-35B-A3B-abliterated"
  - "https://huggingface.co/Quat3rnion/Qwen4-35B-A3B-BF16-abliterated"
---

# Tsuki + SmallTide: Continual-RL Qwen4 Serving

> Research note — evaluates [Tsuki](https://github.com/raspy135/tsuki),
> [SmallTide](https://github.com/raspy135/smalltide), and Qwen4-35B-A3B as
> replacements or complements for this repo's current per-category model
> defaults, including whether an abliterated or otherwise substituted base
> checkpoint can be used.

## TL;DR

**Tsuki is not a model and not a general inference server.** It is a pure
Rust+CUDA continual-learning engine for SmallTide: it collects daytime chat
and tool-use logs, self-distills/RLs them overnight, and emits small BF16
LoRA overlays that SmallTide hot-reloads in about a second. Its flagship
native trainer currently supports **only two architectures**:
**Qwen4-35B-A3B** and **Inkling-2-Mini**. It cannot train the repo's current
Qwen3/Qwen3.5/Qwen3.8/80B favorite checkpoints as-is.

**SmallTide is the serving half.** It is a compact Rust OpenAI-compatible
server with NVIDIA CUDA and AMD RDNA 4/HIP backends, native NVFP4/FP8/BF16
expert packing, multi-lane continuous batching, tool calls, vision, a
1M-token context path, and DGX Spark/GB10 support. On the GB10 it is a serious experimental challenger: upstream
reports Qwen4-35B-A3B-NVFP4 at roughly 60-229 tok/s depending on workload,
with quality claims of GPQA 87.88%, AIME 2024 93.33%, and LiveCodeBench v6
66.67% for the NVFP4 build. Treat those as self-reported upstream numbers,
not local measurements.

**Recommendation:** do **not** wholesale replace the current category
favorites yet. Add SmallTide+Tsuki as an experimental **adaptive** endpoint
and A/B it against the existing defaults. It is most promising for:

1. **reason** — same broad 35B-A3B class, strong claimed math/reasoning
   quality, and continual RL directly targets reasoning/tool trajectories;
2. **code** — plausible challenger because of the claimed LiveCodeBench score
   and overnight adaptation to this repo's real agent/tool traces;
3. **abliterated/uncensored** — Qwen4-35B-A3B-Unbound is SmallTide's default
   release path, and several Qwen4-compatible abliterated NVFP4 checkpoints
   exist;
4. **flash/fast general** — potentially higher decode throughput than the
   current Strata Qwen3.8-Flash endpoint, though not necessarily higher
   quality.

It is a poor fit for **lite** because the checkpoint footprint and serving
VRAM floor are far above Qwen3-4B despite only ~3B active parameters. It is
irrelevant to **TTS/STT**. It should not replace the 80B chat/general pair
until it wins local task-level comparisons, because those endpoints are
larger, already tuned, and intentionally diverse.

## What Tsuki actually is

| Component | Role | Important limitation |
|-----------|------|----------------------|
| SmallTide | Rust inference server; loads safetensors, packs MoE experts into `.stide`, serves OpenAI-compatible `/v1` | NVIDIA CUDA or AMD RDNA 4/HIP on Windows/Linux; no Metal/Apple Silicon serving path |
| Tsuki waking proxy | Sits in front of the server and logs request/response/tool traces for later learning | Privacy-sensitive: it sees and stores daytime traffic |
| Tsuki collect/self-distill | Builds verified preference/trajectory data from waking logs | Depends on task/verifier quality; raw chat is not enough for useful RL |
| Tsuki dream | Nightly pure-Rust continual RL/OPSD pass; emits a BF16 LoRA overlay | CUDA-only and architecture-specific: Qwen4-35B-A3B or Inkling-2-Mini only |
| SmallTide overlay reload | `POST /v1/overlay/reload`; merges overlay into dense GPU weights live | Requires SmallTide serving path; not a vLLM/SGLang/Strata feature |

Upstream design goals are unusually attractive for this repo:

- **O(1) extra dream VRAM** after the model itself is resident — fixed
  256-token chunks plus fixed-shape low-rank sufficient statistics.
- **Small overlays** — roughly 6-32 MB per night rather than full fine-tunes.
- **No daytime serving slowdown** — training happens overnight and overlays
  hot-swap in about 1.1 s.
- **Canary protection** — activation null-space constraints, KL budgets,
  regression gates, and rollback across nights.
- **No Python runtime in the flagship trainer** — the dream engine is a
  single Rust binary linked to SmallTide's CUDA crates. The always-on waking
  proxy is Python 3.11+, however, so operations are not zero-Python end to end.

Those are architectural properties from `docs/DESIGN.md`; the repo does not
yet provide independent local evidence beyond upstream's report.

## Hardware and platform fit

The platform support is asymmetric:

- **SmallTide serving** supports NVIDIA CUDA and AMD Radeon RDNA 4/HIP on
  Windows/Linux (upstream explicitly lists RX 9070 XT / RX 9060 XT 16 GB
  alongside NVIDIA GPUs).
- **Tsuki's flagship dream/training path is CUDA-only today** because the
  Tsuki crate path-depends on `smalltide-backend-cuda`, not the HIP backend.
- Neither path supports Apple Silicon/Metal; MLX remains this playground's
  Apple Silicon runtime.
- This repo's `scripts/model-learning.sh` therefore requires an NVIDIA CUDA
  host even though SmallTide alone can serve on RDNA 4.

SmallTide and Tsuki support DGX Spark / GB10 explicitly (`sm_121`) and modern
discrete NVIDIA GPUs. Source builds need Rust/cargo plus CUDA `nvcc`; GB10
requires a CUDA toolkit new enough to emit `sm_121` (CUDA 12.9+ in upstream's
guidance). Tsuki must be cloned side-by-side with SmallTide because its Cargo
manifest uses relative `../smalltide/crates/...` paths. Neither project has a
useful versioned tag series for this source-build path, so the runner pins
the inspected upstream commits unless `SMALLTIDE_REF`/`TSUKI_REF` are
overridden.

On a 128 GB GB10 the Qwen4 path is practical:

| Memory/disk item | Approximate footprint |
|------------------|-----------------------|
| Stock `RadixArk/Qwen4-35B-A3B-NVFP4` checkpoint download | ~46.9 GB |
| Packed routed-expert slab (`experts_nvfp4.stide`) | ~16.9 GB additional disk |
| Qwen4 dream-time model residency reported by Tsuki | up to ~21.6 GiB VRAM |
| Dream auxiliary buffers | ~242-386 MiB, flat with corpus size |
| Default 2M-token KV pool setting in SmallTide Qwen4 env | ~20.3 GiB VRAM before live weights/activations |
| BF16 Unbound/abliterated checkpoint equivalent | ~106-114 GB model files plus the packed slab |

The last row matters: BF16 checkpoints are technically loadable and can be
packed to NVFP4, but they impose very large disk usage because the original
safetensors still contain the dense weights and PLE tables. Prefer a
prequantized NVFP4 checkpoint unless there is a specific reason to start
from BF16.

## Category-by-category replacement analysis

Current category defaults come from the runtime-selection guide and the
model scripts.

| Category | Current default | Can SmallTide/Qwen4+Tsuki replace it? | Assessment |
|----------|-----------------|----------------------------------------|------------|
| `chat` | Qwen3-Next-80B-A3B-Instruct-AWQ via SGLang, port 8000 | **Not yet; challenger only** | Qwen4 is 35B/3B-active rather than 80B-class. It may win on speed/context/tool adaptation but should not displace the general-quality chat default without local A/B tests. |
| `code` | Qwen3-Coder-Next-AWQ, port 8001 | **Promising challenger** | Strong fit for Tsuki because coding-agent logs provide concrete verifier signals. Still, Qwen3-Coder-Next is a coding specialist; run repository-level coding benchmarks before replacement. |
| `reason` | Qwen3.5-35B-A3B Claude-Opus distilled GPTQ via vLLM, port 8002 | **Strongest replacement candidate** | Same broad size class; upstream claims very high GPQA/AIME and overnight RL directly targets reasoning. Validate against local reasoning tasks and check refusal/behavior regressions. |
| `general` | Qwen3-Next-80B-A3B-Thinking, port 8003 | **No immediate replacement** | The 80B Thinking endpoint exists for difficult general reasoning. Qwen4's thinking mode may be competitive, but replacement should require clear local wins. |
| `lite` | Qwen3-4B, port 8004 | **No** | Qwen4 has only ~3B active parameters but carries 35B weights, a large KV pool, and tens of GB of disk. It is not a lightweight co-resident companion. |
| `flash` | Qwen3.8-Flash-Next NVFP4 via Strata, port 8007 | **Performance challenger, not automatic replacement** | Upstream SmallTide numbers exceed the local Strata 45.5-48.5 tok/s measurements, but workload and quality differ. Qwen3.8-Flash is a frontier-flash model; Qwen4 may be faster per token yet not better per answer. |
| `abliterated` | Huihui-Qwen3.8-27B-abliterated via Strata, port 8008 | **Yes, strong experimental candidate** | SmallTide's preferred Qwen4 path already uses Unbound, and exact-layout NVFP4 abliterated derivatives exist. Keep endpoint separation if the purpose is controlled safety research. |
| TTS/STT | NeMo/speech scripts | **No effect** | Tsuki is text/agent continual learning, not speech. |

### Consolidation possibility

SmallTide/Qwen4 could theoretically collapse `chat`, `code`, `reason`, and
`general` into one adaptive endpoint because one server can expose multiple
lanes and the same model supports instruct/think/vision/tool use. That is
operationally attractive: fewer endpoints, fewer resident weights, and a
single corpus of traces for continual learning.

Do **not** consolidate by default yet. The repo's current category split is
intentionally heterogeneous: specialist checkpoints fail differently, and
independent endpoints avoid correlated blind spots. A single adaptive model
can personalize quickly, but it can also personalize in the wrong direction
if the verifier/reward data are narrow. Use consolidation only after the
challenger wins repeated A/B tests across actual workloads.

## Can a different base model be used?

### Short answer

**Yes, but only within the supported architecture and file layout.** Tsuki's
pure-Rust Qwen4 trainer does not care about the Hugging Face repository name;
it detects Qwen4 architecturally from `config.json` and then loads the dense
target matrices. Therefore an exact-layout Qwen4-35B-A3B fine-tune or
abliterated derivative can be used. Arbitrary models — including the repo's
Qwen3/Qwen3.5/Qwen3.8 favorites — cannot use the flagship trainer.

### What counts as compatible

A substitute checkpoint must preserve:

1. the Qwen4-35B-A3B architecture and dimensions;
2. `config.json` architecture/model-type fields recognized as Qwen4;
3. tokenizer/config/generation config files;
4. the dense weight tensor names and shapes;
5. either:
   - official BF16 3D expert tensors (`model.language_model.layers.N.mlp.experts.gate_up_proj`, etc.), which SmallTide can pack to NVFP4/FP8; or
   - prequantized NVFP4 per-expert tensors with the expected `weight`, `weight_scale`, and `weight_scale_2` names and shapes;
6. PLE n-gram tables if the checkpoint relies on Qwen4's full architecture rather than a modified derivative.

A GGUF abliterated checkpoint is **not** a SmallTide/Tsuki base. SmallTide's
native path is safetensors plus `.stide` expert slabs, not llama.cpp/GGUF.

### Practical candidate ranking

| Candidate | Fit | Notes |
|-----------|-----|-------|
| `nokeepai/Qwen4-35B-A3B-Unbound-NVFP4` | **Upstream default** | SmallTide's current downloader default; release-tested Unbound NVFP4 path. |
| `raspy135/Qwen4-35B-A3B-Unbound-NVFP4` | **Fallback (previous default)** | Same Unbound/NVFP4 family published by the SmallTide/Tsuki author. Since the runner already executes that author's code, using this checkpoint avoids adding another unrelated supply-chain trust dependency. Unbound is a fine-tune of Qwen4 with refusal rate reported 37% → 0.2%; validate that author-reported claim locally. Kept as `LEARNING_BASE=unbound` and as a commented-out line in `scripts/model-learning.sh`. |
| `RadixArk/Qwen4-35B-A3B-NVFP4` | **Best stock/non-uncensored baseline** | Upstream benchmark baseline for Tsuki. Use this when the goal is maximum reproducibility. |
| `Nu0p/Qwen4-35B-A3B-Abliterated-NVFP4` | **Default for this repo** | Explicit abliterated conversion built on the RadixArk recipe with honesty-protected abliteration and edit-preserving FP4 re-rounding (99.4% of the edit retained), with published held-out StrongREJECT/KL measurements. HF metadata verifies the exact required 11-shard layout, correct `qwen4_moe` architecture fields, and no extra/missing files. Nu0p is an abliteration specialist whose Qwen4 GGUF conversion has ~19k downloads; the NVFP4 build itself is newer and less downloaded, so validate runtime startup on the GB10 before relying on it. |
| `w3joe/Qwen4-35B-A3B-abliterated-NVFP4` | Viable but less complete-looking | Tested by its author on GB10 and close to stock MMLU, but its card describes editing attention-projection tensors and reusing stock expert weights. It may not represent the same full expert abliteration. |
| `yeh-cycraft/Qwen4-35B-A3B-abliterated-NVFP4` | Validate carefully | Card indicates more tensor types were quantized; schema may diverge from RadixArk. SmallTide is strict about NVFP4 expert tensor names/sizes. |
| `satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated` | **Incompatible with the automatic layout** | Most-downloaded candidate (~3k) with a rigorous card, but HF metadata confirms a different shard layout (3 shards plus a separate `model-fp8-mtp-ple.safetensors` FP8 PLE/MTP shard) instead of the required RadixArk 11-shard layout. The runner's automatic downloader cannot consume it; a manually provisioned conversion would be needed, and SmallTide's PLE expectations would need validation. |
| BF16 `orcarouter/Qwen4-35B-A3B-abliterated`, `mrfakename/Qwen4-35B-A3B-abliterated`, `lavendercomputing/Qwen4-35B-A3B-abliterated`, `Quat3rnion/Qwen4-35B-A3B-BF16-abliterated` | Technically promising, expensive | SmallTide can auto-pack official-layout BF16 experts to NVFP4, but disk cost is high and first-pack time/SSD wear are nontrivial. The first three cards report large refusal reductions with small benign-KL/perplexity deltas, but those are author-reported and should be locally validated. |
| Current favorites (Qwen3-Next, Qwen3-Coder-Next, Qwen3.5, Qwen3.8, Huihui 27B) | **Unsupported by native Tsuki** | Different architecture/config; cannot be trained or served by the Qwen4 native path. |

### Important abliterated-base caveat: regenerate canaries

Do not blindly reuse `canaries/broad50_base_eval.json` with a substituted
base. That file is a baseline captured from the stock/base model. Tsuki uses
base canary references for KL/forgetting protection. With Unbound or an
abliterated checkpoint, the baseline behavior is intentionally different, so
the stock references can measure the wrong thing and either over-constrain or
misclassify regressions.

For any non-stock base:

1. start SmallTide on the candidate checkpoint **without overlays**;
2. run `tsuki collect` over `canaries/broad50_prompts.jsonl` against that
   exact base;
3. convert the output with `canaries/make_base_eval.py`;
4. pass the result explicitly with `--base-eval <new-json>` for `tsuki sleep`
   / `tsuki dream`.

Also treat the first few nights as calibration runs: inspect promotion gates,
canary KL, refusal behavior, and manual quality samples before letting it
become a default endpoint.

### Legacy `hf_peft` path is not the same product

Tsuki has a generic `hf_peft`/Python trainer path exemplified with
`Qwen/Qwen2.5-Coder-7B-Instruct` in `configs/generic_peft.toml`. In principle
that path can attach to arbitrary Hugging Face PEFT-supported models and
serve through vLLM/SGLang/llama-server/Ollama. It is **not** the flagship
pure-Rust method: it gives up the O(1)-VRAM native training pipeline and the
tight SmallTide overlay integration. Do not use it as evidence that the
repo's 35B-80B favorites can benefit from the main Tsuki design.

## Operational integration notes for this repo

`scripts/model-learning.sh` is now the experiment runner. It is deliberately
**not** a normal `runner-lib.sh` runtime because the unit of deployment is a
cooperating pair of native processes:

1. `tsuki serve` on `127.0.0.1:8011` — the SmallTide Qwen4 server with
   Tsuki's in-process dream host enabled, so a dream can share the live
   engine/expert pool instead of loading a second copy of the model;
2. `python -m tsuki proxy` on `127.0.0.1:8012` — the OpenAI-compatible
   client endpoint that records waking logs and starts the nightly dream when
   idle.

Common actions:

```bash
./scripts/model-learning.sh start      # bootstrap/download/build if needed, then serve
./scripts/model-learning.sh smoke      # fixed chat smoke test through the proxy
./scripts/model-learning.sh dream      # run one learning cycle in the foreground
./scripts/model-learning.sh rollback   # restore the previous overlay
./scripts/model-learning.sh stop
```

The runner pins the inspected SmallTide/Tsuki commits, clones them
side-by-side under `~/.cache/tsuki-smalltide` by default, builds with the
host's detected `sm_*`, downloads the chosen 11-shard NVFP4 checkpoint, and
generates SmallTide/Tsuki env files. `HOST_PORT`/`LEARNING_PROXY_PORT` controls
the client-facing proxy port; `LEARNING_SERVER_PORT` controls the internal
server port.

The default base is `Nu0p/Qwen4-35B-A3B-Abliterated-NVFP4` rather than the
current Huihui Qwen3.8 abliterated checkpoint (which is architecturally
incompatible). It is the most reputable exact-layout abliterated candidate:
honesty-protected abliteration, edit-preserving FP4 re-rounding, published
held-out refusal/KL measurements, and verified RadixArk 11-shard layout. The
previous default, `raspy135/Qwen4-35B-A3B-Unbound-NVFP4` — published by the
same upstream author whose SmallTide and Tsuki code is already being executed
— remains available as a fallback via `LEARNING_BASE=unbound` or the
commented-out line in `scripts/model-learning.sh`. Use `LEARNING_BASE=stock`
for the aligned RadixArk checkpoint or `LEARNING_MODEL_REPO=org/repo`
for another exact-layout NVFP4 candidate. The automatic downloader expects
the 11-shard NVFP4 layout; use a manually provisioned directory plus
`LEARNING_SKIP_DOWNLOAD=1` for BF16 experiments.

For non-stock bases the runner automatically creates a fresh broad50 canary
baseline on first start (unless `LEARNING_AUTO_CANARIES=0`). It temporarily
clears the overlay while collecting base outputs and then restores it. This
is important because stock canary references measure the wrong behavior for
an Unbound/abliterated base. The runner also records the initialized base and
refuses to reuse overlays, skills, replay state, or canaries after switching
to another base; use a separate `LEARNING_HOME` per base (optionally sharing
`LEARNING_MODEL_DIR`) when comparing checkpoints.

Additional cautions:

- **Privacy:** the waking proxy intentionally stores conversations and tool
  outputs under Tsuki's `data/waking_logs`. `#nolearn` is a distillation /
  training opt-out marker, not a log-suppression marker: the proxy can still
  write that traffic to the waking log. Do not route secret-bearing traffic
  through it until redaction, retention, user filtering, and opt-out
  ergonomics are validated. The runner installs a conservative default
  token/private-key redaction regex, but that is not a complete
  secret-management policy.
- **Exposure:** the proxy has no authentication of its own. The runner binds
  both services to loopback by default. If remote access is needed, bind a
  tailnet-only interface explicitly and protect it at the network layer.
- **Port conflicts:** Tsuki's upstream defaults/examples often use 8000/8001
  and `0.0.0.0`, which collide with this repo's chat/code ports and are too
  broad for a logging proxy. The runner's 8011/8012 loopback split is
  intentional.
- **Scheduling:** no cron/systemd job is installed. The always-on proxy starts
  `tsuki sleep` after `LEARNING_DREAM_AT` (default 02:30) once traffic has
  been idle for `LEARNING_IDLE_MINS` (default 20). Set `LEARNING_DREAM_AT=off`
  to disable automatic dreams.
- **Overlays are not harmless:** continual learning can amplify repetitive
  local behavior. Keep per-night overlays and rollback points; do not prune
  them until a stable weekly baseline is established.
- **Memory co-location:** Qwen4 serving plus a multi-hundred-thousand or
  million-token KV pool plus dream residency can coexist on an otherwise
  empty 128 GB GB10, but not alongside the current multi-model full roster.
  Trial it as a replacement challenger, not as “one more always-on model.”
- **Benchmarks are upstream claims:** validate locally with
  `./scripts/model-learning.sh smoke`,
  `./scripts/test-query-local.sh -h 127.0.0.1 -p 8012 ...`, and task-specific
  coding/reasoning prompts before changing any default.

## Recommended experiment plan

1. **Install on the GB10** with `./scripts/model-learning.sh start`. The
   first run can take a long time because it clones/builds two Rust projects,
   downloads about 47 GB of weights, packs experts, and generates a custom
   canary baseline for the default abliterated base.
2. **Validate the default Nu0p abliterated path first.** If startup or quality
   problems appear, fall back to `LEARNING_BASE=unbound` (in a separate
   `LEARNING_HOME`) to isolate serving/trainer issues from model substitution
   issues while staying close to the desired uncensored behavior.
3. **Benchmark raw serving quality/throughput** against:
   - `model-reason.sh` for math/reasoning;
   - `model-code.sh` for repo-edit and tool-use tasks;
   - `model-flash.sh` for decode latency/throughput;
   - `model-abliterated.sh` for uncensored behavior, within the repo's
     controlled safety-research framing.
4. **Run at least three Tsuki nights** on real but non-secret tool-use logs;
   compare before/after quality and inspect promotion/rollback logs.
5. Optionally compare against the `unbound` or `stock` bases in a separate
   `LEARNING_HOME` (optionally sharing the downloaded checkpoint through
   `LEARNING_MODEL_DIR`); the runner generates a fresh base-canary file for
   each base.
6. If it wins, consider promoting `scripts/model-learning.sh` from an
   experimental side-by-side runner to a category default; do not overwrite
   an existing category until a second week of stable operation.

## Bottom line

Tsuki+SmallTide is complementary to this repo rather than a drop-in runtime
replacement. Its unique value is not merely serving Qwen4 quickly — it is
turning real daytime tool use into small, rollbackable overnight behavior
deltas. That makes it a strong experimental successor candidate for the
**reason** and **abliterated** endpoints, a serious **code** and **flash**
challenger, and a poor fit for **lite**. A different base model is possible
only inside the Qwen4-35B-A3B architectural envelope; exact-layout NVFP4
abliterated derivatives are plausible, with regenerated canaries and careful
startup validation required.

## Sources

- Tsuki repository and README: <https://github.com/raspy135/tsuki>
- Tsuki design document: <https://github.com/raspy135/tsuki/blob/main/docs/DESIGN.md>
- SmallTide repository: <https://github.com/raspy135/smalltide>
- SmallTide v0.9.6 release notes: <https://github.com/raspy135/SmallTide/releases/tag/v0.9.6>
- Stock NVFP4 checkpoint: <https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4>
- Unbound base/NVFP4 derivative: <https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound>, <https://huggingface.co/raspy135/Qwen4-35B-A3B-Unbound-NVFP4>
- Abliterated NVFP4 candidates: <https://huggingface.co/Nu0p/Qwen4-35B-A3B-Abliterated-NVFP4>, <https://huggingface.co/w3joe/Qwen4-35B-A3B-abliterated-NVFP4>, <https://huggingface.co/yeh-cycraft/Qwen4-35B-A3B-abliterated-NVFP4>, <https://huggingface.co/satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated>
- BF16 abliterated candidates: <https://huggingface.co/orcarouter/Qwen4-35B-A3B-abliterated>, <https://huggingface.co/mrfakename/Qwen4-35B-A3B-abliterated>, <https://huggingface.co/lavendercomputing/Qwen4-35B-A3B-abliterated>, <https://huggingface.co/Quat3rnion/Qwen4-35B-A3B-BF16-abliterated>
