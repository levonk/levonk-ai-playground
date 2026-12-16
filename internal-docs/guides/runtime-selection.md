# Runtime Selection: Scenario → Runner Matrix

> Which inference engine for which scenario, across every platform this repo
> targets. Extends the tiered model in
> [ADR-202608021744](../adr/2026/08/adr-202608021744-sglang-glom-runtime-mapping.md)
> and its [FreeToken amendment](../adr/2026/08/adr-20260826-freetoken-runtime-amendment.md)
> with the GGUF-native engines (Strata, Basalt). Evaluated 2026-11-24 —
> revised for the SGLang 1.0 announcement landscape (see the
> [SGLang 1.0 section](#sglang-10-landscape-shift) and
> [note-sglang-1-landscape.md](../../note-sglang-1-landscape.md)) and for
> the experimental SmallTide/Tsuki continual-learning evaluation
> (2026-12-15).

## The runners

| Runner | Executes as | API | Strongest at |
|--------|------------|-----|--------------|
| **SGLang** (`lmsysorg/sglang:v0.5.23-cu130`) | Docker | OpenAI (+ image/video) | In-VRAM dense models on NVIDIA; AWQ `awq_merlin` kernels; Paged Experts for MoE > VRAM; bundled SGLang Diffusion |
| **vLLM** (`nvcr.io/nvidia/vllm:26.04-py3`) | Docker | OpenAI | GPTQ/compressed-tensors quants, multi-GPU PP, broadest model support |
| **FreeToken** (`ft`) | native Python | OpenAI + Anthropic | MoE models — semantic KV caching for agent loops, bandwidth-adaptive CPU/GPU expert split |
| **Strata** (`strata`) | native CLI | OpenAI + Anthropic | GGUF-pack MoE on consumer/unified-memory GPUs; **only engine with a tuned linux-aarch64 DGX Spark build** |
| **Basalt** (`basalt`) | native CLI / Docker | OpenAI + Anthropic | Blackwell-tuned Strata fork — **x86-64 + sm_120 only; cannot run on DGX Spark** |
| **MLX** (`vllm-mlx`) | native Python | OpenAI + Anthropic | Apple Silicon via Metal; unified memory, no conversion for mlx-community repos |
| **NeMo-Speech.cpp** (`nvcr.io/nvidia/nemo-speech.cpp:26.10`) | Docker | OpenAI-compatible WAV transcription + custom realtime WS + diarization | Cache-aware streaming ASR and Nemotron 3/Sortformer speaker diarization on NVIDIA |
| **SmallTide + Tsuki** | native Rust CLI + Python proxy | OpenAI-compatible | Qwen4-35B-A3B NVFP4 serving plus overnight continual-RL LoRA overlays; experimental and architecture-specific. SmallTide serving supports CUDA or AMD RDNA 4/HIP, but Tsuki native dreaming is CUDA-only |
| **ACE-Step 1.5** | native Python (uv-managed pinned source) | custom asynchronous task REST API | Text-to-music/music editing with diffusion-transformer DiT models plus an optional 5Hz LM planner; supports Linux aarch64 CUDA and Apple Silicon MLX |

## Scenario → runner

| Scenario | Runner | Runner-lib | Why |
|----------|--------|-----------|-----|
| GB10: in-VRAM dense model (AWQ-4bit) | **SGLang** | `RUNTIME=sglang` | `awq_merlin` kernels are the fastest dense-AWQ path on Blackwell |
| GB10: in-VRAM MoE, agentic workload | **FreeToken** | `RUNTIME=freetoken` | Semantic anchor checkpoints reuse KV across agent edits; `fused` backend when experts fit |
| GB10: Qwen3.8-Flash-Next-class GGUF MoE | **Strata** | `RUNTIME=strata` | sm_121 perf table, `--mmap-experts` maps all experts into the unified pool once. Upstream-measured ~43-46 tok/s decode vs ~19-24 estimated for generic runtimes |
| GB10: GPTQ / compressed-tensors / multi-GPU PP | **vLLM** | `RUNTIME=vllm` | FreeToken has no GPTQ support; vLLM is the mature fallback for these formats |
| GB10: frontier MoE exceeding VRAM (753B GLM-5.2 etc.) | **FreeToken** — SGLang Paged Experts is a new contender | `RUNTIME=freetoken` | `hybrid`/`offload` backends split experts across GPU + host RAM by calibrated bandwidth. SGLang's opt-in Paged Experts (~30x vs CPU offload) now covers the same slot — validate on GB10 before switching |
| x86 Blackwell desktop (RTX 50xx, sm_120) | **Basalt** — or Strata | n/a | Basalt's sm_120-tuned engine + `.basalt` packs; Strata also runs there. **Not reachable via runner-lib yet** — the scripts in this repo are GB10-tuned only |
| Apple Silicon Mac | **MLX** | `RUNTIME=mlx` | Metal-native, pre-converted mlx-community repos; Strata also has a macOS engine but MLX is the repo default |
| AMD/Intel GPU (Vulkan) | **vLLM** (Vulkan backend) or llama.cpp | `RUNTIME=vllm` | No CUDA; GGUF via vLLM's Vulkan path or llama.cpp directly |
| CPU-only | **vLLM** / llama.cpp | `RUNTIME=vllm` | Slow but functional |
| GB10: realtime English STT or stronger speaker diarization | **NeMo-Speech.cpp** | `scripts/model-stt-nemo.sh` | Experimental companion to Whisper: cache-aware streaming English ASR plus Nemotron 3 Diarization; WAV-only multipart subset |
| GB10: adaptive/personalized Qwen4 endpoint that learns from approved tool-use logs | **SmallTide + Tsuki** | `scripts/model-learning.sh` (special two-process native runner; not `runner-lib`) | Experimental side-by-side challenger for `reason`, `code`, `flash`, and the dedicated abliterated endpoint. Uses Qwen4-35B-A3B-compatible safetensors only. The runner keeps SmallTide on internal 8011 and exposes the learning proxy on 8012. See [note-tsuki-smalltide-continual-rl.md](../../note-tsuki-smalltide-continual-rl.md) |
| GB10 or Apple Silicon: text-to-music generation/editing | **ACE-Step 1.5** | `scripts/model-music.sh` (special native pinned-source runner; not `runner-lib`) | Music generation is a task-based asynchronous API, not chat or OpenAI audio. Uses port 8013 because upstream's default 8001 collides with `model-code.sh`; the prebuilt upstream image is linux/amd64-only, so the runner uses the same locked uv environment natively |

## SGLang 1.0 landscape shift

SGLang announced v1.0 at SGLang Summit (release tracker
[sgl-project/sglang#50045](https://github.com/sgl-project/sglang/issues/50045),
opened 2026-11-12). **v1.0.0 is not yet tagged** — latest stable is v0.5.23
(2026-11-02), now pinned in `libexec/runner-lib.sh`. 1.0 is a stability release: it
hardens 0.5.x features, freezes a 1.x compatibility policy, and rejects
unsupported configs with named errors instead of silently adjusting them.

What changes for the tiered model:

- **Paged Experts** (v0.5.23, opt-in) runs MoE larger than VRAM on a single
  consumer GPU — up to ~30x faster than CPU offload. This contests
  FreeToken's frontier-MoE slot. FreeToken still owns the agentic-KV niche
  (semantic anchor checkpoints for mid-session context edits). **Action:**
  validate Paged Experts on the GB10 before amending the ADR.
- **SGLang Diffusion** ships in the same package and CLI — native pipelines
  for image/video/3D/world/action models, OpenAI-compatible image+video
  API, Python SDK, and a ComfyUI plugin. Long-term this can replace the
  standalone ComfyUI stack in `comfyui/` for plain generation; the LoRA
  training + finishing pipeline there has no SGLang equivalent yet.
- **Unified memory + HiCache L3** covers hybrid-model state and long agent
  histories beyond GPU memory — partial overlap with FreeToken's pitch.
- **sgl-router** (Rust) retires `sgl-model-gateway`; the Docker images ship
  sgl-router. The scripts here launch a single server with `sglang serve` and
  are unaffected.
- **Removed/changed surface for the 1.x upgrade:** deprecated flags
  (`--disable-cuda-graph`, `--enable-dp-attention`, other 0.5.x
  deprecations) hard-fail at startup naming their replacement — none are
  used in this repo. Admin routes (weight updates, cache, LoRA, profiling)
  need `--admin-api-key`; media URLs resolving to private addresses get a
  400 unless `--allow-private-media-hosts` (relevant only if diffusion
  requests reference tailnet media).

What does NOT change: no GGUF (Strata keeps its slot), no Apple
Silicon/Metal (MLX keeps its slot), no GPTQ maturity advantage (vLLM keeps
its slot), no aarch64 GGUF tuning (Strata's sm_121 build is still the
measured-fastest GGUF path on GB10).

## Basalt: evaluated, not adopted (for GB10)

Basalt ([jesdga95/basalt](https://github.com/jesdga95/basalt)) is a Strata fork
optimized for NVIDIA Blackwell — the obvious candidate for the GB10 on paper.
In practice it **cannot run on the DGX Spark**:

- Builds for **Linux/Windows x86-64 with AVX2 only** — the Spark's Grace CPU is
  aarch64. No ARM build exists.
- Targets **sm_120** exclusively — the GB10 GPU is **sm_121**.
- Its killer feature (spilling MoE experts from VRAM into x86 system RAM) is
  also redundant on the Spark, where CPU and GPU already share one 128 GB pool —
  Strata's `--mmap-experts` does the same job without a copy.

**When to revisit:** if Basalt ships a linux-aarch64 build or you add an x86
Blackwell host (RTX 50-series desktop, B200 server) to the fleet.

## Strata on the GB10

Upstream `docs/DGX_SPARK_LINUX.md` measured on a real Spark (Ubuntu 24.04,
driver 580.173, CUDA 13.0, Strata 0.2.7.1):

| Pack | Download | Decode tok/s | Prompt tok/s (4K-32K) |
|------|----------|--------------|------------------------|
| Qwen3.8-Flash-Next IQ3_S | 84 GB | 45.5-48.5 | 1,203-1,735 |
| Qwen3.8-Flash-Next NVFP4 | ~70 GB | 40.1-42.8 | 1,156-1,698 |

- Engine package: `linux-aarch64`, needs glibc ≥ 2.39 + driver ≥ 580.65.
- Six sm_121 perf switches auto-enable on GB10 (`STRATA_SM121_PERF=0` disables).
- `--mmap-experts` (auto on Spark): experts read in place from the model file —
  one copy in the unified pool instead of two.
- Not built for ARM upstream: desktop app, HIP/SYCL/CPU engines, Q2_0 and Gyro
  packs (their CPU kernels are x86-only — the engine refuses them at start).


## SmallTide + Tsuki: evaluated as an experimental adaptive endpoint

[SmallTide](https://github.com/raspy135/smalltide) is a native Rust
OpenAI-compatible server with CUDA and AMD RDNA 4/HIP backends;
[Tsuki](https://github.com/raspy135/tsuki) is the companion overnight
continual-learning engine whose flagship trainer is CUDA-only. The pair is attractive on the
GB10 because Qwen4-35B-A3B-NVFP4 fits comfortably in unified memory and
Tsuki can turn approved daytime tool-use traces into small hot-reloadable
LoRA overlays. It is **not** a general replacement for SGLang/vLLM/FreeToken
or for the current category defaults:

- the flagship pure-Rust trainer supports only Qwen4-35B-A3B and
  Inkling-2-Mini architectures;
- arbitrary Qwen3/Qwen3.5/Qwen3.8 checkpoints cannot be substituted;
- exact-layout Qwen4 fine-tunes or abliterated derivatives may be usable,
  but canary baselines must be regenerated for the exact base;
- SmallTide serving supports NVIDIA CUDA and AMD RDNA 4/HIP on Windows/Linux,
  but Tsuki's flagship native dream/training path is CUDA-only today; neither
  addresses Apple Silicon;
- the Tsuki waking proxy is Python (the dream engine itself is Rust), logs
  sensitive traffic, and upstream defaults bind broadly — keep it loopback or
  tailnet-only and opt-in;
- Tsuki source builds need a side-by-side SmallTide checkout, Rust/cargo, and
  CUDA `nvcc` (GB10 is `sm_121`, requiring a sufficiently new CUDA toolkit).

Use `scripts/model-learning.sh` first as an experimental challenger for
`reason`, `code`, `flash`, and possibly the dedicated uncensored endpoint. It
launches `tsuki serve` (so dreams share the live serving engine rather than a
second model copy) and the Tsuki proxy on loopback ports 8011/8012. Do not use
it for `lite` —
despite only ~3B active parameters, the full 35B weight footprint and KV
pool make it much heavier than Qwen3-4B. Full analysis:
[note-tsuki-smalltide-continual-rl.md](../../note-tsuki-smalltide-continual-rl.md).

## Abliterated model mapping (llmfit, GB10 profile)

Scored with `llmfit --profile gb10-spark` (128 GB unified, 273 GB/s). Every
existing category has a direct abliterated twin — swap `MODEL=` on the
category script rather than adding per-category abliterated scripts:

| Category | Aligned default | Abliterated twin (NVIDIA-servable) |
|----------|----------------|------------------------------------|
| chat | `cyankiwi/Qwen3-Next-80B-A3B-Instruct-AWQ-4bit` | `coughmedicine/Huihui-Qwen3-Next-80B-A3B-Instruct-abliterated-W4A16` (44.6 GB, vLLM) or `-nvfp4` (48.3 GB) |
| code | `cyankiwi/Qwen3-Coder-Next-AWQ-4bit` | `gsting/Qwen3-Coder-Next-abliterated-FP8`, `sh0ck0r/Huihui-Qwen3-Coder-Next-abliterated-FP8` |
| reason | `codgician/...-Claude-4.6-Opus-Reasoning-Distilled-GPTQ-int4` | `huihui-ai/Huihui-Qwen3.5-35B-A3B-Claude-4.6-Opus-abliterated` (BF16 ~70 GB) |
| general | `cyankiwi/Qwen3-Next-80B-A3B-Thinking-AWQ-4bit` | `amphineko/Huihui-Qwen3-Next-80B-A3B-Thinking-abliterated-AutoRound-W4A16` (41.5 GB) |
| lite | `Qwen/Qwen3-4B-Instruct-AWQ` | `huihui-ai/Huihui-Qwen3-4B-Instruct-2507-abliterated` (BF16 ~8 GB) |
| dedicated | `scripts/model-abliterated.sh` (port 8008) | `huihui-ai/Huihui-Qwen3.8-27B-abliterated` (BF16 ~54 GB, SGLang — co-run headroom); max-quality alt: `Huihui-Qwen3.8-Flash-Next-abliterated-v2-GGUF` swift-IQ3_S (~84 GB, Strata) |

The dedicated `scripts/model-abliterated.sh` exists because abliteration is a variant
of a role — one uncensored endpoint, not a fifth category axis. Aligned and
abliterated 80B-class models cannot co-run anyway (~90+ GB combined weights).

The learning endpoint's default Qwen4 base is the exact-layout abliterated
`Nu0p/Qwen4-35B-A3B-Abliterated-NVFP4` (with the raspy135 Unbound NVFP4
checkpoint kept as a one-line fallback). That makes it a plausible future
replacement for the dedicated endpoint, but it is still experimental and
architecture-specific; see
[note-tsuki-smalltide-continual-rl.md](../../note-tsuki-smalltide-continual-rl.md).
