# Speculative Decoding and Prefix Caching

> Engine-specific operating guidance for the pinned SGLang and vLLM images.
> Model scripts choose *whether* a capability applies; `libexec/runner-lib.sh`
> translates that choice into engine syntax.

## Operator summary

| Knob | Default | Meaning |
|------|---------|---------|
| `PREFIX_CACHING` | `auto` | Use the engine/model default. `1` force-enables where the engine exposes a flag; `0` explicitly disables. |
| `SPECULATIVE_PROFILE` | unset/off | Named speculative-decoding capability profile. Set `off` to suppress a script default. |

Prefix caching and speculative decoding solve different problems:

- **Prefix caching** reuses already-computed prompt prefixes. Enable it for
  agents, chat, shared system prompts, repeated repository/document context,
  and batch jobs with overlapping prompts.
- **Speculative decoding** spends extra draft/verification compute to reduce
  latency. Enable it only when the exact checkpoint has a compatible draft
  head (or a deliberately selected external drafter), the workload is
  latency-sensitive, concurrency is low-to-moderate, and memory headroom is
  available. Measure acceptance and end-to-end throughput before keeping it.

Do not enable speculative decoding merely because the base architecture
supports MTP. Finetunes and quantizations can drop `mtp.*` tensors, and some
quantized MoE drafter loaders are still immature. At high concurrency the
extra verification work can reduce aggregate throughput even when it improves
single-stream latency.

## vLLM (`nvcr.io/nvidia/vllm:26.12-py3`, vLLM 0.35)

### Prefix caching

- `PREFIX_CACHING=auto` (default) passes no flag. vLLM then uses its
  model-specific support decision.
- vLLM 0.35 enables automatic prefix caching by default for ordinary
  attention models and generative hybrid Mamba/GDN models such as Qwen3-Next
  and Qwen3.5.
- `PREFIX_CACHING=1` adds `--enable-prefix-caching`, making that supported
  default explicit.
- `PREFIX_CACHING=0` adds `--no-enable-prefix-caching` (the negative spelling
  used by vLLM's boolean CLI arguments).
- An explicit `--enable-prefix-caching` or `--no-enable-prefix-caching` passed
  by a model script or one-off launch wins over the environment translation.

### Speculative decoding

Supported profile translations:

| Profile | Generated vLLM configuration | Use |
|---------|------------------------------|-----|
| `qwen3-next-mtp` | `{"method":"mtp","num_speculative_tokens":2}` | Qwen3-Next checkpoints that retain embedded `mtp.*` weights |
| `qwen3-5-mtp` | `{"method":"mtp","num_speculative_tokens":2}` | Qwen3.5/Qwen3.8-family checkpoints that retain embedded `mtp.*` weights |
| `qwen3-coder-next-dflash` | `{"method":"dflash","model":"z-lab/Qwen3-Coder-Next-DFlash","num_speculative_tokens":15}` | Opt-in external DFlash experiment for Qwen3-Coder-Next |
| `qwen3-6-dflash` | `{"method":"dflash","model":"z-lab/Qwen3.6-27B-DFlash","num_speculative_tokens":15}` | Opt-in external DFlash experiment for Qwen3.6 dense targets |

`SPECULATIVE_NUM_TOKENS` changes the vLLM token count. It defaults to `2`
for MTP and `15` for DFlash because the current DFlash checkpoints are trained
with `block_size=16` and vLLM's fill-in layout uses one fewer speculative token
than the trained block size. An explicit `--speculative-config` in the launch
arguments wins over profile translation. vLLM DFlash requires BF16/auto KV
cache; do not combine it with FP8/TurboQuant KV-cache quantization.

## SGLang (`lmsysorg/sglang:v1.0.1`)

### Prefix caching

- RadixAttention prefix reuse is enabled unless `--disable-radix-cache` is
  passed. `PREFIX_CACHING=auto` and `PREFIX_CACHING=1` therefore add no flag.
- `PREFIX_CACHING=0` adds `--disable-radix-cache`.
- For hybrid Mamba/GDN models, SGLang v1.0.1 resolves the Mamba radix-cache
  strategy automatically. With the normal overlap scheduler and Triton base
  linear-attention backend it selects `extra_buffer`; otherwise it can select
  `no_buffer` and disable overlap scheduling.
- The default `--mamba-track-interval 256` satisfies the speculative decoding
  constraint that the interval must be at least the draft-token count and
  page-aligned for the profiles below.
- Do not combine `--enable-linear-replayssm` with the `extra_buffer` radix
  cache strategy. ReplaySSM requires the `no_buffer` path in this engine
  generation; `--enable-linear-replayssm-spec` is a separate speculative-verify
  control and is not enabled by these profiles.

### Speculative decoding

Supported profile translations:

| Profile | Generated SGLang arguments | Use |
|---------|----------------------------|-----|
| `qwen3-next-mtp` | `--speculative-algorithm NEXTN --speculative-draft-model-path <target> --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4` | Qwen3-Next checkpoints that retain embedded `mtp.*` weights |
| `qwen3-5-mtp` | same shape, with `EAGLE` as the algorithm spelling | Qwen3.5/Qwen3.8-family checkpoints that retain embedded `mtp.*` weights |
| `qwen3-coder-next-dflash` | `--speculative-algorithm DFLASH --speculative-draft-model-path z-lab/Qwen3-Coder-Next-DFlash --speculative-num-draft-tokens 16` | Opt-in external DFlash experiment for Qwen3-Coder-Next |
| `qwen3-6-dflash` | `--speculative-algorithm DFLASH --speculative-draft-model-path z-lab/Qwen3.6-27B-DFlash --speculative-num-draft-tokens 16` | Opt-in external DFlash experiment for Qwen3.6 dense targets |

`NEXTN` is an SGLang alias that resolves to the EAGLE implementation. For
embedded MTP profiles the target checkpoint itself is passed as the draft path:
the MTP weights are bundled in that checkpoint, but naming the path explicitly
keeps the launch independent of version-specific auto-inference behavior.

Tunables:

- `SPECULATIVE_NUM_STEPS` (default `3`)
- `SPECULATIVE_EAGLE_TOPK` (default `1`)
- `SPECULATIVE_NUM_DRAFT_TOKENS` (default `4` for MTP, `16` for DFlash)
- `SPECULATIVE_DRAFT_MODEL` (DFlash draft checkpoint override)

An explicit `--speculative-algorithm`/`--speculative-algo` in the launch
arguments wins over profile translation.

## Current model-script decisions

| Script | Decision | Reason |
|--------|----------|--------|
| `model-chat.sh` | `qwen3-next-mtp` enabled for the exact default checkpoint | `cyankiwi/Qwen3-Next-80B-A3B-Instruct-AWQ-4bit` retains quantized MTP tensors |
| `model-general.sh` | `qwen3-next-mtp` enabled for the exact default checkpoint | `cyankiwi/Qwen3-Next-80B-A3B-Thinking-AWQ-4bit` retains quantized MTP tensors |
| `model-abliterated.sh` | `qwen3-5-mtp` enabled for the exact default checkpoint | `huihui-ai/Huihui-Qwen3.8-27B-abliterated` retains unquantized MTP tensors |
| `model-code.sh` | off by default | the exact AWQ checkpoint has no `mtp.*` tensors; DFlash is external and opt-in |
| `model-reason.sh` | off by default | the GPTQ checkpoint has MTP tensors, but quantized Qwen3.5 MoE drafter loading was untrustworthy in vLLM 0.19 and remains unvalidated on vLLM 0.35 |
| `model-qwen3.6-27b-dflash.sh` | `qwen3-6-dflash` on SGLang or vLLM | explicit experimental external-drafter endpoint |

Use `SPECULATIVE_PROFILE=off` for controlled baselines, maximum-concurrency
throughput runs, or when comparing engines. Re-enable only after measuring
acceptance rate, memory use, and end-to-end throughput on the exact checkpoint.
