#!/usr/bin/env bash
# nvidia-smi compatibility shim for unified-memory NVIDIA systems.
#
# GB10/GB20 unified-memory GPUs report memory.total as [N/A] because they do
# not have dedicated VRAM. SGLang versions through at least 1.0 still probe
# capacity with:
#   nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits
# and warn before falling back to torch.cuda.mem_get_info(). For the memory-
# capacity query only, this shim substitutes the host unified-memory size from
# /proc/meminfo. Every other nvidia-smi invocation is passed through unchanged.

set -u

real_nvidia_smi=""
for candidate in \
  /usr/bin/nvidia-smi \
  /bin/nvidia-smi \
  /usr/local/nvidia/bin/nvidia-smi \
  /usr/local/cuda/bin/nvidia-smi \
  /opt/bin/nvidia-smi \
  /var/lib/nvidia/bin/nvidia-smi; do
  if [ -x "$candidate" ] && [ "$candidate" != "$0" ]; then
    real_nvidia_smi="$candidate"
    break
  fi
done

if [ -z "$real_nvidia_smi" ]; then
  echo "nvidia-smi shim: real nvidia-smi not found" >&2
  exit 127
fi

is_memory_total_query=0
nounits=0
for arg in "$@"; do
  case "$arg" in
    --query-gpu=memory.total)
      is_memory_total_query=1
      ;;
    --format=*nounits*)
      nounits=1
      ;;
  esac
done

if [ "$is_memory_total_query" -eq 0 ]; then
  exec "$real_nvidia_smi" "$@"
fi

output="$("$real_nvidia_smi" "$@" 2>/dev/null)"
status=$?
if [ "$status" -ne 0 ]; then
  # Re-run without captured stderr so callers see the real failure unchanged.
  exec "$real_nvidia_smi" "$@"
fi

# Pass through normal dedicated-VRAM results unchanged.
if printf '%s\n' "$output" | grep -Eq '^[[:space:]]*[0-9]+([.][0-9]+)?[[:space:]]*$'; then
  printf '%s\n' "$output"
  exit 0
fi

# Substitute only the known unsupported-memory markers. Unexpected output is
# passed through rather than silently reinterpreted.
unsupported_lines=0
nonempty_lines=0
while IFS= read -r line; do
  [ -z "$line" ] && continue
  nonempty_lines=$((nonempty_lines + 1))
  case "$line" in
    *"[N/A]"*|*"N/A"*|*"Not Supported"*)
      unsupported_lines=$((unsupported_lines + 1))
      ;;
  esac
done <<< "$output"

if [ "$nonempty_lines" -eq 0 ] || [ "$unsupported_lines" -ne "$nonempty_lines" ]; then
  printf '%s\n' "$output"
  exit 0
fi

# memory.total can also be unsupported for partitioned/MIG GPUs. Substitute
# host memory only when every queried GPU is a known unified-memory GB10/GB20;
# in other cases the caller's fallback is the safer behavior.
gpu_names="$("$real_nvidia_smi" --query-gpu=name --format=csv,noheader 2>/dev/null)"
name_lines=0
unified_lines=0
while IFS= read -r line; do
  [ -z "$line" ] && continue
  name_lines=$((name_lines + 1))
  case "$line" in
    *GB10*|*GB20*)
      unified_lines=$((unified_lines + 1))
      ;;
  esac
done <<< "$gpu_names"

if [ "$name_lines" -ne "$nonempty_lines" ] || [ "$unified_lines" -ne "$nonempty_lines" ]; then
  printf '%s\n' "$output"
  exit 0
fi

mem_kb="$(awk '/^MemTotal:/ {print $2; exit}' /proc/meminfo 2>/dev/null)"
case "$mem_kb" in
  ''|*[!0-9]*)
    printf '%s\n' "$output"
    exit 0
    ;;
esac

mem_mib=$((mem_kb / 1024))
while IFS= read -r line; do
  [ -z "$line" ] && continue
  if [ "$nounits" -eq 1 ]; then
    printf '%s\n' "$mem_mib"
  else
    printf '%s MiB\n' "$mem_mib"
  fi
done <<< "$output"
