#!/usr/bin/env bash
# Cloud GPU sandbox quick probe (<2 min): GPU, CUDA/vLLM, disk/persistence, mirror speed.
set -euo pipefail

HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
command -v "$PYTHON_BIN" >/dev/null 2>&1 || PYTHON_BIN="python"

echo "=== [1/4] Host & GPU ==="
echo "Host: $(hostname) | OS: $(uname -srm) | Time: $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
  nvidia-smi | grep -m1 "CUDA Version" || true
  GPU_COUNT=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l | tr -d ' ')
  if [ "$GPU_COUNT" -gt 1 ]; then
    echo "--- GPU Topology ---"
    nvidia-smi topo -m || true
  fi
else
  echo "GPU: none detected (nvidia-smi not found; local no-GPU mode)"
fi

echo ""
echo "=== [2/4] Python / PyTorch / vLLM ==="
"$PYTHON_BIN" - <<'PY'
import importlib.util, sys
print(f"Python: {sys.version.split()[0]}")
for pkg in ("torch", "vllm", "huggingface_hub", "modelscope", "httpx"):
    if importlib.util.find_spec(pkg) is None:
        print(f"{pkg}: NOT installed")
        continue
    mod = __import__(pkg)
    ver = getattr(mod, "__version__", "unknown")
    extra = f" (cuda={mod.version.cuda}, avail={mod.cuda.is_available()})" if pkg == "torch" else ""
    print(f"{pkg}: {ver}{extra}")
PY

echo ""
echo "=== [3/4] Disk Capacity & Mount Type (Persistence Check) ==="
printf "%-18s %-10s %-8s %-8s %-8s %s\n" "PATH" "FSTYPE" "SIZE" "AVAIL" "WRITABLE" "MOUNT"
for dir in "." "/workspace" "/root" "$HOME" "/tmp" "${MODEL_CACHE_DIR:-}"; do
  [ -n "$dir" ] && [ -d "$dir" ] || continue
  writable="no"
  [ -w "$dir" ] && writable="yes"
  df -T -h "$dir" 2>/dev/null | awk -v p="$dir" -v w="$writable" 'NR==2 {
    printf "%-18s %-10s %-8s %-8s %-8s %s\n", p, $2, $3, $5, w, $7
  }' || true
done
echo "Hint: overlay/tmpfs is usually ephemeral; nfs/ext4/xfs on /workspace or mounted volume may persist."

echo ""
echo "=== [4/4] Mirror Connectivity & Download Speed ==="
probe_url() {
  local label="$1" url="$2"
  if ! command -v curl >/dev/null 2>&1; then
    echo "$label: skipped (curl not found)"
    return 0
  fi
  local out
  out=$(curl -fsSL -o /dev/null --max-time 15 -w "http=%{http_code} ttfb=%{time_starttransfer}s size=%{size_download}B speed=%{speed_download}B/s" "$url" 2>/dev/null) \
    && echo "$label: OK ($out)" \
    || echo "$label: FAILED or unreachable ($url)"
}

# Small tokenizer.json (~7MB) gives a realistic bandwidth sample without wasting disk
probe_url "HF Mirror ($HF_ENDPOINT)" "$HF_ENDPOINT/Qwen/Qwen2.5-7B-Instruct/resolve/main/tokenizer.json"
probe_url "ModelScope" "https://modelscope.cn/models/Qwen/Qwen2.5-7B-Instruct/resolve/master/tokenizer.json"
