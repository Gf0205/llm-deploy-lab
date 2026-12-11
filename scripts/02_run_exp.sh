#!/usr/bin/env bash
# End-to-end experiment runner: VRAM gate -> serve (vLLM/Mock) -> /health poll -> bench + nvidia-smi -> trap cleanup.
set -euo pipefail

[ -f ".env" ] && { set -a; source ".env"; set +a; }

CFG_FILE="${1:?Usage: $0 <config.yaml>}"
[ -f "$CFG_FILE" ] || { echo "[ERROR] Config not found: $CFG_FILE" >&2; exit 1; }

MODEL_CACHE_DIR="${MODEL_CACHE_DIR:-./.cache/models}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
"$PYTHON_BIN" -V >/dev/null 2>&1 || PYTHON_BIN="python"

# Parse YAML without yq (safe shell assignments emitted by Python)
eval "$("$PYTHON_BIN" - "$CFG_FILE" "$MODEL_CACHE_DIR" <<'PY'
import os, shlex, sys, yaml
c = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))
cache = sys.argv[2]
m = c["model"]
local_dir = os.path.join(cache, m.replace("/", "__"))
model_path = local_dir if os.path.isdir(local_dir) else m
kv = {
    "EXP_ID": c["exp_id"], "ENGINE": c["engine"], "MODEL": m, "MODEL_PATH": model_path,
    "ARCH": c.get("arch", ""), "DTYPE": c.get("dtype", "bf16"), "KV_DTYPE": c.get("kv_dtype", "auto"),
    "VRAM": c.get("vram_gb", 24), "UTIL": c.get("gpu_memory_utilization", 0.90),
    "MAX_LEN": c.get("max_model_len", 4096), "PORT": c.get("port", 8000),
    "TIMEOUT": c.get("startup_timeout_sec", 300), "EAGER": int(bool(c.get("enforce_eager", False))),
    "PREFIX": int(bool(c.get("enable_prefix_caching", False))),
    "CHUNKED": int(bool(c.get("enable_chunked_prefill", False))),
    "QUANT": c.get("quantization") or "", "EXTRA_ARGS": c.get("extra_args", ""),
    "WORKLOADS": c.get("workloads", "W1_chat_short,W2_rag_long,W3_shared_prefix"),
    "CONC": c.get("concurrency", "1,4,16"), "REQS": c.get("requests", 16),
    "WARMUP": c.get("warmup", 3), "MAX_TOK": c.get("max_tokens", 0),
    "TTFT_MS": c.get("mock_ttft_ms", 60), "TPOT_MS": c.get("mock_tpot_ms", 5),
}
for k, v in kv.items():
    print(f"{k}={shlex.quote(str(v))}")
PY
)"

mkdir -p results
RUN_ID="$(date -u '+%Y%m%d_%H%M%S')_${EXP_ID}"
LOG_FILE="results/${RUN_ID}.log"
OUT_JSON="results/${RUN_ID}.json"
VRAM_LOG="results/${RUN_ID}_vram.log"
SERVER_PID=""
MON_PID=""

dump_tail() { echo "=== Last 100 lines of $LOG_FILE ===" >&2; [ -f "$LOG_FILE" ] && tail -n 100 "$LOG_FILE" >&2 || true; }

cleanup() {
  local rc=$?
  [ -n "$MON_PID" ] && kill "$MON_PID" 2>/dev/null || true
  if [ -n "$SERVER_PID" ]; then
    kill -TERM -- "-$SERVER_PID" 2>/dev/null || kill -TERM "$SERVER_PID" 2>/dev/null || true
    for _ in 1 2 3 4 5; do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 0.3; done
    kill -KILL -- "-$SERVER_PID" 2>/dev/null || kill -KILL "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  [ -n "$MON_PID" ] && wait "$MON_PID" 2>/dev/null || true
  rm -f "$VRAM_LOG"
  exit "$rc"
}
trap cleanup EXIT INT TERM

# 1. VRAM OOM preflight gate (for real GPU engines)
if [ "$ENGINE" != "mock" ] && [ -n "$ARCH" ]; then
  MAX_CONC="${CONC##*,}"
  EAGER_FLAG=(); [ "$EAGER" -eq 1 ] && EAGER_FLAG=(--enforce-eager)
  "$PYTHON_BIN" bench/vram_calc.py --model "$ARCH" --dtype "$DTYPE" --kv-dtype "$KV_DTYPE" \
    --vram "$VRAM" --util "$UTIL" --seq-len "$MAX_LEN" --concurrency "$MAX_CONC" "${EAGER_FLAG[@]}"
fi

# 2. Start Mock or vLLM server in isolated process group when setsid is available
if [ "$ENGINE" = "mock" ]; then
  CMD=("$PYTHON_BIN" bench/mock_server.py --host 127.0.0.1 --port "$PORT" --ttft-ms "$TTFT_MS" --tpot-ms "$TPOT_MS")
else
  CMD=(vllm serve "$MODEL_PATH" --served-model-name "$MODEL" --host 127.0.0.1 --port "$PORT"
       --max-model-len "$MAX_LEN" --gpu-memory-utilization "$UTIL" --kv-cache-dtype "$KV_DTYPE")
  [ -n "$QUANT" ] && CMD+=(--quantization "$QUANT")
  [ "$EAGER" -eq 1 ] && CMD+=(--enforce-eager)
  # Explicit disable flags prevent vLLM >=0.6 defaults from skewing baselines (adjust here if vLLM <0.6)
  [ "$PREFIX" -eq 1 ] && CMD+=(--enable-prefix-caching) || CMD+=(--no-enable-prefix-caching)
  [ "$CHUNKED" -eq 1 ] && CMD+=(--enable-chunked-prefill) || CMD+=(--no-enable-chunked-prefill)
  [ -n "$EXTRA_ARGS" ] && CMD+=($EXTRA_ARGS)
fi
echo "[START] $RUN_ID | engine=$ENGINE | log=$LOG_FILE"
if command -v setsid >/dev/null 2>&1; then setsid "${CMD[@]}" >"$LOG_FILE" 2>&1 & else "${CMD[@]}" >"$LOG_FILE" 2>&1 & fi
SERVER_PID=$!

# 3. Dynamic /health polling with crash & timeout detection
DEADLINE=$(( $(date +%s) + TIMEOUT ))
while true; do
  kill -0 "$SERVER_PID" 2>/dev/null || { echo "[ERROR] Server crashed (PID=$SERVER_PID)" >&2; dump_tail; exit 1; }
  curl -fsS --noproxy '*' "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1 && { echo "[READY] :$PORT (PID=$SERVER_PID)"; break; }
  [ "$(date +%s)" -ge "$DEADLINE" ] && { echo "[ERROR] Startup timeout (${TIMEOUT}s)" >&2; dump_tail; exit 1; }
  sleep 1
done

# 4. Background nvidia-smi peak VRAM monitor + run unified SSE benchmark
if command -v nvidia-smi >/dev/null 2>&1; then
  (while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >>"$VRAM_LOG" 2>/dev/null || true; sleep 1; done) &
  MON_PID=$!
fi

IGNORE_FLAG=(); [ "$ENGINE" != "mock" ] && IGNORE_FLAG=(--ignore-eos)
"$PYTHON_BIN" bench/bench_sse.py --base-url "http://127.0.0.1:${PORT}" --model "$MODEL" \
  --exp-id "$EXP_ID" --workloads "$WORKLOADS" --concurrency "$CONC" --requests "$REQS" \
  --warmup "$WARMUP" --max-tokens "$MAX_TOK" "${IGNORE_FLAG[@]}" --output "$OUT_JSON"

if [ -s "$VRAM_LOG" ]; then
  PEAK_MIB=$(sort -nr "$VRAM_LOG" | head -n1 | tr -d ' \r')
  "$PYTHON_BIN" -c "import json,sys; p=sys.argv[1]; d=json.load(open(p)); d['peak_vram_mib']=int(sys.argv[2]); json.dump(d,open(p,'w'),indent=2)" "$OUT_JSON" "$PEAK_MIB"
  echo "[GPU] Peak VRAM: ${PEAK_MIB} MiB (recorded in $OUT_JSON)"
fi
