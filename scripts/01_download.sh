#!/usr/bin/env bash
# Decoupled model weight downloader: checks free disk space, uses HF mirror or ModelScope, skips if cached.
set -euo pipefail

[ -f ".env" ] && { set -a; source ".env"; set +a; }

REPO_ID="${1:?Usage: $0 <repo_id> [min_free_gb] [hf|modelscope]}"
MIN_FREE_GB="${2:-25}"
SOURCE="${3:-${DOWNLOAD_SOURCE:-hf}}"
MODEL_CACHE_DIR="${MODEL_CACHE_DIR:-./.cache/models}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
"$PYTHON_BIN" -V >/dev/null 2>&1 || PYTHON_BIN="python"

SAFE_DIR="${REPO_ID//\//__}"
TARGET_DIR="${MODEL_CACHE_DIR}/${SAFE_DIR}"
mkdir -p "$MODEL_CACHE_DIR"

# 1. Skip if weights already exist locally
if [ -f "$TARGET_DIR/config.json" ] && \
   find "$TARGET_DIR" -maxdepth 2 \( -name "*.safetensors" -o -name "*.bin" \) -print -quit | grep -q .; then
  echo "[SKIP] Model already cached at: $TARGET_DIR"
  exit 0
fi

# 2. Verify available disk space before downloading
AVAIL_KB=$(df -Pk "$MODEL_CACHE_DIR" | awk 'NR==2 {print $4}')
AVAIL_GB=$(( AVAIL_KB / 1024 / 1024 ))
echo "[DISK] Target=$MODEL_CACHE_DIR | Available=${AVAIL_GB}GiB | Required>=${MIN_FREE_GB}GiB"
if [ "$AVAIL_GB" -lt "$MIN_FREE_GB" ]; then
  echo "[ERROR] Insufficient disk space (${AVAIL_GB}GiB < ${MIN_FREE_GB}GiB). Set MODEL_CACHE_DIR to a larger mount." >&2
  exit 1
fi

# 3. Download via HF mirror or ModelScope
echo "[DOWNLOAD] repo=$REPO_ID source=$SOURCE endpoint=$HF_ENDPOINT -> $TARGET_DIR"
if [ "$SOURCE" = "modelscope" ]; then
  "$PYTHON_BIN" - "$REPO_ID" "$TARGET_DIR" <<'PY'
import sys
from modelscope import snapshot_download
snapshot_download(sys.argv[1], local_dir=sys.argv[2])
PY
else
  "$PYTHON_BIN" - "$REPO_ID" "$TARGET_DIR" <<'PY'
import os, sys
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id=sys.argv[1],
    local_dir=sys.argv[2],
    token=os.environ.get("HF_TOKEN") or None,
    resume_download=True,
)
PY
fi

echo "[DONE] Downloaded $REPO_ID -> $TARGET_DIR"
