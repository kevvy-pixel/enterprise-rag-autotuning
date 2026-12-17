#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
model=enterprise-rag-qwen
if [[ "$(docker inspect -f '{{.State.Running}}' "$model")" == true ]]; then
    echo "Experimental model container already active." >&2
    exit 1
fi
docker start "$model"
cleanup() {
    docker stop "$model" > "$root/raw/m4-container-stop.log"
    docker inspect -f '{{.Name}} {{.State.Status}}' "$model" > "$root/raw/m4-cleanup-status.log"
}
trap cleanup EXIT
export NO_PROXY='*' no_proxy='*'
MAX_NUM_SEQS=8 MAX_NUM_BATCHED_TOKENS=1024 PREFIX_CACHING=0 CHUNKED_PREFILL=1 bash "$root/scripts/m2_serve_eager.sh"
PYTHONDONTWRITEBYTECODE=1 python3 "$root/scripts/m4_run.py"
