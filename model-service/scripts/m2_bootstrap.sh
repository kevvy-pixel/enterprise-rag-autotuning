#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
model=enterprise-rag-qwen
if [[ "$(docker inspect -f '{{.State.Running}}' "$model")" == true ]]; then
    echo "The experimental model container is already active; leave it untouched." >&2
    exit 1
fi
docker start "$model"
cleanup() {
    docker stop "$model" > "$root/raw/m2-container-stop.log"
    docker inspect -f '{{.Name}} {{.State.Status}}' "$model" > "$root/raw/m2-cleanup-status.log"
}
trap cleanup EXIT
export NO_PROXY='*' no_proxy='*'
PYTHONDONTWRITEBYTECODE=1 python3 "$root/scripts/m2_run.py"
