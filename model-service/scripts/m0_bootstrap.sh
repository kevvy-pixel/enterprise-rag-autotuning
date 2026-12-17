#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "__DIFY_COMPOSE_DIR__"
model=enterprise-rag-qwen
embed=enterprise-rag-embed
started=()
cleanup() {
    if (("${#started[@]}" > 0)); then
        docker stop "${started[@]}" > "$root/raw/containers-stopped.log"
    fi
    docker ps -a --filter name=enterprise-rag --filter name=enterprise-semantic-gateway --format '{{.Names}} {{.Status}}' > "$root/raw/cleanup-status.log"
}
trap cleanup EXIT
if [[ "$(docker inspect -f '{{.State.Running}}' "$model")" == true ]]; then
    echo "Existing model process found; M0 requires its own isolated measurement window." >&2
    exit 1
fi
docker compose up -d --wait --wait-timeout 120 db_postgres redis weaviate plugin_daemon api nginx
docker compose -f docker-compose.yaml -f "$root/scripts/stage3-worker6.yaml" up -d --no-deps worker
for name in "$embed" "$model"; do
    if [[ "$(docker inspect -f '{{.State.Running}}' "$name")" != true ]]; then
        docker start "$name"
        started+=("$name")
    fi
done
MAX_NUM_SEQS=8 MAX_NUM_BATCHED_TOKENS=1024 bash "$root/../shared/scripts/serve_qwen.sh"
PYTHONDONTWRITEBYTECODE=1 python3 "$root/scripts/m0_run.py"
