#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
name=enterprise-rag-m3-model-temp
embed=enterprise-rag-embed
start_embed=false
if docker inspect "$name" >/dev/null 2>&1 || [[ "$(docker inspect -f '{{.State.Running}}' enterprise-rag-qwen)" == true ]]; then
    echo "Model service or reserved temporary name already in use." >&2
    exit 1
fi
cd "__DIFY_COMPOSE_DIR__"
docker compose up -d --wait --wait-timeout 120 db_postgres redis weaviate plugin_daemon api nginx
docker compose -f docker-compose.yaml -f "$root/scripts/stage3-worker6.yaml" up -d --no-deps worker
cleanup() {
    if docker inspect "$name" >/dev/null 2>&1; then docker rm -f "$name"; fi
    if [[ "$start_embed" == true ]]; then docker stop "$embed"; fi
    docker ps -a --filter name=enterprise-rag --filter name=enterprise-semantic-gateway --format '{{.Names}} {{.Status}}' > "$root/raw/m3-cleanup-status.log"
}
trap cleanup EXIT
if [[ "$(docker inspect -f '{{.State.Running}}' "$embed")" != true ]]; then
    docker start "$embed"
    start_embed=true
fi
docker run -d --name "$name" --device nvidia.com/gpu=all --network dify_default --network-alias enterprise-rag-qwen \
  -p 127.0.0.1:8000:8000 -v enterprise-rag-qwen-cache:/opt/rag-qwen:ro \
  --mount type=bind,source="$root/input/quantized",target=/m3-weights,readonly \
  --entrypoint sleep langgenius/dify-api:1.20.0 infinity
export NO_PROXY='*' no_proxy='*'
PYTHONDONTWRITEBYTECODE=1 python3 "$root/scripts/m3_run.py"
