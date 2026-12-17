#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
name=enterprise-rag-m5-graph-final-temp
embed=enterprise-rag-embed
start_embed=false
if docker inspect enterprise-rag-m5-model-temp >/dev/null 2>&1 || docker inspect "$name" >/dev/null 2>&1 || [[ "$(docker inspect -f '{{.State.Running}}' enterprise-rag-qwen)" == true ]]; then
    echo "Model service or reserved temporary name already active." >&2
    exit 1
fi
cd "__DIFY_COMPOSE_DIR__"
docker compose up -d --wait --wait-timeout 120 db_postgres redis weaviate plugin_daemon api nginx
docker compose -f docker-compose.yaml -f "$root/scripts/stage3-worker6.yaml" up -d --no-deps worker
cleanup() {
    if docker inspect "$name" >/dev/null 2>&1; then docker rm -f "$name"; fi
    if [[ "$start_embed" == true ]]; then docker stop "$embed"; fi
    docker ps -a --filter name=enterprise-rag --filter name=enterprise-semantic-gateway --format '{{.Names}} {{.Status}}' > "$root/raw/m5-cleanup-status.log"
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
export M5_RECOVER_GRAPH=1 M5_REUSE_GRAPH_DIRECT=1 M5_TEMP_MODEL_NAME="$name" M5_GRAPH_READY=0 NO_PROXY='*' no_proxy='*'
if timeout 145 docker exec -u 0 "$name" sh -ec '
    apt-get -o Acquire::Retries=0 -o Acquire::http::Timeout=12 -o Acquire::https::Timeout=12 update
    DEBIAN_FRONTEND=noninteractive apt-get -o Acquire::Retries=0 -o Acquire::http::Timeout=15 -o Acquire::https::Timeout=15 install --no-install-recommends -y gcc g++ libc6-dev
    driver=$(ldconfig -p | awk '"'"'/libcuda\.so\.1/{print $NF; exit}'"'"')
    test -n "$driver" && test -r "$driver"
    mkdir -p /tmp/m5-driver-link
    ln -s "$driver" /tmp/m5-driver-link/libcuda.so
    gcc --version
    readlink /tmp/m5-driver-link/libcuda.so
' > "$root/raw/m5-graph-toolchain.log" 2>&1; then
    export M5_GRAPH_READY=1
fi
if [[ "${M5_RECOVER_GRAPH:-0}" == 1 ]]; then
    PYTHONDONTWRITEBYTECODE=1 python3 "$root/scripts/m5_graph_retry.py"
else
    PYTHONDONTWRITEBYTECODE=1 python3 "$root/scripts/m5_run.py"
fi
