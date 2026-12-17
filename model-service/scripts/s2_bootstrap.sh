#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
name=enterprise-rag-s2-temp
embed=enterprise-rag-embed
start_embed=false
model_id=
if docker inspect "$name" >/dev/null 2>&1 || [[ "$(docker inspect -f '{{.State.Running}}' enterprise-rag-qwen)" == true ]]; then
    echo "Model service or reserved temporary name already active." >&2
    exit 1
fi
cd "__DIFY_COMPOSE_DIR__"
docker compose up -d --wait --wait-timeout 120 db_postgres redis weaviate plugin_daemon api nginx
docker compose -f docker-compose.yaml -f "$root/scripts/stage3-worker6.yaml" up -d --no-deps worker
cleanup() {
    docker compose -f docker-compose.yaml up -d --no-deps --wait --wait-timeout 85 api || echo "Unable to restore baseline API" >&2
    docker compose -f docker-compose.yaml -f "$root/scripts/stage3-worker6.yaml" up -d --no-deps worker || echo "Unable to restore Worker=6" >&2
    if [[ -n "$model_id" ]] && docker inspect "$model_id" >/dev/null 2>&1; then docker rm -f "$model_id"; fi
    if [[ "$start_embed" == true ]]; then docker stop "$embed"; fi
    docker ps -a --filter name=enterprise-rag --filter name=enterprise-semantic-gateway --format '{{.Names}} {{.Status}}' > "$root/raw/s2-cleanup-status.log"
}
trap cleanup EXIT
if [[ "$(docker inspect -f '{{.State.Running}}' "$embed")" != true ]]; then
    docker start "$embed"
    start_embed=true
fi
model_id=$(docker run -d --name "$name" --device nvidia.com/gpu=all --network dify_default --network-alias enterprise-rag-qwen \
  -p 127.0.0.1:8000:8000 -v enterprise-rag-qwen-cache:/opt/rag-qwen:ro \
  --mount type=bind,source="$root/input/quantized",target=/m3-weights,readonly \
  --entrypoint sleep langgenius/dify-api:1.20.0 infinity)
export M5_GRAPH_READY=0 NO_PROXY='*' no_proxy='*'
if timeout 230 docker exec -u 0 "$name" sh -ec '
    sed -i "s|http://deb.debian.org|https://deb.debian.org|g" /etc/apt/sources.list.d/debian.sources
    apt-get -o Acquire::Retries=2 -o Acquire::ForceIPv4=true -o Acquire::http::Timeout=12 -o Acquire::https::Timeout=12 update
    DEBIAN_FRONTEND=noninteractive apt-get -o Acquire::Retries=2 -o Acquire::ForceIPv4=true -o Acquire::http::Timeout=15 -o Acquire::https::Timeout=15 install --no-install-recommends -y gcc g++ libc6-dev
    driver=$(ldconfig -p | awk '"'"'/libcuda\.so\.1/{print $NF; exit}'"'"')
    test -n "$driver" && test -r "$driver"
    mkdir -p /tmp/m5-driver-link
    ln -s "$driver" /tmp/m5-driver-link/libcuda.so
    gcc --version
    readlink /tmp/m5-driver-link/libcuda.so
' > "$root/raw/s2-graph-toolchain.log" 2>&1; then
    export M5_GRAPH_READY=1
else
    tail -20 "$root/raw/s2-graph-toolchain.log" >&2
    exit 2
fi
for elapsed in $(seq 1 180); do
    [[ -s "$root/scripts/s2_run.py" ]] && break
    sleep 1
done
test -s "$root/scripts/s2_run.py"
PYTHONDONTWRITEBYTECODE=1 python3 "$root/scripts/s2_run.py"
