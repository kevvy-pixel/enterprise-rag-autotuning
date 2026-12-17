#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
name=enterprise-rag-m2-graph-temp
if docker inspect "$name" >/dev/null 2>&1; then
    echo "Reserved temporary name already exists." >&2
    exit 1
fi
if [[ "$(docker inspect -f '{{.State.Running}}' enterprise-rag-qwen)" == true ]]; then
    echo "Baseline model endpoint already in use." >&2
    exit 1
fi
docker run -d --name "$name" --device nvidia.com/gpu=all --network dify_default \
    -p 127.0.0.1:8000:8000 -v enterprise-rag-qwen-cache:/opt/rag-qwen \
    --entrypoint sleep langgenius/dify-api:1.20.0 infinity
trap 'docker rm -f "$name" > "$root/raw/M2/startup/recovery-container-removed.log"' EXIT
timeout 120 docker exec -u 0 "$name" sh -c 'apt-get -o Acquire::Retries=0 -o Acquire::http::Timeout=12 -o Acquire::https::Timeout=12 update && DEBIAN_FRONTEND=noninteractive apt-get -o Acquire::Retries=0 -o Acquire::http::Timeout=15 -o Acquire::https::Timeout=15 install --no-install-recommends -y gcc g++ libc6-dev && gcc --version && g++ --version' > "$root/raw/M2/startup/recovery-toolchain.log" 2>&1
docker exec -u 0 "$name" sh -lc '
    set -eu
    driver=$(ldconfig -p | awk '"'"'/libcuda\.so\.1/{print $NF; exit}'"'"')
    if [ -z "$driver" ] || [ ! -r "$driver" ]; then
        driver=$(find /usr/lib/wsl /usr/lib/x86_64-linux-gnu -name libcuda.so.1 -print -quit 2>/dev/null || true)
    fi
    test -n "$driver" && test -r "$driver"
    mkdir -p /tmp/m2-driver-link
    ln -s "$driver" /tmp/m2-driver-link/libcuda.so
    ls -l /tmp/m2-driver-link/libcuda.so
' > "$root/raw/M2/startup/recovery-driver-link.log" 2>&1
export M2_CONTAINER="$name" M2_GRAPH_ONLY=1 NO_PROXY='*' no_proxy='*'
PYTHONDONTWRITEBYTECODE=1 python3 "$root/scripts/m2_run.py"
