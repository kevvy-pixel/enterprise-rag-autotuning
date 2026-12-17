#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
name=enterprise-rag-m5-model-temp
test -s "$root/raw/M5/complete.json"
if docker inspect "$name" >/dev/null 2>&1; then
    docker exec "$name" sh -c 'p=$(cat /tmp/m5-model.pid)
    if [ -r /proc/"$p"/cmdline ] && tr "\000" " " </proc/"$p"/cmdline | grep -q "vllm.*serve"; then
        kill -TERM "$p"
    fi' || true
    for i in $(seq 1 15); do
        if ! docker inspect "$name" >/dev/null 2>&1; then break; fi
        sleep 1
    done
fi
if docker inspect "$name" >/dev/null 2>&1; then
    timeout 40 docker stop -t 12 "$name" || true
    if docker inspect "$name" >/dev/null 2>&1; then timeout 40 docker rm -f "$name"; fi
fi
