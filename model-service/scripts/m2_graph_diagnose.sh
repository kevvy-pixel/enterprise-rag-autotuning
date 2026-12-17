#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
m=enterprise-rag-qwen
if [[ "$(docker inspect -f '{{.State.Running}}' "$m")" == true ]]; then exit 1; fi
docker start "$m"
trap 'docker stop "$m" >/dev/null' EXIT
docker exec "$m" sh -lc 'cat /etc/os-release; ldd --version | head -1; command -v apt-get; command -v gcc || true; ls /var/cache/apt/archives/*.deb 2>/dev/null || true' > "$root/raw/M2/startup/toolchain-environment.log"
MAX_NUM_SEQS=8 MAX_NUM_BATCHED_TOKENS=1024 GPU_MEMORY_UTILIZATION=0.65 PREFIX_CACHING=0 CHUNKED_PREFILL=1 bash "$root/scripts/m2_serve_graph.sh" > "$root/raw/M2/startup/graph-diagnostics.log" 2>&1 || true
docker exec "$m" cat /opt/rag-qwen/qwen-server.log > "$root/raw/M2/startup/graph-diagnostics-engine.log"
grep -niE 'failed to find|no c compiler|gcc|backendcompilerfailed|no such file|out of memory|error:' "$root/raw/M2/startup/graph-diagnostics-engine.log" | tail -18 || true
