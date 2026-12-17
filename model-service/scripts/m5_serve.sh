#!/usr/bin/env bash
set -euo pipefail
container="$1"
path="$2"
seqs="$3"
batch="$4"
mode="$5"
docker exec "$container" sh -c 'if [ -f /tmp/m5-model.pid ]; then
  p=$(cat /tmp/m5-model.pid)
  if [ -r /proc/"$p"/cmdline ] && tr "\000" " " </proc/"$p"/cmdline | grep -q "vllm.*serve"; then
    kill -TERM "$p"
    for i in $(seq 1 12); do kill -0 "$p" 2>/dev/null || break; sleep 1; done
  fi
fi'
cache_env=()
if [[ "$mode" == graph ]]; then
    cache_env=(-e XDG_CACHE_HOME=/tmp/m5-cache -e VLLM_CACHE_ROOT=/tmp/m5-cache/vllm
               -e VLLM_CONFIG_ROOT=/tmp/m5-config -e TRITON_CACHE_DIR=/tmp/m5-triton
               -e TORCHINDUCTOR_CACHE_DIR=/tmp/m5-inductor)
fi
docker exec -d "${cache_env[@]}" -e VLLM_USE_V1=1 -e HF_HUB_OFFLINE=1 -e LIBRARY_PATH=/tmp/m5-driver-link "$container" bash -c '
echo "$$" >/tmp/m5-model.pid
command=(/opt/rag-qwen/venv312/bin/vllm serve "$1"
  --served-model-name qwen3-1.7B --host 0.0.0.0 --port 8000
  --tokenizer /opt/rag-qwen/Qwen3-1.7B
  --generation-config /opt/rag-qwen/Qwen3-1.7B
  --chat-template /opt/rag-qwen/Qwen3-1.7B/lab-chat-template.jinja
  --dtype half --max-model-len 4096 --max-num-seqs "$2" --max-num-batched-tokens "$3"
  --gpu-memory-utilization 0.65 --no-enable-prefix-caching --enable-chunked-prefill
  --disable-log-requests)
if [[ "$4" == eager ]]; then command+=(--enforce-eager); fi
exec "${command[@]}" >/tmp/m5-server.log 2>&1' model "$path" "$seqs" "$batch" "$mode"
for i in $(seq 1 90); do
    if docker exec "$container" curl -fsS --max-time 2 http://127.0.0.1:8000/v1/models; then exit 0; fi
    if ! docker exec "$container" sh -c 'kill -0 "$(cat /tmp/m5-model.pid)"' 2>/dev/null; then break; fi
    sleep 2
done
exit 1
