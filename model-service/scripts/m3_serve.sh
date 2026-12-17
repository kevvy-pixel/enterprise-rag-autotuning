#!/usr/bin/env bash
set -euo pipefail
container="$1"
path="$2"
dtype="$3"
docker exec "$container" sh -c 'if [ -f /tmp/m3-model.pid ]; then
  p=$(cat /tmp/m3-model.pid)
  if [ -r /proc/"$p"/cmdline ] && tr "\000" " " </proc/"$p"/cmdline | grep -q "vllm.*serve"; then
    kill -TERM "$p"
    for i in $(seq 1 20); do kill -0 "$p" 2>/dev/null || break; sleep 1; done
  fi
fi'
docker exec -d -e VLLM_USE_V1=1 -e HF_HUB_OFFLINE=1 "$container" bash -c '
echo "$$" >/tmp/m3-model.pid
exec /opt/rag-qwen/venv312/bin/vllm serve "$1" \
  --served-model-name qwen3-1.7B --host 0.0.0.0 --port 8000 \
  --tokenizer /opt/rag-qwen/Qwen3-1.7B \
  --generation-config /opt/rag-qwen/Qwen3-1.7B \
  --chat-template /opt/rag-qwen/Qwen3-1.7B/lab-chat-template.jinja \
  --dtype "$2" --max-model-len 4096 --max-num-seqs 8 --max-num-batched-tokens 1024 \
  --gpu-memory-utilization 0.65 --no-enable-prefix-caching --enable-chunked-prefill \
  --enforce-eager --disable-log-requests >/tmp/m3-server.log 2>&1' model "$path" "$dtype"
for i in $(seq 1 47); do
    if docker exec "$container" curl -fsS --max-time 2 http://127.0.0.1:8000/v1/models; then exit 0; fi
    if ! docker exec "$container" sh -c 'kill -0 "$(cat /tmp/m3-model.pid)"' 2>/dev/null; then break; fi
    sleep 2
done
exit 1
