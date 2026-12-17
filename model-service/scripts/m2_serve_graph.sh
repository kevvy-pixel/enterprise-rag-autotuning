#!/usr/bin/env bash
set -euo pipefail

model="${QWEN_SIZE:-1.7B}"
seqs="${MAX_NUM_SEQS:-4}"
batch="${MAX_NUM_BATCHED_TOKENS:-2048}"
memory="${GPU_MEMORY_UTILIZATION:-0.65}"
mode="${VLLM_USE_V1:-1}"
prefix_caching="${PREFIX_CACHING:-0}"
chunked_prefill="${CHUNKED_PREFILL:-1}"
prefix_flag=--no-enable-prefix-caching
chunked_flag=--enable-chunked-prefill
[[ "$prefix_caching" == 0 ]] || prefix_flag=--enable-prefix-caching
[[ "$chunked_prefill" == 1 ]] || chunked_flag=--no-enable-chunked-prefill
container="${M2_CONTAINER:-enterprise-rag-qwen}"

docker exec -u 0 "$container" sh -c 'if [ -s /opt/rag-qwen/serve.pid ]; then
  p=$(cat /opt/rag-qwen/serve.pid)
  if [ -r /proc/"$p"/cmdline ] && tr "\000" " " </proc/"$p"/cmdline | grep -q "vllm.*serve"; then
    kill -TERM "$p"
    for i in $(seq 1 20); do kill -0 "$p" 2>/dev/null || break; sleep 1; done
  fi
fi'
docker exec -u 0 -e NAME="Qwen3-${model}" "$container" /opt/rag-qwen/venv312/bin/python -c '
import json, os
from pathlib import Path
root=Path("/opt/rag-qwen")/os.environ["NAME"]
if not (root/"source-manifest.json").is_file():
    raise SystemExit("Model download has not been verified")
template=json.loads((root/"tokenizer_config.json").read_text())["chat_template"]
(root/"lab-chat-template.jinja").write_text("{% set enable_thinking = false %}"+template)
'
docker exec -d -u 0 -e LIBRARY_PATH=/tmp/m2-driver-link -e VLLM_USE_V1="$mode" -e HF_HUB_OFFLINE=1 "$container" bash -c '
echo "$$" >/opt/rag-qwen/serve.pid
exec /opt/rag-qwen/venv312/bin/vllm serve "/opt/rag-qwen/Qwen3-$1" \
  --served-model-name "qwen3-$1" --host 0.0.0.0 --port 8000 \
  --dtype half --max-model-len 4096 --max-num-seqs "$2" --max-num-batched-tokens "$3" \
  --gpu-memory-utilization "$4" "$5" "$6" \
  --chat-template "/opt/rag-qwen/Qwen3-$1/lab-chat-template.jinja" \
  --disable-log-requests >/opt/rag-qwen/qwen-server.log 2>&1' rag "$model" "$seqs" "$batch" "$memory" "$prefix_flag" "$chunked_flag"
for i in $(seq 1 50); do
  if docker exec "$container" curl -fsS --max-time 2 http://127.0.0.1:8000/v1/models; then
    echo
    echo "model=qwen3-$model max_num_seqs=$seqs max_num_batched_tokens=$batch gpu_memory=$memory V1=$mode prefix_caching=$prefix_caching chunked_prefill=$chunked_prefill"
    exit 0
  fi 2>/dev/null
  if ! docker exec -u 0 "$container" sh -c 'kill -0 "$(cat /opt/rag-qwen/serve.pid)"' 2>/dev/null; then break; fi
  sleep 2
done
docker exec -u 0 "$container" tail -n 55 /opt/rag-qwen/qwen-server.log >&2
exit 1
