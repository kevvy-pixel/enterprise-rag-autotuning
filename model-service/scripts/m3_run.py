import concurrent.futures
import hashlib
import json
import os
import random
import re
import subprocess
import threading
import time
from pathlib import Path

from stage3_run import SemanticClient, create_keys, dump, remove_keys, run_group, utc_now
from m0_run import gpu_watch, metrics, worker_ready
from m0_gateway import OnlineRuntime

ROOT = Path(__file__).resolve().parents[1]
CONFIRM = os.environ.get("M3_CONFIRM_FP16") == "1"
RAW = ROOT / ("raw/M3-FP16-confirm" if CONFIRM else "raw/M3")
DATA = ROOT / "input/questions-100.jsonl"
SHA = "69195aab65c199bee75df96a0233f194ea030af98bbd12a5d887c3fa7f146975"
MODEL = "enterprise-rag-m3-model-temp"
ORIGINAL = "/opt/rag-qwen/Qwen3-1.7B"
INT8 = ROOT / "input/quantized/Qwen3-1.7B-GPTQ-Int8/source-manifest.json"


def start(arm, dtype):
    path = "/m3-weights/Qwen3-1.7B-GPTQ-Int8" if arm == "int8" else ORIGINAL
    logfile = RAW / "startup" / (arm+".log")
    entry = [str(ROOT / "scripts/m3_serve.sh"), MODEL, path, dtype]
    with logfile.open("w", encoding="utf-8") as log:
        result = subprocess.run(["bash", *entry], stdout=log, stderr=subprocess.STDOUT, timeout=165)
    raw = subprocess.check_output(["docker", "exec", MODEL, "cat", "/tmp/m3-server.log"], text=True)
    (RAW / "startup" / (arm+"-engine.log")).write_text(raw, encoding="utf-8")
    line = next((r for r in raw.splitlines() if "Initializing a V1 LLM engine" in r), "")
    fixed = all(r in line for r in ("enable_prefix_caching=False", "chunked_prefill_enabled=True",
                                   "enforce_eager=True", "max_seq_len=4096"))
    effective = "torch.bfloat16" if dtype == "bfloat16" else "torch.float16"
    kernel = re.search(r"quantization=([^, ]+)", line)
    quant = kernel.group(1) if kernel else None
    support = (not result.returncode and fixed and f"dtype={effective}" in line and
               ((quant is not None and "gptq" in quant.lower()) if arm == "int8" else quant == "None"))
    details = {"available": support, "exit": result.returncode, "dtype": effective, "quantization": quant}
    details["resource_lines"] = [r for r in raw.splitlines() if any(
        key in r.lower() for key in ("gpu kv cache size", "model loading took", "attention backend", "marlin kernels"))
        and "Namespace(" not in r]
    if not support:
        details["reason"] = "Startup or frozen V1 execution validation failed"
    dump(RAW / "startup" / (arm+".json"), details)
    print(arm, details, flush=True)
    return support


def main():
    if hashlib.sha256(DATA.read_bytes()).hexdigest() != SHA:
        raise RuntimeError("Frozen question-set fingerprint mismatch")
    worker_ready()
    if subprocess.check_output(["docker","ps","-a","--filter","name=^/enterprise-semantic-gateway$","--format","{{.Names}}"],
                               text=True).strip():
        raise RuntimeError("Pre-existing experiment gateway")
    RAW.mkdir(exist_ok=False)
    (RAW / "startup").mkdir()
    qs = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines() if line]
    random.Random(4060).shuffle(qs)
    warm = [next(q for q in qs if q["question_type"] == k) for k in ("precise", "fuzzy", "similar")]
    plan = {"started_at": utc_now(), "dataset_sha256": SHA, "concurrency": [10, 20], "seed": 4060,
            "arms": ["fp16", "bf16", "int8"], "repetitions": 1, "worker": 6, "warmup_per_group": 3,
            "int8": "official Qwen GPTQ checkpoint, only if hash and V1 runtime are verified",
            "fixed": {"temperature": 0, "max_output": 256, "eager": True, "max_num_seqs": 8,
                      "max_num_batched_tokens": 1024, "max_model_len": 4096, "gpu_memory": 0.65,
                      "tokenizer": ORIGINAL, "prefix_cache": False, "chunked": True}}
    dump(RAW / "plan.json", plan)
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "*"
    runtime = OnlineRuntime(RAW)
    keys = {}
    complete = []
    try:
        runtime.start()
        keys = create_keys()
        client = SemanticClient(runtime.client.gateway_url, runtime.client.rerank_url, rewrite=False, rerank=False)
        schedule = (("fp16", "half", (20,10)),) if CONFIRM else (
            ("fp16", "half", (10,20)), ("bf16", "bfloat16", (20,10)), ("int8", "half", (10,20)))
        for arm, dtype, loads in schedule:
            if arm == "int8":
                for _ in range(16):
                    if INT8.exists():
                        break
                    time.sleep(3)
                if not INT8.exists():
                    dump(RAW / "startup/int8.json", {"available": False, "reason": "Verified checkpoint was not available"})
                    continue
            if not start(arm, dtype):
                if arm == "fp16":
                    raise RuntimeError("FP16 reference startup failed")
                continue
            for c in loads:
                block = RAW / f"{arm}-c{c}"
                block.mkdir()
                token = keys["candidate"][1]
                w = run_group(block/"warmup", warm, arm, client, token, 3, phase="m3_warmup")
                if not all(row["success"] for row in w):
                    raise RuntimeError(f"{arm} warmup failed")
                (block/"engine-before.prom").write_text(metrics(), encoding="utf-8")
                done = threading.Event()
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    watch = pool.submit(gpu_watch, done, block/"resources.jsonl")
                    try:
                        print(f"Starting {arm} c{c}", flush=True)
                        run_group(block/"full", qs, arm, client, token, c, phase="m3_precision_screen",
                                  record_upstream_failures=True)
                    finally:
                        done.set()
                        watch.result()
                (block/"engine-after.prom").write_text(metrics(), encoding="utf-8")
                complete.append(block.name)
    finally:
        try:
            if keys:
                remove_keys(keys)
        finally:
            runtime.stop()
    dump(RAW / "complete.json", {"groups": complete, "formal_requests": 100*len(complete),
                                "temporary_keys_removed": True, "ended_at": utc_now()})


if __name__ == "__main__":
    main()
