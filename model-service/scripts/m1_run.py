import concurrent.futures
import hashlib
import json
import math
import os
import random
import re
import subprocess
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from statistics import mean
from threading import Barrier, Event, Lock, Thread

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw/M1"
PROMPTS = ROOT / "reports/真实Prompt-后续直连回放.jsonl"
REPORT = ROOT / "reports"
CONTAINER = "enterprise-rag-qwen"
START = str(Path(__file__).resolve().parents[2] / "shared/scripts/serve_qwen.sh")
MODEL = "qwen3-1.7B"
URL = "http://127.0.0.1:8000"


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def docker(*args):
    return subprocess.check_output(["docker", *args], text=True, timeout=25)


def metric_snapshot(path):
    with requests.get(URL + "/metrics", timeout=10) as response:
        response.raise_for_status()
        value = response.text
    path.write_text(value, encoding="utf-8")
    return value


def counters(raw):
    totals = Counter()
    for line in raw.splitlines():
        if line.startswith("vllm:"):
            metric, value = line.split(maxsplit=1)
            totals[metric.split("{")[0]] += float(value)
    return totals


def summarize_engine(before, after, count):
    a, b = counters(before), counters(after)

    def change(k):
        key = "vllm:" + k
        return b[key]-a[key] if key in a and key in b else None

    metrics = {k: change(k) for k in ("request_success_total", "prompt_tokens_total",
                                      "generation_tokens_total", "gpu_prefix_cache_queries_total",
                                      "gpu_prefix_cache_hits_total")}
    if metrics["request_success_total"] != count or metrics["generation_tokens_total"] != count:
        raise RuntimeError("Unexpected traffic or generated length in the measurement window")
    cache_q, cache_h = (metrics[k] for k in ("gpu_prefix_cache_queries_total", "gpu_prefix_cache_hits_total"))
    metrics["prefix_hit_percent_blocks"] = 100*cache_h/cache_q if cache_q and cache_h is not None else None
    for key, metric in (("engine_ttft", "time_to_first_token_seconds"), ("prefill", "request_prefill_time_seconds"),
                        ("queue", "request_queue_time_seconds")):
        total, n = change(metric+"_sum"), change(metric+"_count")
        metrics[key] = {"n": n, "mean_ms": 1000*total/n if total is not None and n else None}
    return metrics


def percentile(values, f):
    v = sorted(values)
    i = (len(v)-1)*f
    l, h = math.floor(i), math.ceil(i)
    return v[l]+(v[h]-v[l])*(i-l)


def ask(prompt, gate=None, active=None):
    spec = dict(model=MODEL, messages=prompt["messages"], temperature=0, max_tokens=1, stream=True,
                stream_options={"include_usage": True})
    if gate:
        gate.wait(timeout=30)
    if active is not None:
        with active["lock"]:
            active["now"] += 1
            active["peak"] = max(active["now"], active["peak"])
    t0 = time.perf_counter()
    first, usage, finish, eof = None, None, None, False
    try:
        with requests.post(URL + "/v1/chat/completions", json=spec, stream=True, timeout=(6, 45)) as response:
            response.raise_for_status()
            for line in response.iter_lines(chunk_size=128):
                now = time.perf_counter()
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    eof = True
                    continue
                item = json.loads(data)
                if item.get("usage"):
                    usage = item["usage"]
                for choice in item.get("choices", []):
                    if choice.get("delta", {}).get("content") and first is None:
                        first = now
                    if choice.get("finish_reason"):
                        finish = choice["finish_reason"]
        end = time.perf_counter()
        if not usage or usage["completion_tokens"] != 1 or not eof:
            raise RuntimeError(f"Bad one-token replay {prompt['question_id']}: usage={usage}, done={eof}")
        return dict(question_id=prompt["question_id"], input_tokens=usage["prompt_tokens"],
                    expected_input_tokens=prompt["actual_input_tokens"], output_tokens=usage["completion_tokens"],
                    ttft_ms=(first-t0)*1000 if first else None, latency_ms=(end-t0)*1000,
                    start=t0, end=end, finish_reason=finish)
    finally:
        if active is not None:
            with active["lock"]:
                active["now"] -= 1


@contextmanager
def gpu_watch(path):
    stop = Event()

    def sample():
        with path.open("w", encoding="utf-8") as f:
            while not stop.is_set():
                result = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw",
                                         "--format=csv,noheader,nounits"],
                                        capture_output=True, text=True, timeout=4)
                if result.returncode == 0:
                    vals = result.stdout.splitlines()[0].split(",")
                    f.write(json.dumps({"monotonic": time.perf_counter(), **dict(zip(
                        ("gpu_percent","used_mib","temperature_c","power_w"), (v.strip() for v in vals), strict=True))})+"\n")
                    f.flush()
                stop.wait(0.5)

    thread = Thread(target=sample, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=5)


def run_group(directory, prompts, c, seed, cfg, state):
    directory.mkdir()
    qs = prompts[:]
    random.Random(seed).shuffle(qs)
    before = metric_snapshot(directory / "engine-before.prom")
    peak = {"now": 0, "peak": 0, "lock": Lock()}
    barrier = Barrier(c)
    with (directory / "requests.jsonl").open("w", encoding="utf-8") as raw:
        with gpu_watch(directory / "gpu.jsonl"):
            with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
                futures = [ex.submit(ask, q, barrier if n < c else None, peak) for n, q in enumerate(qs)]
                records = []
                for f in concurrent.futures.as_completed(futures):
                    row = f.result()
                    records.append(row)
                    raw.write(json.dumps(row) + "\n")
                    raw.flush()
    after = metric_snapshot(directory / "engine-after.prom")
    stats = summarize_engine(before, after, len(records))
    if any(r["expected_input_tokens"] != r["input_tokens"] for r in records):
        raise RuntimeError(f"Model input Token count differed from M0 in {directory.name}")
    ttft = [r["ttft_ms"] for r in records if r["ttft_ms"] is not None]
    window = max(r["end"] for r in records)-min(r["start"] for r in records)
    resources = [json.loads(r) for r in (directory / "gpu.jsonl").read_text(encoding="utf-8").splitlines() if r]
    record = dict(config=cfg, state=state, seed=seed, concurrency=c, actual_peak=peak["peak"],
                  requests=len(records), client_ttft_samples=len(ttft), duration_s=window,
                  logical_input_tps=sum(r["input_tokens"] for r in records)/window,
                  client_ttft_mean_ms=mean(ttft) if ttft else None,
                  client_ttft_p95_ms=percentile(ttft, .95) if ttft else None,
                  engine=stats, gpu_samples=len(resources),
                  gpu_peak_mib=max((int(r["used_mib"]) for r in resources if r["used_mib"].isdigit()),default=None))
    write(directory / "summary.json", record)
    print(f"{directory.name}: {len(records)} valid; model TTFT={stats['engine_ttft']['mean_ms']:.2f} ms", flush=True)
    return record


def start(cfg, name, optional=False):
    stage = RAW / "startup"
    log = stage / (name+".log")
    env = {**os.environ, "MAX_NUM_SEQS": "8", "MAX_NUM_BATCHED_TOKENS": str(cfg["batch"]),
           "GPU_MEMORY_UTILIZATION": "0.65", "PREFIX_CACHING": str(int(cfg["prefix"])),
           "CHUNKED_PREFILL": str(int(cfg["chunked"])), "VLLM_USE_V1": "1"}
    with log.open("w", encoding="utf-8") as out:
        proc = subprocess.run(["bash", START], env=env, stdout=out, stderr=subprocess.STDOUT, timeout=135)
    if proc.returncode:
        if optional:
            return {"available": False, "reason": "Engine startup rejected this parameter combination",
                    "startup_log": log.name}
        raise RuntimeError(f"Baseline-compatible startup failed: {log}")
    startup = docker("exec", CONTAINER, "cat", "/opt/rag-qwen/qwen-server.log")
    (stage / (name+"-engine.log")).write_text(startup, encoding="utf-8")
    config = next((line for line in startup.splitlines() if "Initializing a V1 LLM engine" in line), "")
    effective = ("dtype=torch.float16" in config and "enforce_eager=True" in config and
                 f"enable_prefix_caching={cfg['prefix']}" in config and f"chunked_prefill_enabled={cfg['chunked']}" in config)
    if not effective:
        if optional:
            return {"available": False, "reason": "Frozen V1/FP16/Eager or requested Chunked Prefill state not effective",
                    "startup_log": name+"-engine.log"}
        raise RuntimeError(f"Runtime differs from frozen configuration: {log}")
    return {"available": True, "startup_log": name+"-engine.log"}


def main():
    src = PROMPTS.read_bytes()
    prompts = [json.loads(line) for line in src.splitlines() if line]
    if len({q["question_id"] for q in prompts}) != 100:
        raise RuntimeError("Expected 100 stable prompts from M0")
    plan = {"prompts_sha256": hashlib.sha256(src).hexdigest(), "model": MODEL,
            "max_new_tokens": 1, "batch": [1024, 512, 2048], "seeds": [4060, 4061],
            "concurrency": [10, 20], "cache_design": "fresh engine for each cold group, immediate identical warm replay",
            "chunked_control": "if 4096/off is supported by installed V1, compare with 4096/on at the same budget",
            "fixed": {"seqs": 8, "context_limit": 4096, "gpu_memory": 0.65, "dtype": "half", "eager": True}}
    RAW.mkdir(exist_ok=False)
    (RAW / "startup").mkdir()
    write(RAW / "experiment-plan.json", plan)
    valid = []
    boot = dict(batch=1024, prefix=False, chunked=True)
    for budget in plan["batch"]:
        cfg = {**boot, "batch": budget}
        start(cfg, f"batch-{budget}")
        if budget == 1024:
            preflight = [ask(q) for q in prompts[:3]]
            write(RAW / "prompt-preflight.json", preflight)
            if any(r["input_tokens"] != r["expected_input_tokens"] for r in preflight):
                raise RuntimeError("Dify Prompt replay Token shape mismatched during preflight")
        for seed, loads in ((4060, (10,20)), (4061, (20,10))):
            for c in loads:
                valid.append(run_group(RAW / f"batch{budget}-c{c}-seed{seed}", prompts, c, seed, cfg, "cache_off"))
    cfg = {**boot, "prefix": True}
    for c in (10,20):
        start(cfg, f"cache-c{c}")
        for state in ("cold_first_pass", "warm_identical_pass"):
            valid.append(run_group(RAW / f"cache-c{c}-{state}", prompts, c, 4060, cfg, state))
    off = {**boot, "batch": 4096, "chunked": False}
    feasibility = start(off, "chunked-off-b4096", optional=True)
    write(RAW / "chunked-feasibility.json", feasibility)
    if feasibility["available"]:
        for cfg in (off, {**off, "chunked": True}):
            if cfg["chunked"]:
                start(cfg, "chunked-on-b4096")
            for c in (10,20):
                suffix = "on" if cfg["chunked"] else "off"
                valid.append(run_group(RAW / f"chunked-{suffix}-b4096-c{c}", prompts, c, 4060, cfg, "cache_off"))
    write(REPORT / "M1-分组结果.json", {"groups": valid, "chunked_feasibility": feasibility,
                                       "formal_requests": sum(g["requests"] for g in valid)})


if __name__ == "__main__":
    main()
