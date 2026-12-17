import concurrent.futures
import hashlib
import json
import os
import random
import re
import subprocess
import time
from statistics import mean, median
from threading import Barrier, Lock

import requests

from m1_run import (CONTAINER, MODEL, PROMPTS, ROOT, URL, counters, docker, gpu_watch, metric_snapshot,
                    percentile, write)

CONTAINER = os.environ.get("M2_CONTAINER", CONTAINER)
RAW = ROOT / "raw/M2"
REPORT = ROOT / "reports"
LENGTHS = (32, 128, 256)
LAYOUT = ((4060, (10, 20), ("eager", "graph")), (4061, (20, 10), ("graph", "eager")))


def ask(prompt, n, gate=None, active=None):
    payload = dict(model=MODEL, messages=prompt["messages"], temperature=0, max_tokens=n, ignore_eos=True,
                   stream=True, stream_options={"include_usage": True})
    if gate:
        gate.wait(timeout=40)
    if active is not None:
        with active["lock"]:
            active["now"] += 1
            active["peak"] = max(active["peak"], active["now"])
    start = time.perf_counter()
    text_times = []
    usage, finish, eof = None, None, False
    try:
        with requests.post(URL + "/v1/chat/completions", json=payload, stream=True, timeout=(6, 90)) as response:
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
                for result in item.get("choices", []):
                    if result.get("delta", {}).get("content"):
                        text_times.append(now)
                    if result.get("finish_reason"):
                        finish = result["finish_reason"]
        end = time.perf_counter()
        if (not usage or usage["completion_tokens"] != n or usage["prompt_tokens"] != prompt["actual_input_tokens"]
                or not eof or finish != "length" or len(text_times) < 2):
            raise RuntimeError(f"Invalid fixed-length request for {prompt['question_id']}: "
                               f"usage={usage}, finish={finish}, done={eof}, visible={len(text_times)}")
        return dict(question_id=prompt["question_id"], expected_input_tokens=prompt["actual_input_tokens"],
                    input_tokens=usage["prompt_tokens"], output_tokens=usage["completion_tokens"],
                    client_ttft_ms=(text_times[0]-start)*1000, latency_ms=(end-start)*1000,
                    tpot_ms=(text_times[-1]-text_times[0])*1000/(n-1),
                    response_chunks=len(text_times), start=start, end=end)
    finally:
        if active is not None:
            with active["lock"]:
                active["now"] -= 1


def group(seed, load, config, n, prompts):
    folder = RAW / f"{config}-seed{seed}-c{load}-out{n}"
    folder.mkdir()
    order = prompts[:]
    random.Random(seed).shuffle(order)
    warmups = [ask(order[i], n) for i in (0, 1)]
    write(folder / "warmup.json", warmups)
    write(folder / "planned-order.json", [q["question_id"] for q in order])
    a = counters(metric_snapshot(folder / "engine-before.prom"))
    gate = Barrier(load)
    active = {"lock": Lock(), "now": 0, "peak": 0}
    rows = []
    with (folder / "requests.jsonl").open("x", encoding="utf-8") as stream:
        with gpu_watch(folder / "gpu.jsonl"):
            with concurrent.futures.ThreadPoolExecutor(max_workers=load) as pool:
                jobs = [pool.submit(ask, q, n, gate if i < load else None, active) for i,q in enumerate(order)]
                for job in concurrent.futures.as_completed(jobs):
                    row = job.result()
                    rows.append(row)
                    stream.write(json.dumps(row) + "\n")
                    stream.flush()
    b = counters(metric_snapshot(folder / "engine-after.prom"))

    def diff(m):
        name = "vllm:"+m
        return b[name]-a[name] if name in b and name in a else None

    count = len(prompts)
    if diff("request_success_total") != count or diff("generation_tokens_total") != count*n or active["peak"] != load:
        raise RuntimeError(f"Model isolation or peak concurrency failed for {folder.name}")
    if diff("prompt_tokens_total") != sum(r["input_tokens"] for r in rows):
        raise RuntimeError("Model-side prompt count differs from client")
    intervals = diff("time_per_output_token_seconds_count")
    expected = count*(n-1)
    itl_sum = diff("time_per_output_token_seconds_sum")
    itl = itl_sum*1000/intervals if intervals == expected and itl_sum is not None else None
    elapsed = max(r["end"] for r in rows)-min(r["start"] for r in rows)
    gpu = [json.loads(line) for line in (folder / "gpu.jsonl").read_text(encoding="utf-8").splitlines() if line]
    result = dict(seed=seed, concurrency=load, mode=config, requested_output=n, success=count, label=folder.name,
                  actual_peak=active["peak"], wall_seconds=elapsed, output_throughput=count*n/elapsed,
                  client_tpot_ms=mean(r["tpot_ms"] for r in rows),
                  client_tpot_p95_ms=percentile([r["tpot_ms"] for r in rows], .95),
                  client_ttft_p95_ms=percentile([r["client_ttft_ms"] for r in rows], .95),
                  full_p95_ms=percentile([r["latency_ms"] for r in rows], .95),
                  engine_itl_ms=itl, interval_samples=intervals, expected_intervals=expected,
                  gpu_peak_mib=max((int(g["used_mib"]) for g in gpu if g["used_mib"].isdigit()), default=None))
    write(folder / "summary.json", result)
    print(f"{folder.name}: {count} valid, TPOT {result['client_tpot_ms']:.2f} ms, "
          f"output {result['output_throughput']:.1f} tok/s", flush=True)
    return result


def start(config, label):
    script = ROOT / "scripts" / ("m2_serve_eager.sh" if config == "eager" else "m2_serve_graph.sh")
    out = RAW / "startup" / f"{label}.log"
    env = {**os.environ, "MAX_NUM_SEQS": "8", "MAX_NUM_BATCHED_TOKENS": "1024",
           "GPU_MEMORY_UTILIZATION": "0.65", "PREFIX_CACHING": "0", "CHUNKED_PREFILL": "1", "VLLM_USE_V1": "1"}
    with out.open("w", encoding="utf-8") as log:
        code = subprocess.run(["bash", str(script)], env=env, stdout=log, stderr=subprocess.STDOUT, timeout=210)
    if code.returncode:
        failure = docker("exec", CONTAINER, "cat", "/opt/rag-qwen/qwen-server.log")
        (RAW / "startup" / f"{label}-full-failure.log").write_text(failure, encoding="utf-8")
        return {"supported": False, "reason": "model startup did not reach readiness", "log": out.name}
    raw = docker("exec", CONTAINER, "cat", "/opt/rag-qwen/qwen-server.log")
    engine = RAW / "startup" / f"{label}-engine.log"
    engine.write_text(raw, encoding="utf-8")
    initial = next((line for line in raw.splitlines() if "Initializing a V1 LLM engine" in line), "")
    frozen = all(key in initial for key in ("dtype=torch.float16", "enable_prefix_caching=False",
                                            "chunked_prefill_enabled=True", "max_seq_len=4096"))
    graph_lines = [line for line in raw.splitlines() if re.search(
        r"cuda\s*graph|cudagraph|Graph capturing", line, re.I) and "Namespace(" not in line]
    captured = any(re.search(r"(graph capturing finished|captur(?:e|ing).*graph.*(?:finished|completed))", line, re.I)
                   for line in graph_lines)
    supported = frozen and f"enforce_eager={config == 'eager'}" in initial and (config == "eager" or captured)
    outcome = {"supported": supported, "mode": config, "log": engine.name,
               "graph_captured": captured, "relevant_startup_lines": graph_lines}
    if not supported:
        outcome["reason"] = "Frozen V1 settings or successful graph capture not verified"
    return outcome


def main():
    recovering = os.environ.get("M2_GRAPH_ONLY") == "1"
    if not recovering:
        RAW.mkdir(exist_ok=False)
        (RAW / "startup").mkdir()
    src = PROMPTS.read_bytes()
    source = [json.loads(line) for line in src.splitlines() if line]
    middle = median(r["actual_input_tokens"] for r in source)
    prompts = sorted(source, key=lambda r: (abs(r["actual_input_tokens"]-middle), r["question_id"]))[:24]
    write(RAW / ("recovery-plan.json" if recovering else "plan.json"), {"prompt_source_sha256": hashlib.sha256(src).hexdigest(),
                              "selection": "nearest 24 real inputs to the 100-prompt input-token median",
                              "selected": [{"id": p["question_id"], "tokens": p["actual_input_tokens"]} for p in prompts],
                              "schedule": LAYOUT, "lengths": LENGTHS, "ignore_eos": True,
                              "fixed": {"prefix_cache": False, "chunked": True, "seqs": 8, "batch": 1024,
                                        "max_model_len": 4096, "memory": 0.65, "dtype": "half"}})
    if recovering:
        original = json.loads((REPORT / "M2-分组结果.json").read_text(encoding="utf-8"))
        results = [g for g in original["groups"] if g["mode"] == "eager"]
        startup = {"eager": original["startup"]["eager"]}
    else:
        results, startup = [], {}
    live = None
    for seed, loads, modes in LAYOUT:
        for mode in (("graph",) if recovering else modes):
            if mode in startup and not startup[mode]["supported"]:
                continue
            if mode != live:
                evidence = start(mode, f"{mode}-{seed}" + ("-recovery" if recovering else ""))
                startup[mode] = evidence
                write(RAW / f"preflight-{mode}-{seed}.json", evidence)
                if not evidence["supported"]:
                    live = None
                    if mode == "eager":
                        raise RuntimeError("Eager baseline failed runtime verification")
                    continue
                live = mode
            for c in loads:
                for n in LENGTHS if seed == 4060 else LENGTHS[::-1]:
                    results.append(group(seed, c, mode, n, prompts))
    write(REPORT / "M2-分组结果.json", {"startup": startup, "groups": results,
                                       "formal_requests": sum(g["success"] for g in results), "graph_recovered_in_separate_block": recovering})


if __name__ == "__main__":
    main()
