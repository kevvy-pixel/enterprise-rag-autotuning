import hashlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path
from statistics import mean
from urllib.request import urlopen

from stage3_run import (OnlineRuntime, SemanticClient, create_keys, dump, remove_keys,
                        run_group, utc_now, worker_concurrency)
from stage4_run import DATA, SHA

ROOT = Path(__file__).parent
OUT = ROOT.parent / "outputs"
CONCURRENCY = 20
HOST = "http://127.0.0.1:8000"


def prometheus():
    with urlopen(HOST + "/metrics", timeout=10) as stream:
        return stream.read().decode()


def counters(raw):
    totals = {}
    for line in raw.splitlines():
        if not line.startswith("vllm:"):
            continue
        key, number = line.split(maxsplit=1)
        name = key.split("{")[0]
        totals[name] = totals.get(name, 0) + float(number)
    return totals


def avg(values, scale=1.0):
    if not values:
        return "无"
    return round(mean(values) * scale, 4)


def report(output, rows, before, after):
    a, b = counters(before), counters(after)

    def delta(name):
        return b[name] - a[name] if name in a and name in b else None

    window = max(r["end_monotonic"] for r in rows) - min(r["start_monotonic"] for r in rows)
    good = [r for r in rows if r["success"]]
    usage = [(r.get("metadata") or {}).get("usage") or {} for r in good]
    prompt = [u["prompt_tokens"] for u in usage if isinstance(u.get("prompt_tokens"), int)]
    output_tokens = [u["completion_tokens"] for u in usage if isinstance(u.get("completion_tokens"), int)]
    generation_n = delta("vllm:request_success_total")
    engine_exclusive = generation_n == len(rows) == len(good)
    for sums, kind in ((prompt, "prompt_tokens"), (output_tokens, "generation_tokens")):
        if not len(sums) == len(good) or delta(f"vllm:{kind}_total") != sum(sums):
            engine_exclusive = False

    def engine_mean(*names):
        if engine_exclusive:
            for name in names:
                total, n = delta("vllm:" + name + "_sum"), delta("vllm:" + name + "_count")
                if total is not None and n is not None and n > 0:
                    return round(1000*total/n, 4)
        return "无"

    def tokens_per_second(samples):
        return round(sum(samples)/window, 4) if len(samples) == len(good) and samples else "无"

    ttft = [r["first_text_ms"] for r in good if r["first_text_ms"] is not None]
    request_tpot = [
        (r["last_text_ms"] - r["first_text_ms"]) / (u["completion_tokens"] - 1)
        for r, u in zip(good, usage)
        if isinstance(u.get("completion_tokens"), int) and u["completion_tokens"] > 1
        and r["first_text_ms"] is not None and r["last_text_ms"] is not None
    ]
    itl = engine_mean("inter_token_latency_seconds")
    if itl == "无" and delta("vllm:time_per_output_token_seconds_count") == sum(output_tokens) - len(good):
        itl = engine_mean("time_per_output_token_seconds")
    metrics = {
        "Test Duration (s)": round(window, 4),
        "Concurrency": CONCURRENCY,
        "Request Rate (req/s)": -1.0,
        "Total Requests": len(rows),
        "Success Requests": len(good),
        "Failed Requests": len(rows) - len(good),
        "Stream Requests": sum(bool(r.get("request_body", {}).get("response_mode") == "streaming") for r in rows),
        "Non-Stream Requests": sum(bool(r.get("request_body", {}).get("response_mode") == "blocking") for r in rows),
        "Req Throughput (req/s)": round(len(good)/window, 4),
        "Avg Latency (s)": avg([r["complete_ms"] for r in good], .001),
        "Avg Input Tokens": avg(prompt),
        "Output Throughput (tok/s)": tokens_per_second(output_tokens),
        "Total Throughput (tok/s)": round((sum(prompt)+sum(output_tokens))/window, 4)
                                       if len(prompt) == len(output_tokens) == len(good) and good else "无",
        "Avg TTFT (ms)": avg(ttft),
        "Avg TPOT (ms)": avg(request_tpot),
        "Avg ITL (ms)": itl,
        "Avg Output Tokens": avg(output_tokens),
        "Input Throughput (tok/s)": tokens_per_second(prompt),
        "Avg Turns/Request": 1.0,
        "KV Cache Hit Rate (%)": "无",
        "Avg First-Turn TTFT (ms)": avg(ttft),
        "Avg Subsequent-Turn TTFT (ms)": "无",
        "Avg Decoded Tok/Iter": "无",
        "Spec. Accept Rate": "无",
    }
    dump(OUT / "统一配置-100题单次回放指标.json", metrics)
    dump(output / "metric-audit.json", {"llm_success_delta": generation_n, "engine_exclusive": engine_exclusive,
                                        "input_total": sum(prompt), "output_total": sum(output_tokens),
                                        "dify_usage_samples": len(output_tokens), "ttft_samples": len(ttft)})
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)


def main():
    tag = sys.argv[1]
    output = ROOT / tag
    if worker_concurrency() != [6] or hashlib.sha256(DATA.read_bytes()).hexdigest() != SHA:
        raise RuntimeError("Worker or question-set preflight failed")
    if subprocess.check_output(["docker", "ps", "-a", "--filter", "name=^/enterprise-semantic-gateway$",
                                "--format", "{{.Names}}"], text=True).strip():
        raise RuntimeError("Pre-existing experiment gateway")
    output.mkdir(exist_ok=False)
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "*"
    all_questions = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines() if line]
    random.Random(4060).shuffle(all_questions)
    assert len({q["question_id"] for q in all_questions}) == 100
    warmup = [next(q for q in all_questions if q["question_type"] == kind)
              for kind in ("precise", "fuzzy", "similar")]
    runtime = OnlineRuntime(output)
    keys = {}
    try:
        runtime.start()
        keys = create_keys()
        client = SemanticClient(runtime.client.gateway_url, runtime.client.rerank_url, rewrite=False, rerank=False)
        token = keys["candidate"][1]
        checks = run_group(output / "warmup", warmup, "uniform", client, token, 3, phase="metrics_warmup")
        if not all(r["success"] for r in checks):
            raise RuntimeError(f"Warmup failed: {[r['failure_reason'] for r in checks if not r['success']]}")
        before = prometheus()
        (output / "vllm-before.prom").write_text(before, encoding="utf-8")
        records = run_group(output / "full", all_questions, "uniform", client, token, CONCURRENCY,
                            phase="metrics_single_replay", record_upstream_failures=True)
        after = prometheus()
        (output / "vllm-after.prom").write_text(after, encoding="utf-8")
        report(output, records, before, after)
    finally:
        try:
            if keys:
                remove_keys(keys)
        finally:
            runtime.stop()
    dump(output / "complete.json", {"ended_at": utc_now(), "temporary_keys_removed": True})


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[2] == "report":
        folder = ROOT / sys.argv[1]
        assert (folder / "complete.json").is_file()
        records = [json.loads(line) for line in
                   (folder / "full" / "requests.jsonl").read_text(encoding="utf-8").splitlines()]
        report(folder, records, *(folder.joinpath(f"vllm-{which}.prom").read_text(encoding="utf-8")
                                  for which in ("before", "after")))
    else:
        main()
