import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median

from stage3_summarize import covered, correct, describe, quantile

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw"
REPORT = ROOT / "reports"
KINDS = ("precise", "fuzzy", "similar")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def samples(raw):
    counts = {}
    for line in raw.splitlines():
        if line.startswith("vllm:"):
            metric, value = line.split(maxsplit=1)
            key = metric.split("{", 1)[0]
            counts[key] = counts.get(key, 0.0) + float(value)
    return counts


def change(a, b, key):
    return b[key] - a[key] if key in a and key in b else None


def engine_stats(folder, good):
    a, b = (samples((folder / f"engine-{suffix}.prom").read_text(encoding="utf-8"))
            for suffix in ("before", "after"))
    llm_count = change(a, b, "vllm:request_success_total")
    usages = [(r.get("metadata") or {}).get("usage", {}) for r in good]
    prompt = sum(u.get("prompt_tokens", 0) for u in usages)
    completion = sum(u.get("completion_tokens", 0) for u in usages)
    attributable = (llm_count == len(good) and change(a, b, "vllm:prompt_tokens_total") == prompt
                    and change(a, b, "vllm:generation_tokens_total") == completion)
    stats = {}
    for label, metric in (("ttft", "time_to_first_token_seconds"), ("queue", "request_queue_time_seconds"),
                          ("prefill", "request_prefill_time_seconds"), ("decode", "request_decode_time_seconds"),
                          ("itl", "time_per_output_token_seconds")):
        n = change(a, b, f"vllm:{metric}_count")
        value = change(a, b, f"vllm:{metric}_sum")
        stats[label] = {"n": n, "mean_ms": 1000*value/n if attributable and n and value is not None else None}
    return {"requests": llm_count, "attributable": attributable, "prompt_tokens": prompt,
            "completion_tokens": completion, **stats}


def client_prep(row):
    return 1000*(row["dify_start_monotonic"]-row["start_monotonic"])


def resource_stats(folder):
    sampler = rows(folder / "resources.jsonl")
    numeric = {}
    for key in ("gpu_percent", "used_mib", "free_mib", "temperature_c", "power_w"):
        values = []
        for row in sampler:
            try:
                values.append(float(row.get(key, "")))
            except ValueError:
                pass
        numeric[key] = {"n": len(values), "mean": mean(values) if values else None,
                        "min": min(values) if values else None, "max": max(values) if values else None}
    cpu = [row["cpu_ticks"] for row in sampler if "cpu_ticks" in row]
    if len(cpu) > 1:
        delta = [v-w for v,w in zip(cpu[-1][:8], cpu[0][:8])]
        total = sum(delta)
        numeric["wsl_cpu_percent"] = 100*(total-delta[3]-delta[4])/total if total else None
    return numeric


def main():
    complete = read(RAW / "complete.json")
    assert complete["formal_requests"] == 600 and complete["groups"] == 6 and complete["temporary_keys_removed"]
    schedule = read(RAW / "schedule.json")["blocks"]
    env = read(RAW / "environment.json")
    startup = (RAW / "engine-startup.log").read_text(encoding="utf-8")
    execution = [line for line in startup.splitlines() if
                 any(key in line.lower() for key in ("attention backend", "flash attention", "torch.float16", "cudagraph"))]
    prompts, question_sets, contexts, groups, seen_conversations = {}, {}, {}, {}, set()
    for seed, load in schedule:
        label = f"seed{seed}-c{load}"
        folder = RAW / label
        records = rows(folder / "requests/requests.jsonl")
        manifest = read(folder / "requests/manifest.json")
        ids = {r["question_id"] for r in records}
        assert len(ids) == len(records) == manifest["planned"] == 100
        assert manifest["worker_concurrency"] == [6] and manifest["actual_peak"] == load
        assert manifest["question_order"] == question_sets.setdefault(seed, manifest["question_order"])
        categorized = Counter(r["question_type"] for r in records)
        assert categorized == {"precise": 45, "fuzzy": 45, "similar": 10}
        good = [r for r in records if r["success"]]
        assert all(r["request_did_not_include_conversation_id"] and r["eof_ms"] is not None for r in good)
        for r in good:
            assert r["conversation_id"] and r["conversation_id"] not in seen_conversations
            seen_conversations.add(r["conversation_id"])
            t = r["trace"]
            assert t["rewrite_calls"] == t["rerank_calls"] == 0 and t["vector_calls"] == 1
            assert len(r["ordered_segments"]) <= 8
            qid = r["question_id"]
            contexts.setdefault(qid, set()).add(t["context_sha256"])
            obs = r.get("llm_observation") or {}
            p = obs.get("prompts")
            if p and not obs.get("process_data_truncated"):
                payload = [{"role": m["role"], "content": m["text"]} for m in p]
                digest = hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
                existing = prompts.setdefault(qid, {})
                existing.setdefault(digest, {"question_id": qid, "question_type": r["question_type"],
                                             "captured_from": label, "prompt_sha256": digest,
                                             "messages": payload,
                                             "actual_input_tokens": r["metadata"]["usage"]["prompt_tokens"]})
        window = max(r["end_monotonic"] for r in records) - min(r["start_monotonic"] for r in records)
        stats = {kind: describe([r for r in records if r["question_type"] == kind]) for kind in KINDS}
        stats["all"] = describe(records)
        stats["all"]["p99"] = quantile([r["complete_ms"] for r in good], 0.99)
        stats["precise"]["p99"] = quantile([r["complete_ms"] for r in good if r["question_type"] == "precise"], 0.99)
        stats["engine"] = engine_stats(folder, good)
        stats["client"] = {
            "ttft_mean_ms": mean(r["first_text_ms"] for r in good),
            "outside_dify_mean_ms": mean(client_prep(r) for r in good),
            "dify_send_to_workflow_event_mean_ms": mean(
                r["workflow_started_ms"]-client_prep(r) for r in good if r["workflow_started_ms"] is not None),
            "workflow_event_to_first_text_mean_ms": mean(
                r["workflow_started_to_first_text_ms"] for r in good if r["workflow_started_to_first_text_ms"] is not None),
            "request_tpot_mean_ms": mean((r["last_text_ms"]-r["first_text_ms"]) /
                                         (r["metadata"]["usage"]["completion_tokens"]-1) for r in good
                                         if r["metadata"]["usage"]["completion_tokens"] > 1),
        }
        stats["resources"] = resource_stats(folder)
        stats["rps"] = len(good)/window
        stats["output_tps"] = stats["engine"]["completion_tokens"]/window
        stats["qat"] = sum(correct(r) and covered(r) and r["complete_ms"] <= 20000 for r in records)/window
        stats["slo"] = (len(good) >= 95 and stats["all"]["p95"] <= 20)
        stats["captures"] = sum(bool((r.get("llm_observation") or {}).get("prompts")) for r in good)
        groups[label] = stats
    qualified = [next(iter(v.values())) for qid,v in sorted(prompts.items()) if len(v) == 1 and len(contexts[qid]) == 1]
    with (REPORT / "真实Prompt-后续直连回放.jsonl").open("w", encoding="utf-8") as f:
        for q in qualified:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    totals = {}
    for c in (10, 20):
        g = [x for k,x in groups.items() if k.endswith(f"-c{c}")]
        totals[c] = {"exact_p95": median(x["precise"]["p95"] for x in g),
                     "overall_p95": median(x["all"]["p95"] for x in g),
                     "correct": {k: sum(x[k]["correct"] for x in g) for k in KINDS},
                     "requests_succeeded": sum(x["all"]["success"] for x in g),
                     "rps": median(x["rps"] for x in g),
                     "output_tps": median(x["output_tps"] for x in g),
                     "engine_attributed": all(x["engine"]["attributable"] for x in g),
                     "engine_ttft_ms": median(x["engine"]["ttft"]["mean_ms"] for x in g),
                     "engine_prefill_ms": median(x["engine"]["prefill"]["mean_ms"] for x in g),
                     "engine_decode_ms": median(x["engine"]["decode"]["mean_ms"] for x in g),
                     "engine_queue_ms": median(x["engine"]["queue"]["mean_ms"] for x in g),
                     "engine_itl_ms": median(x["engine"]["itl"]["mean_ms"] for x in g),
                     "client_ttft_ms": median(x["client"]["ttft_mean_ms"] for x in g),
                     "dify_start_gap_ms": median(x["client"]["dify_send_to_workflow_event_mean_ms"] for x in g),
                     "client_tpot_ms": median(x["client"]["request_tpot_mean_ms"] for x in g),
                     "peak_gpu_mib": max(x["resources"]["used_mib"]["max"] for x in g),
                     "all_slo": all(x["slo"] for x in g)}
    result = {"captured_stable_prompts": len(qualified), "question_context_hash_variants": {k:len(v) for k,v in contexts.items()},
              "engine_startup_excerpt": execution, "by_concurrency": totals, "groups": groups}
    (REPORT / "M0-详细统计.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"stable_prompts": len(qualified), "vllm": env["vllm"], "by_concurrency": totals},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
