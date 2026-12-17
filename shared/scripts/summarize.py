import argparse
import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from scoring import load_jsonl, score_file

ROOT = Path(__file__).resolve().parents[1]


def percentiles(values):
    values = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    if not values:
        return {"n": 0, "p50": None, "p95": None}
    ordered = sorted(values)
    cuts = statistics.quantiles(ordered, n=100, method="inclusive") if len(ordered) > 1 else ordered * 99
    return {
        "n": len(ordered),
        "p50": round(cuts[49], 3),
        "p95": round(cuts[94], 3),
        "mean": round(statistics.mean(ordered), 3),
        "min": round(ordered[0], 3),
        "max": round(ordered[-1], 3),
    }


def mean(rows, key):
    return round(statistics.mean(float(row[key]) for row in rows), 6) if rows else None


def quality(rows):
    return {
        "questions": len(rows),
        "document_recall": mean(rows, "document_recall"),
        "document_hit_rate": mean(rows, "document_hit"),
        "mrr": mean(rows, "mrr"),
        "evidence_coverage": mean(rows, "evidence_coverage"),
        "evidence_full_rate": mean(rows, "evidence_covered"),
        "answer_accuracy": mean(rows, "answer_fields_correct"),
        "reference_answer_accuracy": mean(rows, "reference_answer_correct"),
    }


def latency(rows, key):
    return percentiles([row.get(key) for row in rows if row.get("success")])


def prometheus(path):
    values = defaultdict(float)
    if not path.is_file():
        return {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("vllm:"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        name = parts[0].split("{", 1)[0]
        if name.endswith(("_count", "_sum")) or name in {
            "vllm:num_requests_running", "vllm:num_requests_waiting", "vllm:gpu_cache_usage_perc"
        }:
            try:
                values[name] += float(parts[1])
            except ValueError:
                pass
    return values


def metric_delta(before, after, metric):
    key = "vllm:" + metric
    count_key, sum_key = key + "_count", key + "_sum"
    if count_key not in before or count_key not in after or sum_key not in before or sum_key not in after:
        return {"engine_requests": None, "mean": None}
    count = after[count_key] - before[count_key]
    amount = after[sum_key] - before[sum_key]
    return {
        "engine_requests": int(count) if count >= 0 else None,
        "mean": round(amount / count, 6) if count > 0 and amount >= 0 else None,
        "count_delta": count,
        "sum_delta": amount,
    }


def resource_summary(path):
    if not path.is_file():
        return {}
    rows = load_jsonl(path)
    result = {"samples": len(rows)}
    fields = {
        "cpu_percent": "wsl_cpu_percent",
        "memory_used_bytes": "wsl_memory_used_bytes",
        "gpu_utilization_percent": "gpu_utilization_percent",
        "gpu_memory_used_mib": "gpu_memory_used_mib",
        "vllm_running": "vllm_running",
        "vllm_waiting": "vllm_waiting",
        "vllm_kv_cache_usage": "vllm_kv_cache_usage",
    }
    for source, label in fields.items():
        values = [row[source] for row in rows if row.get(source) is not None]
        result[label] = percentiles(values)
    return result


def summarize_run(folder):
    folder = Path(folder)
    requests_path = folder / "requests.jsonl"
    scores_path = folder / "scores.jsonl"
    score_file(requests_path, ROOT / "inputs" / "questions" / "questions-100.jsonl", scores_path)
    requests = load_jsonl(requests_path)
    scores = load_jsonl(scores_path)
    manifest_path = folder / "run-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    by_type = {kind: quality([row for row in scores if row["question_type"] == kind]) for kind in ("precise", "fuzzy", "similar")}
    score_by_id = {row["question_id"]: row for row in scores}
    request_by_id = {row["question_id"]: row for row in requests}
    pairs = []
    for row in scores:
        parent_id = row.get("parent_question_id")
        if row["question_type"] != "similar" or parent_id not in score_by_id:
            continue
        parent = score_by_id[parent_id]
        child_request = request_by_id[row["question_id"]]
        parent_request = request_by_id[parent_id]
        pairs.append({
            "config_id": row["config_id"],
            "phase": row["phase"],
            "parent_question_id": parent_id,
            "similar_question_id": row["question_id"],
            "parent_type": parent["question_type"],
            "parent_document_hit": parent["document_hit"],
            "similar_document_hit": row["document_hit"],
            "parent_evidence_covered": parent["evidence_covered"],
            "similar_evidence_covered": row["evidence_covered"],
            "parent_answer_correct": parent["answer_fields_correct"],
            "similar_answer_correct": row["answer_fields_correct"],
            "document_hit_delta": float(row["document_hit"]) - float(parent["document_hit"]),
            "evidence_coverage_delta": row["evidence_coverage"] - parent["evidence_coverage"],
            "answer_accuracy_delta": float(row["answer_fields_correct"]) - float(parent["answer_fields_correct"]),
            "retrieval_delta_ms": (
                child_request["node_elapsed_ms"].get("knowledge-retrieval", 0) - parent_request["node_elapsed_ms"].get("knowledge-retrieval", 0)
                if child_request.get("success") and parent_request.get("success") else None
            ),
            "complete_delta_ms": child_request["complete_ms"] - parent_request["complete_ms"] if child_request.get("success") and parent_request.get("success") else None,
        })
    with (folder / "rewrite-pairs.jsonl").open("w", encoding="utf-8") as stream:
        for pair in pairs:
            stream.write(json.dumps(pair, ensure_ascii=False) + "\n")
    before = prometheus(folder / "vllm-before.prom")
    after = prometheus(folder / "vllm-after.prom")
    timing_anomalies = [
        {"question_id": row["question_id"], "node": node, "elapsed_ms": value}
        for row in requests if row.get("success")
        for node, value in row.get("node_elapsed_ms", {}).items()
        if value is not None and value < 0
    ]
    engine = {
        label: metric_delta(before, after, metric)
        for label, metric in {
            "queue": "request_queue_time_seconds",
            "prefill": "request_prefill_time_seconds",
            "decode": "request_decode_time_seconds",
            "ttft": "time_to_first_token_seconds",
            "e2e": "e2e_request_latency_seconds",
            "prompt_tokens": "request_prompt_tokens",
            "generation_tokens": "request_generation_tokens",
        }.items()
    }
    sent = [row for row in requests if row.get("sent")]
    successful = [row for row in sent if row.get("success")]
    starts = [row["start_monotonic"] for row in sent]
    ends = [row["end_monotonic"] for row in sent]
    window = max(ends) - min(starts) if starts and ends else None
    planned = manifest.get("planned", len(requests))
    unsent = planned - len(sent)
    id_counts = Counter(row["question_id"] for row in requests)
    duplicate_question_ids = sorted(question_id for question_id, count in id_counts.items() if count > 1)
    run_finished = bool(manifest.get("run_finished", manifest.get("status") == "completed" and len(requests) == planned))
    sample_violations = []
    if len(requests) != planned:
        sample_violations.append("record_count_mismatch")
    if unsent:
        sample_violations.append("unsent_questions")
    if duplicate_question_ids:
        sample_violations.append("duplicate_questions")
    if manifest.get("actual_peak_in_flight", 1 if requests else 0) != manifest.get("concurrency"):
        sample_violations.append("actual_peak_below_target")
    if manifest.get("stop_reason"):
        sample_violations.append("oom_or_service_stop")
    if engine["e2e"]["engine_requests"] is None:
        sample_violations.append("vllm_metrics_missing_or_reset")
    summary = {
        "config_id": requests[0]["config_id"] if requests else manifest.get("config_id"),
        "configuration": manifest.get("config"),
        "phase": requests[0]["phase"] if requests else manifest.get("phase"),
        "planned": planned,
        "records": len(requests),
        "finished_records": len(requests),
        "sent": len(sent),
        "dify_sent": sum(bool(row.get("dify_sent", row.get("sent"))) for row in requests),
        "unsent": unsent,
        "completed": len(successful),
        "succeeded": len(successful),
        "failed": len(sent) - len(successful),
        "timeouts": sum(bool(row.get("timed_out")) or row.get("error_type") in {"ReadTimeout", "ConnectTimeout", "Timeout", "HardDeadlineExceeded"} for row in sent),
        "unique_question_count": len(id_counts),
        "duplicate_question_ids": duplicate_question_ids,
        "run_finished": run_finished,
        "sample_complete": run_finished and not sample_violations,
        "sample_violations": sample_violations,
        "failure_rate": round((len(sent) - len(successful)) / len(sent), 6) if sent else None,
        "window_seconds": round(window, 6) if window is not None else None,
        "successful_rps": round(len(successful) / window, 6) if window and window > 0 else None,
        "actual_peak_in_flight": manifest.get("actual_peak_in_flight", 1 if requests else 0),
        "target_concurrency": manifest.get("concurrency"),
        "quality": quality(scores),
        "by_type": by_type,
        "response_shape": {
            "returned_items_per_request": percentiles([len(row.get("ordered_segments") or []) for row in successful]),
            "unique_documents_per_request": percentiles([len({segment.get("document_id") for segment in row.get("ordered_segments") or []}) for row in successful]),
            "note": "Dify multiple_retrieve de-duplicates by metadata.doc_id. For ordinary segments doc_id is the index_node_id, not the source document_id, so multiple segments from one source document may remain.",
        },
        "latency_ms": {
            "retrieval_node": percentiles([
                value for row in successful
                for value in [row.get("node_elapsed_ms", {}).get("knowledge-retrieval")]
                if value is not None and value >= 0
            ]),
            "retrieval_observed": percentiles([
                row["timestamps_ms"]["retrieval_finished"] - row["timestamps_ms"]["retrieval_started"]
                for row in successful
                if "retrieval_finished" in row.get("timestamps_ms", {}) and "retrieval_started" in row.get("timestamps_ms", {})
            ]),
            "workflow_start": latency(requests, "workflow_started_ms"),
            "workflow_start_to_first_text": latency(requests, "workflow_started_to_first_text_ms"),
            "first_text": latency(requests, "first_text_ms"),
            "complete": latency(requests, "complete_ms"),
            "semantic_complete": percentiles([
                row.get("semantic_direct", {}).get("semantic_complete_ms")
                for row in successful if row.get("semantic_direct")
            ]),
            "dify_first_text": latency(requests, "dify_first_text_ms"),
            "dify_complete": latency(requests, "dify_complete_ms"),
            "llm_node": percentiles([
                value for row in successful
                for value in [row.get("node_elapsed_ms", {}).get("llm")]
                if value is not None and value >= 0
            ]),
        },
        "vllm_interval": engine,
        "resources": resource_summary(folder / "resources.jsonl"),
        "timing_anomalies": timing_anomalies,
        "stop_reason": manifest.get("stop_reason"),
        "rewrite_pairs": len(pairs),
        "data_quality_flagged_questions": [row["question_id"] for row in scores if row.get("data_quality_flag")],
    }
    (folder / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (folder / "by-type.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = ["question_type"] + list(next(iter(by_type.values())).keys())
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for kind, values in by_type.items():
            writer.writerow({"question_type": kind, **values})
    return summary


def flatten(run_dir, summary):
    row = {
        "run_dir": str(run_dir),
        "config_id": summary["config_id"],
        "phase": summary["phase"],
        "concurrency": summary["target_concurrency"],
        "planned": summary["planned"],
        "sent": summary["sent"],
        "unsent": summary["unsent"],
        "completed": summary["completed"],
        "failed": summary["failed"],
        "timeouts": summary["timeouts"],
        "peak_in_flight": summary["actual_peak_in_flight"],
        "successful_rps": summary["successful_rps"],
    }
    for key, value in summary["quality"].items():
        row[key] = value
    for metric, values in summary["latency_ms"].items():
        row[f"{metric}_p50_ms"] = values["p50"]
        row[f"{metric}_p95_ms"] = values["p95"]
    for kind, values in summary["by_type"].items():
        for key, value in values.items():
            row[f"{kind}_{key}"] = value
    row["vllm_queue_mean_ms"] = summary["vllm_interval"]["queue"]["mean"] * 1000 if summary["vllm_interval"]["queue"]["mean"] is not None else None
    row["vllm_ttft_mean_ms"] = summary["vllm_interval"]["ttft"]["mean"] * 1000 if summary["vllm_interval"]["ttft"]["mean"] is not None else None
    row["stop_reason"] = summary["stop_reason"]
    return row


def summarize_tree(root, output):
    rows = []
    for summary_path in sorted(root.glob("**/summary.json")):
        if "aggregate" in summary_path.parts:
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        rows.append(flatten(summary_path.parent, summary))
    output.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        with output.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps({"runs": len(rows), "output": str(output)}, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--tree", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.tree:
        summarize_tree(args.path, args.output or args.path / "summary.csv")
    else:
        print(json.dumps(summarize_run(args.path), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
