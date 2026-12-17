import argparse
import hashlib
import json
from pathlib import Path

from dify_lab import load_jsonl, utc_now, write_json


def close(left, right, tolerance=0.001):
    return left is not None and right is not None and abs(left - right) <= tolerance


def semantic_overlap(records):
    intervals = [
        (row["semantic_direct"]["semantic_start_monotonic"], row["semantic_direct"]["semantic_end_monotonic"])
        for row in records if row.get("semantic_direct", {}).get("semantic_start_monotonic") is not None
    ]
    points = []
    for started, ended in intervals:
        points.append((started, 1))
        points.append((ended, -1))
    active = 0
    peak = 0
    for _, delta in sorted(points, key=lambda point: (point[0], point[1])):
        active += delta
        peak = max(peak, active)
    return peak


def candidate_record_audit(record, score):
    raw = record.get("semantic_direct") or {}
    request_context = (record.get("request_body", {}).get("inputs") or {}).get("retrieved_context")
    trace_context = raw.get("context")
    started = record.get("start_monotonic")
    ended = record.get("end_monotonic")
    dify_started = record.get("dify_start_monotonic")
    checks = {
        "request_success": record.get("success") is True,
        "dify_sent": record.get("dify_sent") is True,
        "semantic_success": raw.get("success") is True,
        "one_rewrite": raw.get("rewrite_calls") == 1 and record.get("rewrite_calls") == 1,
        "rewrite_response_present": bool((raw.get("rewrite_response") or {}).get("id")),
        "semantic_request_id_linked": record.get("semantic_request_id") == raw.get("request_id") and bool(raw.get("request_id")),
        "same_context_for_dify_and_trace": request_context is not None and request_context == trace_context,
        "context_hash_matches": bool(trace_context) and record.get("semantic_context_sha256") == raw.get("context_sha256") == hashlib.sha256(trace_context.encode()).hexdigest(),
        "same_ordered_evidence": record.get("ordered_segments") == raw.get("ordered_segments"),
        "score_uses_same_evidence": bool(score) and score.get("returned_document_ids") == [row.get("document_id") for row in raw.get("ordered_segments", [])],
        "end_to_end_recomputed": close(record.get("complete_ms"), (ended - started) * 1000 if started is not None and ended is not None else None),
        "semantic_elapsed_recomputed": close(raw.get("semantic_complete_ms"), (raw.get("semantic_end_monotonic") - raw.get("semantic_start_monotonic")) * 1000 if raw.get("semantic_start_monotonic") is not None and raw.get("semantic_end_monotonic") is not None else None),
        "dify_elapsed_recomputed": close(record.get("dify_complete_ms"), (ended - dify_started) * 1000 if ended is not None and dify_started is not None else None),
        "shared_absolute_deadline": record.get("deadline_monotonic") == raw.get("deadline_monotonic"),
        "semantic_inside_request": started is not None and ended is not None and started <= raw.get("semantic_start_monotonic", -1) <= raw.get("semantic_end_monotonic", -1) <= ended,
        "dify_inside_request": dify_started is not None and raw.get("semantic_end_monotonic", float("inf")) <= dify_started <= ended,
        "ttft_from_request_start": close(record.get("first_text_ms"), (record.get("timestamps_ms") or {}).get("first_text")),
    }
    if dify_started is not None and record.get("dify_first_text_ms") is not None:
        checks["dify_ttft_diagnostic"] = close(
            record.get("dify_first_text_ms"),
            record["first_text_ms"] - (dify_started - started) * 1000,
        )
    return checks


def audit_candidate_group(folder, expected_questions, expected_engine_requests, require_concurrency=None, gateway_health=None):
    folder = Path(folder)
    records = load_jsonl(folder / "requests.jsonl")
    scores = {row["question_id"]: row for row in load_jsonl(folder / "scores.jsonl")}
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    slo = json.loads((folder / "acceptance.json").read_text(encoding="utf-8"))
    violations = []
    rows = []
    for record in records:
        checks = candidate_record_audit(record, scores.get(record["question_id"]))
        failed = [name for name, passed in checks.items() if not passed]
        violations.extend(f"{record['question_id']}:{name}" for name in failed)
        rows.append({
            "question_id": record["question_id"],
            "request_id": record["request_id"],
            "semantic_request_id": record.get("semantic_request_id"),
            "rewrite_response_id": (record.get("semantic_direct", {}).get("rewrite_response") or {}).get("id"),
            "context_sha256": record.get("semantic_context_sha256"),
            "start_monotonic": record.get("start_monotonic"),
            "end_monotonic": record.get("end_monotonic"),
            "recomputed_complete_ms": (record["end_monotonic"] - record["start_monotonic"]) * 1000,
            "checks": checks,
            "violations": failed,
        })
    if len(records) != expected_questions:
        violations.append("group:question_count")
    if len({row["question_id"] for row in records}) != len(records):
        violations.append("group:duplicate_questions")
    semantic_ids = [row.get("semantic_request_id") for row in records]
    if len(set(semantic_ids)) != len(semantic_ids):
        violations.append("group:duplicate_semantic_request_ids")
    rewrite_ids = [row["rewrite_response_id"] for row in rows]
    if len(set(rewrite_ids)) != len(rewrite_ids):
        violations.append("group:duplicate_rewrite_response_ids")
    engine_requests = summary["vllm_interval"]["e2e"]["engine_requests"]
    if engine_requests != expected_engine_requests:
        violations.append(f"group:vllm_engine_requests_expected_{expected_engine_requests}_actual_{engine_requests}")
    if not summary.get("sample_complete"):
        violations.append("group:sample_incomplete:" + ",".join(summary.get("sample_violations", [])))
    if require_concurrency is not None:
        if summary.get("actual_peak_in_flight") != require_concurrency:
            violations.append("group:client_concurrency_not_demonstrated")
        overlap = semantic_overlap(records)
        if overlap < min(2, require_concurrency):
            violations.append("group:semantic_overlap_not_demonstrated")
    else:
        overlap = semantic_overlap(records)
    if gateway_health is not None and gateway_health.get("peak", 0) < min(2, require_concurrency or 2):
        violations.append("group:gateway_concurrency_not_demonstrated")
    result = {
        "captured_at": utc_now(),
        "folder": str(folder),
        "expected_questions": expected_questions,
        "expected_vllm_engine_requests": expected_engine_requests,
        "actual_vllm_engine_requests": engine_requests,
        "actual_peak_in_flight": summary.get("actual_peak_in_flight"),
        "semantic_peak_overlap": overlap,
        "gateway_health": gateway_health,
        "run_finished": summary.get("run_finished"),
        "sample_complete": summary.get("sample_complete"),
        "slo_feasible": slo.get("feasible"),
        "records": rows,
        "violations": violations,
        "passed": not violations,
    }
    write_json(folder / "raw-audit.json", result)
    return result


def audit_semantic_failure_group(folder, expected_engine_requests=1):
    folder = Path(folder)
    records = load_jsonl(folder / "requests.jsonl")
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    violations = []
    if len(records) != 1:
        violations.append("expected_exactly_one_record")
    checks = {}
    record = records[0]
    raw = record.get("semantic_direct") or {}
    started = record["start_monotonic"]
    ended = record["end_monotonic"]
    checks = {
        "logical_request_recorded": record.get("sent") is True,
        "request_failed": record.get("success") is False,
        "semantic_failed": raw.get("success") is False,
        "failure_stage_semantic": record.get("failure_stage") == "semantic",
        "dify_not_sent": record.get("dify_sent") is False and record.get("http_status") is None,
        "empty_context_not_sent": "retrieved_context" not in (record.get("request_body", {}).get("inputs") or {}),
        "one_rewrite_attempt": raw.get("rewrite_calls") == 1,
        "end_to_end_recomputed": close(record.get("complete_ms"), (ended - started) * 1000),
        "semantic_elapsed_recomputed": close(raw.get("semantic_complete_ms"), (raw.get("semantic_end_monotonic") - raw.get("semantic_start_monotonic")) * 1000),
        "shared_absolute_deadline": record.get("deadline_monotonic") == raw.get("deadline_monotonic"),
        "summary_failed": summary.get("failed") == 1 and summary.get("succeeded") == 0,
        "no_unsent": summary.get("unsent") == 0,
    }
    violations.extend(name for name, passed in checks.items() if not passed)
    engine_requests = summary["vllm_interval"]["e2e"]["engine_requests"]
    if engine_requests != expected_engine_requests:
        violations.append(f"vllm_engine_requests_expected_{expected_engine_requests}_actual_{engine_requests}")
    result = {
        "captured_at": utc_now(),
        "folder": str(folder),
        "question_id": record["question_id"],
        "failure_reason": record.get("failure_reason"),
        "checks": checks,
        "actual_vllm_engine_requests": engine_requests,
        "expected_vllm_engine_requests": expected_engine_requests,
        "violations": violations,
        "passed": not violations,
    }
    write_json(folder / "raw-audit.json", result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--questions", type=int, required=True)
    parser.add_argument("--engine-requests", type=int, required=True)
    parser.add_argument("--concurrency", type=int)
    args = parser.parse_args()
    result = audit_candidate_group(args.folder, args.questions, args.engine_requests, args.concurrency)
    print(json.dumps({key: value for key, value in result.items() if key != "records"}, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
