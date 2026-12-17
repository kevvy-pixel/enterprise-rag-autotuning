import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).parent
TYPES = ("fuzzy", "precise", "similar")


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def quantile(values, q):
    ordered = sorted(values)
    if not ordered:
        return None
    position = (len(ordered) - 1) * q
    lo, hi = math.floor(position), math.ceil(position)
    return (ordered[lo] + (position-lo) * (ordered[hi]-ordered[lo])) / 1000


def correct(row):
    return row["success"] and row["score"]["answer_fields_correct"]


def covered(row):
    return row["success"] and row["score"]["evidence_covered"]


def describe(group):
    success = [row for row in group if row["success"]]
    return {
        "n": len(group), "success": len(success),
        "correct": sum(correct(row) for row in group), "full_evidence": sum(covered(row) for row in group),
        "p50": quantile([row["complete_ms"] for row in success], 0.5),
        "p95": quantile([row["complete_ms"] for row in success], 0.95),
        "ttft_p95": quantile([row["first_text_ms"] for row in success if row["first_text_ms"] is not None], 0.95),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--extra", action="append", default=[])
    args = parser.parse_args()
    folder = ROOT / args.tag
    manifest = json.loads((folder / "complete.json").read_text(encoding="utf-8"))
    expected = next(iter(manifest["arms"]))
    expected_manifest = json.loads((folder / expected / "manifest.json").read_text(encoding="utf-8"))
    expected_order = expected_manifest["question_order"]
    results = {}
    arm_folders = {arm: folder for arm in manifest["arms"]}
    for name in args.extra:
        extra = ROOT / name
        extra_manifest = json.loads((extra / "complete.json").read_text(encoding="utf-8"))
        for arm in extra_manifest["arms"]:
            if arm in arm_folders:
                raise ValueError(f"Repeated arm: {arm}")
            arm_folders[arm] = extra
    for arm, run in arm_folders.items():
        group = rows(run / arm / "requests.jsonl")
        state = json.loads((run / arm / "manifest.json").read_text(encoding="utf-8"))
        assert len(group) == state["planned"] == 80
        assert len({row["question_id"] for row in group}) == 80
        assert set(row["question_id"] for row in group) == set(expected_order)
        assert state["question_order"] == expected_order and state["worker_concurrency"] == [6]
        assert state["actual_peak"] == state["requested_concurrency"] == 10
        assert dict(Counter(row["question_type"] for row in group)) == {"fuzzy": 36, "precise": 36, "similar": 8}
        assert sum(row["success"] for row in group) == state["distinct_conversations"]
        results[arm] = group
    base = {row["question_id"]: row for row in results["B1"]}
    anchor = {row["question_id"]: row for row in results["C8_candidate"]}
    summary = {}
    fingerprints = {arm: {row["question_id"]: row["trace"] for row in group} for arm, group in results.items()}
    for arm, group in results.items():
        window = max(row["end_monotonic"] for row in group)-min(row["start_monotonic"] for row in group)
        valid = sum(correct(row) and covered(row) and row["complete_ms"] <= 20000 for row in group)
        whole = describe(group)
        paired = {}
        for name, reference in (("B1", base), ("C8_candidate", anchor)):
            by_type = {}
            for kind in TYPES:
                pairs = [(reference[row["question_id"]], row) for row in group if row["question_type"] == kind]
                by_type[kind] = {"gained": [b["question_id"] for a, b in pairs if not correct(a) and correct(b)],
                                 "lost": [b["question_id"] for a, b in pairs if correct(a) and not correct(b)]}
            paired[name] = by_type
        trace = [row["trace"] for row in group if row["trace"] is not None]
        summary[arm] = {
            "overall": whole, **{kind: describe([row for row in group if row["question_type"] == kind]) for kind in TYPES},
            "window_seconds": window, "rps": whole["success"] / window, "qat": valid / window, "valid": valid,
            "failure_rate": 1 - whole["success"] / len(group),
            "slo_passed": whole["p95"] is not None and whole["p95"] <= 20 and len(group)-whole["success"] <= 4,
            "rewrite_calls": sum(item["rewrite_calls"] for item in trace),
            "rerank_calls": sum(item["rerank_calls"] for item in trace),
            "vector_calls": sum(item["vector_calls"] for item in trace),
            "rewrite_fallbacks": sum(item["fallback_single_query"] for item in trace),
            "query_lists_equal_to_candidate": sum(item is not None and item["queries"] == fingerprints["C8_candidate"][qid]["queries"]
                                                 for qid, item in fingerprints[arm].items()),
            "paired_accuracy_changes": paired,
        }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8-sig") as output:
            writer = csv.writer(output)
            writer.writerow(["configuration", "question_id", "type", "success", "answer_correct",
                             "evidence_covered", "end_to_end_ms", "ttft_ms",
                             "rewrite_calls", "retrieval_calls", "rerank_calls", "failure_stage"])
            for arm, group in results.items():
                for row in sorted(group, key=lambda item: item["question_id"]):
                    trace = row["trace"] or {}
                    writer.writerow([arm, row["question_id"], row["question_type"], row["success"], correct(row),
                                     covered(row), round(row["complete_ms"], 2),
                                     round(row["first_text_ms"], 2) if row["first_text_ms"] is not None else "",
                                     trace.get("rewrite_calls", 0), trace.get("vector_calls", ""), trace.get("rerank_calls", 0),
                                     row.get("failure_stage")])


if __name__ == "__main__":
    main()
