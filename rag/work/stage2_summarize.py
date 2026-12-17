import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import median

from stage2_run import HISTORY, rows

ROOT = Path(__file__).parent
TYPES = ("fuzzy", "precise", "similar")


def covered(row, phase):
    return all(item[phase] for item in row["evidence"])


def describe(group):
    return {
        "n": len(group),
        "recall_quotes": sum(bool(item["recall"]) for row in group for item in row["evidence"]),
        "context_quotes": sum(bool(item["context"]) for row in group for item in row["evidence"]),
        "quotes": sum(len(row["evidence"]) for row in group),
        "recall_covered": sum(covered(row, "recall") for row in group),
        "context_covered": sum(covered(row, "context") for row in group),
        "context_document_recall": round(sum(row["document_hits"]["context"] / row["document_target_count"]
                                             for row in group) / len(group), 4),
        "retrieval_median_ms": round(median(row["recall_ms"] for row in group), 2),
        "rerank_median_ms": round(median(row["rerank_ms"] for row in group), 2),
        "retrieval_and_rerank_median_ms": round(median(row["recall_ms"] + row["rerank_ms"] for row in group), 2),
        "context_chars_median": median(row["context_chars"] for row in group),
    }


def compare(before, after):
    def signature(row):
        return [set(branch["segment_ids"]) for branch in row["branches"]]

    outcome = {}
    for kind in TYPES:
        pairs = [(row, after[qid]) for qid, row in before.items() if row["type"] == kind]
        outcome[kind] = {
            "changed_candidate_sets": sum(signature(a) != signature(b) for a, b in pairs),
            "gained_context_questions": [b["question_id"] for a, b in pairs
                                        if not covered(a, "context") and covered(b, "context")],
            "lost_context_questions": [b["question_id"] for a, b in pairs
                                       if covered(a, "context") and not covered(b, "context")],
        }
    return outcome


def complete_log(tag):
    logs = rows(ROOT / f"stage2-{tag}.jsonl")
    if logs[-1] != {"kind": "complete", "question_count": 80, "unchanged_dataset": True}:
        raise ValueError(f"Incomplete run: {tag}")
    return [row for row in logs if row["kind"] == "result"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.tag == "index-comparison":
        base = [{**row, "shape": "320-32"} for row in complete_log("methods") if row["method"] == "semantic"]
        alternative = [{**row, "shape": "512-64"} for row in complete_log("indexes")]
        results = base + alternative
    else:
        results = complete_log(args.tag)
    history = {row["question_id"]: row["semantic_direct"]["ordered_segments"] for row in rows(
        HISTORY / "run-02/replay/candidate-seed4060-c10/requests.jsonl")}
    arms = {}
    for row in results:
        arm = arms.setdefault(row["method"] + "/" + row["shape"], {})
        if row["question_id"] in arm:
            raise ValueError("Repeated request within arm")
        arm[row["question_id"]] = row
    if any(len(arm) != 80 for arm in arms.values()) or any(set(arm) != set(next(iter(arms.values())))
                                                        for arm in arms.values()):
        raise ValueError("Arms must evaluate the same 80 questions")
    summary = {"arms": {}, "comparisons": {},
               "backend_calls": dict(Counter((name) for row in results if row["shape"] == "base"
                                            for branch in row["branches"] for name, count in branch["backend"].items()
                                            for _ in range(count)))}
    for name, arm in arms.items():
        summary["arms"][name] = {kind: describe([row for row in arm.values() if row["type"] == kind])
                                 for kind in TYPES}
        if set(arms) == {"semantic/base", "hybrid/base"}:
            summary["arms"][name]["historical_order_match"] = sum(
                row["final_ids"] == [segment["segment_id"] for segment in history[qid]]
                for qid, row in arm.items())
    baseline = next(iter(arms))
    for name, arm in arms.items():
        if name != baseline:
            summary["comparisons"][baseline + " → " + name] = compare(arms[baseline], arm)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.output:
        with args.output.open("w", newline="", encoding="utf-8-sig") as output:
            writer = csv.writer(output)
            writer.writerow(["method", "variant", "question_id", "type", "fact_id", "parent_question_id",
                             "gold_line", "gold_document", "candidate_hit", "fused_hit", "rerank_input_hit",
                             "context_hit", "final_best_rank", "retrieval_ms", "rerank_ms", "context_chars"])
            for row in results:
                for quote in row["evidence"]:
                    writer.writerow([row["method"], row["shape"], row["question_id"], row["type"],
                                     row["fact_id"], row["parent_question_id"], quote["line"], quote["document_id"],
                                     *[int(bool(quote[stage])) for stage in ("recall", "fused", "rerank_input", "context")],
                                     min((match["rank"] for match in quote["context"]), default=""),
                                     round(row["recall_ms"], 2), round(row["rerank_ms"], 2), row["context_chars"]])


if __name__ == "__main__":
    main()
