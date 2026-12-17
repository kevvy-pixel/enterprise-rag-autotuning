import csv
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import median

from stage3_summarize import correct, covered, describe, rows
from stage4_run import DATA, balanced_schedule

WORK = Path(__file__).parent
TYPES = ("precise", "fuzzy", "similar")
ARMS = ("B1", "uniform", "oracle")


def main():
    root = WORK / sys.argv[1]
    out = Path(sys.argv[2])
    done = json.loads((root / "complete.json").read_text(encoding="utf-8"))
    assert done["groups"] == 18 and done["formal_requests"] == 1800 and done["temporary_keys_removed"]
    questions = {q["question_id"]: q for q in rows(DATA)}
    manifests, results, scorecards = {}, {}, {}
    seen_conversations = set()
    csv_rows = []
    for seed, c, order in balanced_schedule():
        for arm in order:
            tag = f"seed{seed}-c{c}-{arm}"
            manifest = json.loads((root / tag / "manifest.json").read_text(encoding="utf-8"))
            group = rows(root / tag / "requests.jsonl")
            assert len(group) == manifest["planned"] == 100
            assert set(questions) == {r["question_id"] for r in group}
            assert manifest["worker_concurrency"] == [6] and manifest["actual_peak"] == c
            assert manifest["question_order"] == manifests.setdefault((seed, c), manifest["question_order"])
            assert Counter(r["question_type"] for r in group) == {"precise": 45, "fuzzy": 45, "similar": 10}
            for r in group:
                q = questions[r["question_id"]]
                kind = questions[q["parent_question_id"]]["question_type"] if q["parent_question_id"] else q["question_type"]
                if r["success"]:
                    assert r["conversation_id"] and r["conversation_id"] not in seen_conversations
                    assert r["request_did_not_include_conversation_id"] and r["eof_ms"] is not None
                    seen_conversations.add(r["conversation_id"])
                    if arm != "B1":
                        trace = r["trace"]
                        assert trace["rewrite_calls"] == 0 and trace["vector_calls"] == 1
                        assert trace["rerank_calls"] == (arm == "oracle" and kind == "precise")
                trace = r["trace"] or {}
                csv_rows.append((seed, c, arm, r["question_id"], q["question_type"], q["fact_id"],
                                 q["parent_question_id"], kind if arm == "oracle" else "",
                                 r["success"], correct(r), covered(r), round(r["complete_ms"], 2),
                                 round(r.get("first_text_ms") or 0, 2) or "", trace.get("rerank_calls", ""),
                                 r.get("failure_stage"), r.get("failure_reason")))
            metrics = {kind: describe([r for r in group if r["question_type"] == kind]) for kind in TYPES}
            metrics["all"] = describe(group)
            elapsed = max(r["end_monotonic"] for r in group) - min(r["start_monotonic"] for r in group)
            successes = metrics["all"]["success"]
            valid = sum(correct(r) and covered(r) and r["complete_ms"] <= 20000 for r in group)
            by_id = {r["question_id"]: r for r in group}
            scorecards[tag] = {qid: correct(row) for qid, row in by_id.items()}
            metrics.update(window_seconds=elapsed, rps=successes/elapsed, qat=valid/elapsed,
                           qualified=valid, failures=100-successes,
                           slo=100-successes <= 5 and metrics["all"]["p95"] is not None and metrics["all"]["p95"] <= 20,
                           similar_parent_correct_variant_wrong=[
                               q["question_id"] for q in questions.values() if q["parent_question_id"]
                               and correct(by_id[q["parent_question_id"]]) and not correct(by_id[q["question_id"]])])
            results[tag] = metrics
    aggregates, gates = {}, {}
    for c in (10, 20):
        triad = {a: [results[f"seed{s}-c{c}-{a}"] for s in (4060, 4061, 4062)] for a in ARMS}
        aggregates[c] = {}
        for a, groups in triad.items():
            elapsed = sum(g["window_seconds"] for g in groups)
            aggregates[c][a] = {
                **{kind: {field: sum(g[kind][field] for g in groups) for field in ("correct", "full_evidence", "n")}
                   for kind in TYPES},
                "exact_p95_median": median(g["precise"]["p95"] for g in groups),
                "overall_p95_median": median(g["all"]["p95"] for g in groups),
                "rps": sum(g["all"]["success"] for g in groups)/elapsed,
                "qat": sum(g["qualified"] for g in groups)/elapsed,
                "failures": sum(g["failures"] for g in groups),
                "all_slo": all(g["slo"] for g in groups),
            }
        u, o = triad["uniform"], triad["oracle"]
        reduce = median((a["precise"]["p95"]-b["precise"]["p95"])/a["precise"]["p95"] for a, b in zip(u,o))
        fuzzy = [b["fuzzy"]["correct"]-a["fuzzy"]["correct"] for a,b in zip(u,o)]
        exact = [b["precise"]["correct"]-a["precise"]["correct"] for a,b in zip(u,o)]
        flips = {}
        for s in (4060, 4061, 4062):
            before = scorecards[f"seed{s}-c{c}-uniform"]
            after = scorecards[f"seed{s}-c{c}-oracle"]
            flips[s] = {kind: {"gained": [q for q in questions if questions[q]["question_type"] == kind
                                         and not before[q] and after[q]],
                               "lost": [q for q in questions if questions[q]["question_type"] == kind
                                        and before[q] and not after[q]]} for kind in TYPES}
        gates[c] = {"exact_gains": exact, "fuzzy_gains": fuzzy, "median_exact_p95_reduction": reduce,
                    "oracle_slo": all(g["slo"] for g in o),
                    "oracle_quality_vs_uniform": sum(exact) >= 0,
                    "oracle_quality_vs_B1": aggregates[c]["oracle"]["precise"]["correct"] >= aggregates[c]["B1"]["precise"]["correct"],
                    "latency_path": reduce >= .10 and sum(fuzzy) >= 0,
                    "fuzzy_quality_path": sum(d >= 1 for d in fuzzy) >= 2 and reduce >= 0,
                    "question_flips": flips}
    with (out / "阶段四-逐请求对照.csv").open("w", newline="", encoding="utf-8-sig") as sink:
        w = csv.writer(sink)
        w.writerow(("seed","concurrency","strategy","question_id","type","fact_id","parent_question_id",
                    "oracle_route","success","correct","full_evidence","latency_ms","ttft_ms",
                    "rerank_calls","failure_stage","failure_reason"))
        w.writerows(csv_rows)
    result = {"by_group": results, "by_load": aggregates, "routing_gates": gates}
    (out / "阶段四-分组与验收.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    compact = {c: {k: v for k, v in metrics.items() if k != "question_flips"} for c, metrics in gates.items()}
    print(json.dumps({"by_load": aggregates, "routing_gates": compact}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
